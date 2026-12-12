# -*- coding: utf-8 -*-
"""FISH-SMAL 真实标本训练系统（train_real，v3）。

数据源：dataset/（53 对真实扫描网格 + 侧视照片 + 鱼体 mask，
由 scripts/prepare_dataset.py 整理生成）。

管线（对标 train.py 的 T1/T2 两段式，落到真实数据）：
  T1 形状空间：扫描网格 → 主轴对齐/体长归一 → Unwind 包络表示
     ry(s) 背腹半高 / rz(s) 左右半宽 / cy,cz(s) 中线偏移 (s∈[0,1], M 站位)
     → 展平 PCA 得低维形状空间（真实数据版注册：拓扑无关，免模板形变）。
  T2 单图回归：mask + 照片 → 侧视轮廓 / 几何 / 颜色分布特征
     → 回归 PCA 系数 α → decode 包络 → 参数化重建网格。
  评估：LOPO（留一）交叉验证——每折 PCA 与回归器都在其余 52 条上重训，
     测试样本与真值点集比 CD / F-score / 形态学误差；与四个传统基线对比：
     B0 均值形状、B1 轮廓 kNN 检索、B2 岭回归、(主模型) MLP。

运行: python train_real.py [--k 10] [--out ../../results/real]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E
from train import MCDropMLP   # numpy MLP 回归头（v1 训练系统同款）

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"

CONFIG = {
    "n_bins": 64,          # 包络站位数 M
    "n_gt_points": 2048,   # 真值点集下采样数
    "ring": 24,            # 重建截面每环点数
    "pca_k": 10,           # 形状空间维度
    "mlp_hidden": 96,
    "mlp_epochs": 2500,
    "mlp_lr": 3e-3,
    "knn_k": 3,
    "ridge_lam": 1.0,
    "feature_sets": ["fs1_contour", "fs2_geometry", "fs3_color"],
}


# ----------------------------------------------------------------------
# 数据加载与对齐（Unwind 预处理）
# ----------------------------------------------------------------------
def load_obj_verts(obj_path: Path) -> np.ndarray:
    vs = []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                vs.append((float(p[1]), float(p[2]), float(p[3])))
    v = np.asarray(vs, dtype=np.float64)
    if len(v) < 100:
        raise ValueError(f"too few vertices: {obj_path}")
    return v


def align_fish(v: np.ndarray) -> np.ndarray:
    """主轴对齐 + 体长归一 + 头尾/背腹定序（core.py 解剖坐标约定）。

    x=体长轴（吻端 0 → 尾基 1）；y=背腹（+背）；z=左右。定向规则：
    头尾：0.3L 与 0.7L 处横截面半径较大者为头侧（鱼体最大截面偏前）；
    背腹：|y| 上包络极值 ≥ 下包络极值的一侧为背（背部隆起 ≥ 腹部）。"""
    vc = v - v.mean(axis=0)
    # PCA 主轴（方差降序）：axis0=体轴，axis1=背腹，axis2=左右
    cov = vc.T @ vc / len(vc)
    w, Q = np.linalg.eigh(cov)          # 升序
    Q = Q[:, ::-1]                       # 降序
    a = vc @ Q
    # 体长归一：主轴范围 → [0,1]
    x0, x1 = a[:, 0].min(), a[:, 0].max()
    a = (a - [x0, 0, 0]) / (x1 - x0)
    # 头尾定向
    m_f = (a[:, 0] > 0.2) & (a[:, 0] < 0.4)
    m_b = (a[:, 0] > 0.6) & (a[:, 0] < 0.8)
    r_f = np.sqrt(a[m_f, 1] ** 2 + a[m_f, 2] ** 2).max()
    r_b = np.sqrt(a[m_b, 1] ** 2 + a[m_b, 2] ** 2).max()
    if r_b > r_f:                        # 尾侧截面更大 → 翻转
        a[:, 0] = 1.0 - a[:, 0]
        a = np.column_stack([a[:, 0], -a[:, 1], a[:, 2]])
    # 背腹定向
    if a[:, 1].max() < -a[:, 1].min():
        a[:, 1] = -a[:, 1]
    return a


def flip_aligned(v: np.ndarray) -> np.ndarray:
    """align_fish 输出坐标系下的头尾翻转（x→1-x, y→-y）+ 背腹定向复检。"""
    v = v.copy()
    v[:, 0] = 1.0 - v[:, 0]
    v[:, 1] = -v[:, 1]
    if v[:, 1].max() < -v[:, 1].min():
        v[:, 1] = -v[:, 1]
    return v


def orient_flip_flags(envs: list[np.ndarray]) -> np.ndarray:
    """网格包络的种群一致性定向审计（v1.1.1 GT 修复，纯几何无人工清单）。

    align_fish 的「0.2-0.4 vs 0.6-0.8 截面半径较大者为头」规则在部分
    扫描网格上误判头尾（v1.1 检测版 mask 对照发现 9/53 例照片轮廓与网格
    判定相反；照片侧经目视 9/9 确认无误，均为网格错）。此处以留一种群
    均值 ry 曲线为参照：反转相关 > 正向相关 → 判该网格定向错误。"""
    R = np.asarray([np.asarray(e)[0] for e in envs])      # (N, M) ry 行
    flags = np.zeros(len(R), bool)
    for i in range(len(R)):
        mu = np.delete(R, i, axis=0).mean(axis=0)
        ri = R[i] - R[i].mean()
        mu = mu - mu.mean()
        denom = np.linalg.norm(ri) * np.linalg.norm(mu) + 1e-12
        fwd = float(ri @ mu) / denom
        rev = float(ri[::-1] @ mu) / denom
        flags[i] = rev > fwd
    return flags


def envelope(verts: np.ndarray, n_bins: int) -> np.ndarray:
    """Unwind 包络表示 (4, M)：ry/rz 半包络 + cy/cz 中线偏移。"""
    edges = np.linspace(0, 1, n_bins + 1)
    out = np.zeros((4, n_bins))
    for i in range(n_bins):
        m = (verts[:, 0] >= edges[i]) & (verts[:, 0] < edges[i + 1] if i < n_bins - 1
                                         else verts[:, 0] <= edges[i + 1])
        if not m.any():
            out[:, i] = out[:, i - 1] if i else 0.0
            continue
        ymax, ymin = verts[m, 1].max(), verts[m, 1].min()
        zmax, zmin = verts[m, 2].max(), verts[m, 2].min()
        out[:, i] = [(ymax - ymin) / 2, (zmax - zmin) / 2,
                     (ymax + ymin) / 2, (zmax + zmin) / 2]
    return out


def reconstruct(env: np.ndarray, ring: int = 24) -> np.ndarray:
    """包络 → 参数化重建点集（M×ring 椭圆截面 + 中轴线点）。"""
    ry, rz, cy, cz = env
    M = len(ry)
    th = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    xs = np.repeat(np.arange(M) / (M - 1), ring)
    ys = cy[:, None] + ry[:, None] * np.cos(th)[None, :]
    zs = cz[:, None] + rz[:, None] * np.sin(th)[None, :]
    v = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
    spine = np.column_stack([np.arange(M) / (M - 1), cy, cz])   # 中线加密
    return np.vstack([v, np.repeat(spine, 2, axis=0)])


def strat_sample(verts: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    return E._sample(verts, n=n, seed=seed)


# ----------------------------------------------------------------------
# 单图特征（FS1 轮廓 / FS2 几何 / FS3 颜色分布）
# 特征一律从「主轴对齐 + 头尾定向」的轮廓包络派生（train_real_v4.
# contour_to_envelope，与真值包络同一坐标系），保证回归关系干净；
# 图像列方向的原始轮廓在斜放照片上失真，不直接使用。
# ----------------------------------------------------------------------
def _aligned_profile(mask: np.ndarray, n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """mask → (头左尾右的 ry 曲线, cy 曲线)。

    全分辨率 mask 的主轴计算开销大（百万像素级），load_dataset 已对每样本
    预计算 curves（见 load_dataset），特征派生优先查缓存。"""
    from train_real_v4 import contour_to_envelope
    ry, cy = contour_to_envelope(mask)
    if len(ry) != n:
        ry = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(ry)), ry)
        cy = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(cy)), cy)
    return ry, cy


_CURVE_CACHE: dict[np.ndarray, tuple[np.ndarray, np.ndarray]] = {}


def aligned_profile_cached(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每 mask 只算一次主轴对齐轮廓（load_dataset 预填充本缓存）。"""
    key = mask.__array_interface__["data"][0]
    if key not in _CURVE_CACHE:
        _CURVE_CACHE[key] = _aligned_profile(mask)
    return _CURVE_CACHE[key]


def _mask_profile(mask: np.ndarray, n: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """mask → 上/下包络（对齐坐标，供旧接口/调试用）。"""
    ry, cy = _aligned_profile(mask, n)
    return cy - ry, cy + ry


def fs1_contour(curves: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    ry, cy = curves
    rn = ry / (ry.max() + 1e-9)
    cn = cy / (ry.max() + 1e-9)
    amp = float(ry.max())                          # 观测幅度（含透视偏差，供回归校正）
    aspect = float(2 * ry.max())                   # 全高/体长
    pos_max = float(np.argmax(rn)) / len(rn)
    tail = float(rn[-4:].mean())
    ped = float(rn[int(0.7 * len(rn)):int(0.8 * len(rn))].mean())
    head_tail = float(rn[int(0.2 * len(rn)):int(0.4 * len(rn))].mean()
                     - rn[int(0.6 * len(rn)):int(0.8 * len(rn))].mean())
    return np.concatenate([rn, cn,
                           [amp, aspect, pos_max, tail, ped, head_tail]]
                          ).astype(np.float32)


def fs2_geometry(curves: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """几何增量：包络一/二阶差分 + 背腹不对称曲率 + Fourier 描述子。"""
    ry, cy = curves
    rn = ry / (ry.max() + 1e-9)
    d1 = np.gradient(rn)
    d2 = np.gradient(d1)
    cn = cy / (ry.max() + 1e-9)
    F = np.abs(np.fft.rfft(rn - rn.mean()))[:8] / (len(rn) / 2)
    return np.concatenate([d1, d2, cn, F]).astype(np.float32)


def fs3_color(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """颜色分布增量：mask 内背/中/腹三带 Lab 统计 + 沿体轴条纹能量。"""
    m = mask > 0
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros(22, np.float32)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    band = np.zeros(len(ys))
    yrel = (ys - y0) / max(1, y1 - y0)
    band[(yrel < 0.34)] = 0
    band[(yrel >= 0.34) & (yrel < 0.67)] = 1
    band[yrel >= 0.67] = 2
    feats = []
    for b in range(3):
        sel = band == b
        px = lab[ys[sel], xs[sel]]
        feats.extend([px[:, 0].mean() / 255, px[:, 1].mean() / 255 - 0.5,
                      px[:, 2].mean() / 255 - 0.5, px.std(axis=0).mean() / 255])
    # 条纹/体轴纹理：按 x 分 12 段的亮度均值交流能量 + 背腹色差
    xrel = (xs - x0) / max(1, x1 - x0)
    prof = np.zeros(12)
    for i in range(12):
        sel = (xrel >= i / 12) & (xrel < (i + 1) / 12)
        prof[i] = lab[ys[sel], xs[sel], 0].mean() if sel.any() else np.nan
    bad = np.isnan(prof)
    prof[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), prof[~bad])
    ac = np.abs(np.diff(prof)).mean() / 255
    dom = float(np.argmax(np.abs(np.fft.rfft(prof - prof.mean()))[1:])) + 1
    bands = [lab[ys[band == b], xs[band == b]].mean(axis=0) / 255 for b in range(3)]
    dv_ab = float(np.linalg.norm(bands[0][1:] - bands[2][1:]))   # 背腹色度差
    dv_l = float(bands[0][0] - bands[2][0])                      # 背腹亮度差
    feats.extend([ac, dom / 12, dv_ab, dv_l])
    return np.asarray(feats, np.float32)


def imread_cn(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_dataset(dataset_dir: Path = DATASET) -> list[dict]:
    """加载 53 个样本：真值点集 + 包络 + 三级特征（含网格定向修复）。"""
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    raw = []
    for rec in manifest["samples"]:
        sid = rec["sample_id"]
        verts = align_fish(load_obj_verts(dataset_dir / rec["mesh"]["obj"]))
        env = envelope(verts, CONFIG["n_bins"])
        img = imread_cn(dataset_dir / rec["photo"]["image"])
        mask = cv2.imread(str(dataset_dir / rec["mask"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            data = np.fromfile(str(dataset_dir / rec["mask"]), dtype=np.uint8)
            mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        # 主轴对齐轮廓只算一次（全分辨率 mask 的 PCA 开销大），
        # 缓存到 _CURVE_CACHE 供本样本与 v4 的解析包络组装复用。
        _CURVE_CACHE[mask.__array_interface__["data"][0]] = _aligned_profile(mask)
        curves = aligned_profile_cached(mask)
        raw.append((sid, verts, env, img, mask, curves))
    # v1.1.1 网格定向修复：align_fish 截面规则误判的样本按种群一致性翻转
    flags = orient_flip_flags([r[2] for r in raw])
    samples = []
    for (sid, verts, env, img, mask, curves), flip in zip(raw, flags):
        if flip:
            verts = flip_aligned(verts)
            env = envelope(verts, CONFIG["n_bins"])
        samples.append({
            "sid": sid,
            "gt": strat_sample(verts, CONFIG["n_gt_points"], seed=hash(sid) % 2**31),
            "env": env,
            "curves": curves,
            "fs1": fs1_contour(curves),
            "fs2": np.concatenate([fs1_contour(curves), fs2_geometry(curves)]),
            "fs3": np.concatenate([fs1_contour(curves), fs2_geometry(curves),
                                   fs3_color(img, mask)]),
            "verts": verts,
            "orient_fixed": bool(flip),
        })
    return samples


# ----------------------------------------------------------------------
# 形状空间 + 回归基线
# ----------------------------------------------------------------------
def pca_fit(X: np.ndarray, k: int):
    mu = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return {"mu": mu, "V": Vt[:k], "S": S}


def pca_encode(pca, x):
    return (x - pca["mu"]) @ pca["V"].T


def pca_decode(pca, alpha):
    return pca["mu"] + alpha @ pca["V"]


def ridge_fit(X, Y, lam=1.0):
    """闭式岭回归（+ bias）。"""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    A[-1, -1] -= lam                       # bias 不正则
    return np.linalg.solve(A, Xb.T @ Y)


def ridge_predict(W, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ W


def knn_predict(Xtr, Ytr, x, k=3):
    d = np.linalg.norm(Xtr - x, axis=1)
    idx = np.argsort(d)[:k]
    w = 1 / (d[idx] + 1e-9)
    return (Ytr[idx] * w[:, None]).sum(0) / w.sum()


def eval_mesh(pred_env, gt_pts, n_bins=CONFIG["n_bins"]):
    pred = reconstruct(pred_env.reshape(4, n_bins), CONFIG["ring"])
    pred = strat_sample(pred, 1200, seed=1)
    cd = E.chamfer(pred, gt_pts, n=1200, seed=2)
    fs = E.f_score(pred, gt_pts, tau=0.05, n=1200, seed=2)
    me = np.abs(E.morphometrics(pred) - E.morphometrics(gt_pts))
    return {"CD": cd, "F": fs, "morph": me}


# ----------------------------------------------------------------------
# LOPO 交叉验证：B0 均值 / B1 kNN / B2 岭回归 / B3 MLP（×特征集）
# ----------------------------------------------------------------------
def run_lopo(samples, verbose=True):
    n = len(samples)
    envs = np.stack([s["env"].ravel() for s in samples])
    # 特征集配置名（fs1_contour）→ 样本特征键（fs1）
    feats = {fs: np.stack([s[fs.split("_")[0]] for s in samples])
             for fs in CONFIG["feature_sets"]}
    methods = ["B0_mean"] + [f"B1_knn@{fs}" for fs in CONFIG["feature_sets"]] \
        + [f"B2_ridge@{fs}" for fs in CONFIG["feature_sets"]] \
        + [f"B3_mlp@{fs}" for fs in CONFIG["feature_sets"]]
    results = {m: {"CD": [], "F": [], "morph": []} for m in methods}
    sigma_err = {f"B3_mlp@{fs}": ([], []) for fs in CONFIG["feature_sets"]}

    for i in range(n):
        tr = [j for j in range(n) if j != i]
        pca = pca_fit(envs[tr], CONFIG["pca_k"])
        A_tr = np.stack([pca_encode(pca, envs[j]) for j in tr])
        gt_pts = samples[i]["gt"]
        # 标准化（训练折统计）
        mu_a, sd_a = A_tr.mean(0), A_tr.std(0) + 1e-8

        def pred_env_from_alpha(a):
            return pca_decode(pca, a).reshape(4, CONFIG["n_bins"])

        # B0 均值形状
        r = eval_mesh(pca_decode(pca, np.zeros(CONFIG["pca_k"])), gt_pts)
        for k_ in ("CD", "F"):
            results["B0_mean"][k_].append(r[k_])
        results["B0_mean"]["morph"].append(r["morph"])

        for fs in CONFIG["feature_sets"]:
            X_all = feats[fs]
            # 特征标准化（训练折）
            xm, xs_ = X_all[tr].mean(0), X_all[tr].std(0) + 1e-8
            Xn_all = (X_all - xm) / xs_
            # B1 kNN
            a = knn_predict(Xn_all[tr], A_tr, Xn_all[i], CONFIG["knn_k"])
            r = eval_mesh(pred_env_from_alpha(a), gt_pts)
            for k_ in ("CD", "F"):
                results[f"B1_knn@{fs}"][k_].append(r[k_])
            results[f"B1_knn@{fs}"]["morph"].append(r["morph"])
            # B2 岭回归
            W = ridge_fit(Xn_all[tr], A_tr, CONFIG["ridge_lam"])
            a = ridge_predict(W, Xn_all[i:i + 1])[0]
            r = eval_mesh(pred_env_from_alpha(a), gt_pts)
            for k_ in ("CD", "F"):
                results[f"B2_ridge@{fs}"][k_].append(r[k_])
            results[f"B2_ridge@{fs}"]["morph"].append(r["morph"])
            # B3 MLP（numpy MCDropMLP，复用 v1 实现）
            mlp = MCDropMLP(Xn_all.shape[1], CONFIG["pca_k"],
                            hidden=CONFIG["mlp_hidden"], lr=CONFIG["mlp_lr"],
                            epochs=CONFIG["mlp_epochs"], seed=i)
            mlp.fit(Xn_all[tr], (A_tr - mu_a) / sd_a)
            mu_pred, sd_pred = mlp.predict_mc(Xn_all[i:i + 1])
            a = mu_pred * sd_a + mu_a
            r = eval_mesh(pred_env_from_alpha(a), gt_pts)
            for k_ in ("CD", "F"):
                results[f"B3_mlp@{fs}"][k_].append(r[k_])
            results[f"B3_mlp@{fs}"]["morph"].append(r["morph"])
            err_i = float(np.linalg.norm(a - pca_encode(pca, envs[i])))
            sigma_err[f"B3_mlp@{fs}"][0].append(float(sd_pred.mean()))
            sigma_err[f"B3_mlp@{fs}"][1].append(err_i)

        if verbose and (i + 1) % 10 == 0:
            print(f"  fold {i+1}/{n}")

    # 汇总
    summary = {}
    for m in methods:
        morph = np.stack(results[m]["morph"])          # (n,3)
        summary[m] = {
            "CD": round(float(np.mean(results[m]["CD"])), 5),
            "CD_std": round(float(np.std(results[m]["CD"])), 5),
            "F@0.05": round(float(np.mean(results[m]["F"])), 4),
            "morph_depth": round(float(morph[:, 0].mean()), 5),
            "morph_ped": round(float(morph[:, 1].mean()), 5),
            "morph_tail": round(float(morph[:, 2].mean()), 5),
            "morph_max": round(float(morph.max(axis=1).mean()), 5),
        }
    # 配对 Wilcoxon 符号秩检验（主模型 vs 各基线，CD）
    try:
        from scipy.stats import wilcoxon
        tests = {}
        main_m = f"B3_mlp@{CONFIG['feature_sets'][-1]}"
        for m in methods:
            if m == main_m:
                continue
            stat, p = wilcoxon(results[main_m]["CD"], results[m]["CD"])
            tests[f"{main_m} vs {m}"] = {"wilcoxon_p": round(float(p), 5),
                                         "better": bool(np.mean(results[main_m]["CD"])
                                                        < np.mean(results[m]["CD"]))}
        summary["_stats"] = tests
    except ImportError:
        pass
    # 不确定性质量（σ 与 α 误差的相关）
    for fs in CONFIG["feature_sets"]:
        sg, er = sigma_err[f"B3_mlp@{fs}"]
        summary[f"B3_mlp@{fs}"]["sigma_err_pearson"] = round(
            float(np.corrcoef(sg, er)[0, 1]), 4)
    summary["_per_sample_CD"] = {m: [round(x, 5) for x in results[m]["CD"]]
                                 for m in methods}
    return summary


if __name__ == "__main__":
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=CONFIG["pca_k"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    CONFIG["pca_k"] = args.k

    samples = load_dataset()
    print(f"loaded {len(samples)} samples in {time.time()-t0:.1f}s")
    envs = np.stack([s["env"].ravel() for s in samples])
    pca = pca_fit(envs, CONFIG["pca_k"])
    energy = float((pca["S"][:CONFIG["pca_k"]] ** 2).sum() / (pca["S"] ** 2).sum())
    print(f"PCA k={CONFIG['pca_k']} energy={energy:.3f}")
    # 重建保真度自检：全样本 encode→decode→与真值 CD
    cds = [eval_mesh(pca_decode(pca, pca_encode(pca, envs[i])), samples[i]["gt"])
           for i in range(len(samples))]
    print("envelope-representation CD: mean=%.4f max=%.4f" %
          (np.mean([c["CD"] for c in cds]), np.max([c["CD"] for c in cds])))
    print("feature dims:", {k: len(samples[0][k]) for k in ("fs1", "fs2", "fs3")})

    t1 = time.time()
    print("running LOPO ...")
    summary = run_lopo(samples)
    print(f"LOPO done in {time.time()-t1:.0f}s")

    out = Path(args.out) if args.out else ROOT / "results" / "real"
    out.mkdir(parents=True, exist_ok=True)
    report = {"config": CONFIG, "pca_energy": round(energy, 4),
              "repr_cd_mean": round(float(np.mean([c["CD"] for c in cds])), 5),
              "n_samples": len(samples), "summary": summary}
    (out / "train_real_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    hdr = ["method", "CD↓", "F@0.05↑", "morph_max↓", "σ相关"]
    print("\n{| " + " | ".join(hdr) + " |}")
    print("|---|" + "---|" * (len(hdr) - 1))
    for m, s in summary.items():
        if m.startswith("_"):
            continue
        sig = s.get("sigma_err_pearson", "")
        print(f"| {m} | {s['CD']:.4f} | {s['F@0.05']:.3f} | {s['morph_max']:.4f} | {sig} |")
    print("\nsaved ->", (out / "train_real_report.json"))


if __name__ == "__main__":
    t0 = time.time()
    samples = load_dataset()
    print(f"loaded {len(samples)} samples in {time.time()-t0:.1f}s")
    envs = np.stack([s["env"].ravel() for s in samples])
    pca = pca_fit(envs, CONFIG["pca_k"])
    energy = float((pca["S"][:CONFIG["pca_k"]] ** 2).sum() / (pca["S"] ** 2).sum())
    print(f"PCA k={CONFIG['pca_k']} energy={energy:.3f}")
    # 重建保真度自检：全样本 encode→decode→与真值 CD
    cds = [eval_mesh(pca_decode(pca, pca_encode(pca, envs[i])), samples[i]["gt"])
           for i in range(len(samples))]
    print("envelope-representation CD: mean=%.4f max=%.4f" %
          (np.mean([c["CD"] for c in cds]), np.max([c["CD"] for c in cds])))
    print("feature dims:", {k: len(samples[0][k]) for k in ("fs1", "fs2", "fs3")})
