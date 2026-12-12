# -*- coding: utf-8 -*-
"""FISH-SMAL v9：轮廓信道修复系（v1.1 检测版 mask 上的方法改进）。

v1.1 复盘（final_stats / paper_probe）：
  ① mask 主体全对后，轮廓幅度-真值相关 r=0.073→0.341、幅度方差比
     44.9×→0.76——照片轮廓携带真实的个体幅度信息；
  ② 但既有方法只用了轮廓的 6 个标量（v5 scal）或「归一形状+总体平均
     幅度」的解析映射（v4 amplitude-blind）；
  ③ 9/53 样本照片头尾定向不可靠 → 主方法被迫对称化 shading（丢体轴
     信息），这些样本的轮廓/明暗特征相对真值镜像是纯噪声。

v9 方法族（全部折内学习，无泄漏）：
  O  定向修复：训练样本以网格真值定向为参照（fold 内合法），
     测试样本用「留一模板相关」判定头尾（探针：51/53 可分）；
  A  逐站位轮廓校准：ry/rz/cy/cz(t) 对观测轮廓窗口 [t-2,t+2] 的
     逐站位岭回归（透视偏置由截距吸收，个体幅度直接进回归）——
     替代 v4 的「归一形状×总体幅度」幅度盲映射；β 变体 rz=β(t)·ry_hat；
  B  校准基座 + PLS 残差：v9a 包络编码进形状空间，残差 α 用
     定向修复后的颜色/明暗特征 PLS 回归（v4 两段式的校准版）；
  C  全特征单段 PLS：颜色小特征 + 定向 shading(PCA) + 轮廓剖面
     PCA + 对数幅度 → 直接回归形状系数；对称化对照变体；
  F  轮廓 kNN（对照）：修复定向后的 [轮廓 PCA, log amp] 空间 k 近邻。

运行: python train_real_v9.py [--out ../../results/real_v9]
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
from train_real import (CONFIG, DATASET, load_dataset, pca_fit, pca_encode,
                        pca_decode, fs1_contour, knn_predict)
from train_real_v4 import _pls_cv, eval_full

V9 = {
    "win": 2,                # 逐站位回归的轮廓窗口半径（5 站位）
    "lambdas": [0.1, 1, 10, 100, 1e3],
    "n_st": 32,              # shading 剖面站位数（体轴）
    "n_band": 6,             # shading 剖面垂直分带数
    "shade_pca": 16,         # shading 剖面 PCA 维
    "rn_pca": 8,             # 轮廓剖面 PCA 维
    "tmpl_margin": 0.0,      # 模板相关差阈值（>margin 才翻转）
}

M = CONFIG["n_bins"]


# ---------------------------------------------------------------- O 定向修复
def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-12 else 0.0


def cn_norm(cy, ry):
    return cy / (ry.max() + 1e-9)


def curve_pair(s, rev=False):
    """轮廓形状对 [rn, cn] 拼接 (128,)；rev=True 时两条曲线各自反转
    （头尾镜像，注意不能对拼接向量整体取 [::-1]——那会跨界）。"""
    ry, cy = s["curves"]
    rn = ry / (ry.max() + 1e-9)
    cn = cn_norm(cy, ry)
    if rev:
        rn, cn = rn[::-1], cn[::-1]
    return np.concatenate([rn, cn])


def flip_flags(samples):
    """两类定向旗标（判定均不使用测试样本自身网格，fold 内合法）：
    flip_mesh[j] —— 轮廓曲线与该样本网格包络的相关定向不一致 → True
                    （训练样本的特征以其网格解剖定向为准）；
    flip_tmpl[i] —— 留一模板（其余 52 个网格校正轮廓均值）相关判定
                    需翻转 load_dataset 曲线 → True。"""
    n = len(samples)
    envs = np.stack([s["env"] for s in samples])
    rn_env_all, flip_mesh = [], []
    for j, s in enumerate(samples):
        e_ry = envs[j, 0]
        ern = e_ry / (e_ry.max() + 1e-9)
        ecn = cn_norm(envs[j, 2], e_ry)
        tmpl_env = np.concatenate([ern, ecn])
        fwd = _corr(curve_pair(s), tmpl_env)
        rev = _corr(curve_pair(s, rev=True), tmpl_env)
        flip_mesh.append(rev > fwd)
        rn_env_all.append(curve_pair(s, rev=rev > fwd))
    flip_tmpl = []
    for i, s in enumerate(samples):
        tmpl = np.mean([rn_env_all[j] for j in range(n) if j != i], axis=0)
        fwd = _corr(curve_pair(s), tmpl)
        rev = _corr(curve_pair(s, rev=True), tmpl)
        flip_tmpl.append(rev > fwd + V9["tmpl_margin"])
    return flip_mesh, flip_tmpl


def oriented(s, flip):
    ry, cy = s["curves"]
    if flip:
        ry, cy = ry[::-1], cy[::-1]
    return ry, cy


# ---------------------------------------------------------------- shading
def shade_map(img, mask):
    """mask 主轴坐标系下的标准化亮度剖面 (n_st, n_band)，站位与曲线同一
    p0 坐标（几何规则定向），使用时按定向旗标翻转行序。"""
    m = mask > 0
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
    cov = pts.T @ pts / len(pts)
    w, Q = np.linalg.eigh(cov)
    Q = Q[:, ::-1]
    if Q[1, 1] > 0:
        Q[:, 1] = -Q[:, 1]
    p = pts @ Q
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[ys, xs, 0].astype(np.float64)
    n_st, n_band = V9["n_st"], V9["n_band"]
    a0, a1 = p[:, 0].min(), p[:, 0].max()
    Bl = max(1.0, a1 - a0)
    u = np.clip(((p[:, 0] - a0) / Bl * n_st).astype(int), 0, n_st - 1)
    b0_, b1_ = p[:, 1].min(), p[:, 1].max()
    Hh = max(1.0, b1_ - b0_)
    v = np.clip(((p[:, 1] - b0_) / Hh * n_band).astype(int), 0, n_band - 1)
    idx = u * n_band + v
    cnt = np.bincount(idx, minlength=n_st * n_band).astype(np.float64)
    ssum = np.bincount(idx, weights=L, minlength=n_st * n_band)
    prof = np.where(cnt >= 3, ssum / np.maximum(cnt, 1.0), np.nan)
    prof = prof.reshape(n_st, n_band)
    for b in range(n_band):                      # 稀疏站位沿体轴插值
        col = prof[:, b]
        bad = np.isnan(col)
        if bad.any():
            if bad.all():
                col[:] = 0.0
            else:
                col[bad] = np.interp(np.flatnonzero(bad),
                                     np.flatnonzero(~bad), col[~bad])
        prof[:, b] = col
    prof = prof / 255.0
    return (prof - prof.mean()) / (prof.std() + 1e-9)


# ---------------------------------------------------------------- A 逐站位校准
def station_windows(obs, win):
    """(…,M) 曲线 → (…,M,2w+1) 滑窗（边界重复）。"""
    M_ = obs.shape[-1]
    idx = np.clip(np.arange(M_)[..., None] +
                  np.arange(-win, win + 1)[None, :], 0, M_ - 1)
    return obs[..., idx]


def _station_solve(W_tr, y_tr, W_te, lam):
    """逐站位闭式岭回归（含截距）。W_tr (n,M,k)、y_tr (n,M)、W_te (M,k)。"""
    n_, M_, k = W_tr.shape
    Xb = np.concatenate([W_tr, np.ones((n_, M_, 1))], axis=2)
    G = np.einsum("nmi,nmj->mij", Xb, Xb) + lam * np.eye(k + 1)
    G[:, k, k] -= lam
    Yb = np.einsum("nmi,nm->mi", Xb, y_tr)
    Wsol = np.linalg.solve(G, Yb[:, :, None])[:, :, 0]
    Xte = np.concatenate([W_te, np.ones((M_, 1))], axis=1)
    return np.einsum("mi,mi->m", Xte, Wsol)


def choose_lambdas(curves_tr, envs_tr, win, lambdas):
    """折内 5 折 CV 为每通道选共享 λ（fold 级一次，训练基座复用）。"""
    ry_tr = np.stack([c[0] for c in curves_tr])
    cy_tr = np.stack([c[1] for c in curves_tr])
    obs = {0: ry_tr, 1: ry_tr, 2: cy_tr, 3: cy_tr}
    lam_out = {}
    idx = np.arange(len(ry_tr))
    for ch in range(4):
        W_tr = station_windows(obs[ch], win)
        y_tr = envs_tr[:, ch, :]
        best_lam, best_err = lambdas[0], np.inf
        for lam in lambdas:
            errs = []
            for f in range(5):
                va = idx[idx % 5 == f]
                trf = idx[idx % 5 != f]
                if len(va) == 0 or len(trf) < 4:
                    continue
                pe = np.stack([_station_solve(W_tr[trf], y_tr[trf],
                                              W_tr[j], lam) for j in va])
                errs.append(float(((pe - y_tr[va]) ** 2).mean()))
            e = float(np.mean(errs)) if errs else np.inf
            if e < best_err:
                best_err, best_lam = e, lam
        lam_out[ch] = best_lam
    return lam_out


def calib_envelope(curve_te, curves_tr, envs_tr, win, lam_by_ch):
    """逐站位岭回归包络：ry/rz ← ry_obs 窗口；cy/cz ← cy_obs 窗口。
    λ 由 choose_lambdas 折内选定。返回 (4,M) 预测包络。"""
    ry_tr = np.stack([c[0] for c in curves_tr])
    cy_tr = np.stack([c[1] for c in curves_tr])
    obs = {0: ry_tr, 1: ry_tr, 2: cy_tr, 3: cy_tr}
    obs_te = {0: curve_te[0], 1: curve_te[0], 2: curve_te[1], 3: curve_te[1]}
    out = np.zeros((4, M))
    for ch in range(4):
        W_tr = station_windows(obs[ch], win)
        W_te = station_windows(obs_te[ch], win)
        out[ch] = _station_solve(W_tr, envs_tr[:, ch, :], W_te, lam_by_ch[ch])
    return out


# ---------------------------------------------------------------- 特征
def v9_feats(s, shade_vec, curves_or, fset, rn_model):
    """v9 特征。curves_or 定向修复曲线；shade_vec 定向修复的 shading
    PCA 向量（或原始展平）。fset: 'res'（B 残差）/ 'full'（C 单段）。"""
    color16 = s["fs3"][len(s["fs2"]):]
    scal = fs1_contour(curves_or)[-6:]
    sel = [0, 4, 8, 3, 7, 11]
    base = np.concatenate([color16[sel], color16[12:], scal]).astype(np.float64)
    if fset == "res":
        return np.concatenate([base, shade_vec])
    mu, Wm = rn_model
    prof = np.concatenate([curves_or[0] / (curves_or[0].max() + 1e-9),
                           cn_norm(curves_or[1], curves_or[0])])
    prof_p = (prof - mu) @ Wm.T
    amp = np.log(curves_or[0].max() + 1e-9)
    return np.concatenate([base, shade_vec, prof_p, [amp]])


# ---------------------------------------------------------------- LOPO
def run_lopo_v9(samples, flip_mesh, flip_tmpl, shades, verbose=True):
    n = len(samples)
    envs = np.stack([s["env"] for s in samples])
    flat = envs.reshape(n, -1)
    methods = ["V9a_calib", "V9a_calib_beta", "V9b_calib+pls",
               "V9c_full_pls", "V9c_full_pls_sym", "V9f_knn"]
    results = {m: {"CD": [], "F": [], "morph": [], "ry": [], "rz": []}
               for m in methods}
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        pca = pca_fit(flat[tr], CONFIG["pca_k"])
        A_tr = np.stack([pca_encode(pca, flat[j]) for j in tr])
        # 定向：训练样本网格参照，测试样本模板判定
        cur_all = [oriented(samples[j],
                            flip_tmpl[j] if j == i else flip_mesh[j])
                   for j in range(n)]
        cur_tr = [cur_all[j] for j in tr]
        cur_te = cur_all[i]
        envs_tr = envs[tr]

        # ---- A 逐站位校准（λ 折级选定，训练基座复用）----
        lam_ch = choose_lambdas(cur_tr, envs_tr, V9["win"], V9["lambdas"])
        cal = calib_envelope(cur_te, cur_tr, envs_tr, V9["win"], lam_ch)
        beta = (envs_tr[:, 1, :] / (envs_tr[:, 0, :] + 1e-9)).mean(axis=0)
        cal_beta = cal.copy()
        cal_beta[1] = beta * cal[0]
        for mname, env_pred in (("V9a_calib", cal),
                                ("V9a_calib_beta", cal_beta)):
            r = eval_full(env_pred, envs[i], samples[i]["gt"])
            for k_ in ("CD", "F", "morph", "ry", "rz"):
                results[mname][k_].append(r[k_])

        # ---- shading：按定向旗标翻转后做训练折 PCA ----
        sh_or = np.stack([shades[j] if not (flip_tmpl[j] if j == i
                                            else flip_mesh[j]) else
                          shades[j][::-1] for j in range(n)])
        sh_flat = sh_or.reshape(n, -1)
        sh_mu = sh_flat[tr].mean(0)
        U2, S2, Vt2 = np.linalg.svd(sh_flat[tr] - sh_mu, full_matrices=False)
        k2 = min(V9["shade_pca"], len(S2))
        sh_pc = (sh_flat - sh_mu) @ Vt2[:k2].T
        sh_sym = np.stack([(shades[j] + shades[j][::-1]) / 2
                           for j in range(n)]).reshape(n, -1)

        # ---- 轮廓剖面 PCA 模型（训练折）----
        profs_tr = np.stack([np.concatenate(
            [c[0] / (c[0].max() + 1e-9), cn_norm(c[1], c[0])])
            for c in cur_tr])
        mu_p = profs_tr.mean(0)
        U, S, Vt = np.linalg.svd(profs_tr - mu_p, full_matrices=False)
        kk = min(V9["rn_pca"], len(S))
        rn_model = (mu_p, Vt[:kk])

        # ---- B 校准基座 + PLS 残差 ----
        base_tr = [calib_envelope(cur_tr[j],
                                  [cur_tr[k] for k in range(len(tr))
                                   if k != j],
                                  envs_tr[[k for k in range(len(tr))
                                           if k != j]],
                                  V9["win"], lam_ch)
                  for j in range(len(tr))]
        A_base_tr = np.stack([pca_encode(pca, b.ravel()) for b in base_tr])
        A_base_te = pca_encode(pca, cal.ravel())
        D_tr = A_tr - A_base_tr
        X_res_tr = np.stack([v9_feats(samples[tr[j]], sh_pc[tr[j]],
                                      cur_tr[j], "res", rn_model)
                             for j in range(len(tr))])
        X_res_te = v9_feats(samples[i], sh_pc[i], cur_te, "res", rn_model)
        d_pred = _pls_cv(X_res_tr, D_tr, X_res_te)
        env_b = pca_decode(pca, A_base_te + d_pred).reshape(4, M)
        r = eval_full(env_b, envs[i], samples[i]["gt"])
        for k_ in ("CD", "F", "morph", "ry", "rz"):
            results["V9b_calib+pls"][k_].append(r[k_])

        # ---- C 全特征单段 PLS（含对称化对照）----
        for mname, sh_mat in (("V9c_full_pls", sh_pc),
                              ("V9c_full_pls_sym", sh_sym)):
            X = np.stack([v9_feats(samples[j], sh_mat[j], cur_all[j],
                                   "full", rn_model) for j in range(n)])
            d_full = _pls_cv(X[tr], A_tr, X[i])
            env_c = pca_decode(pca, d_full).reshape(4, M)
            r = eval_full(env_c, envs[i], samples[i]["gt"])
            for k_ in ("CD", "F", "morph", "ry", "rz"):
                results[mname][k_].append(r[k_])

        # ---- F 轮廓 kNN ----
        Z = np.stack([np.concatenate([
            (np.concatenate([c[0] / (c[0].max() + 1e-9),
                             cn_norm(c[1], c[0])]) - rn_model[0]) @ rn_model[1].T,
            [np.log(c[0].max() + 1e-9)]]) for c in cur_all])
        a_knn = knn_predict(Z[tr], A_tr, Z[i], k=CONFIG["knn_k"])
        env_f = pca_decode(pca, a_knn).reshape(4, M)
        r = eval_full(env_f, envs[i], samples[i]["gt"])
        for k_ in ("CD", "F", "morph", "ry", "rz"):
            results["V9f_knn"][k_].append(r[k_])

        if verbose and (i + 1) % 10 == 0:
            print(f"  fold {i+1}/{n}")

    summary = {}
    for m, rr in results.items():
        morph = np.stack(rr["morph"])
        summary[m] = {
            "CD": round(float(np.mean(rr["CD"])), 5),
            "CD_std": round(float(np.std(rr["CD"])), 5),
            "F@0.05": round(float(np.mean(rr["F"])), 4),
            "morph_max": round(float(morph.max(axis=1).mean()), 5),
            "ry_RMSE": round(float(np.mean(rr["ry"])), 5),
            "rz_RMSE": round(float(np.mean(rr["rz"])), 5),
        }
    summary["_per_sample_CD"] = {m: [round(x, 5) for x in rr["CD"]]
                                 for m, rr in results.items()}
    summary["_per_sample_metrics"] = {m: {"morph": [list(map(float, mm))
                                                    for mm in rr["morph"]],
                                          "ry": list(map(float, rr["ry"])),
                                          "rz": list(map(float, rr["rz"]))}
                                      for m, rr in results.items()}
    return summary


if __name__ == "__main__":
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    samples = load_dataset()
    print(f"loaded {len(samples)} samples in {time.time()-t0:.1f}s")
    flip_mesh, flip_tmpl = flip_flags(samples)
    print(f"flip_mesh(mesh-ref)={sum(flip_mesh)}, "
          f"flip_tmpl(template)={sum(flip_tmpl)}, "
          f"tmpl≠mesh={sum(np.array(flip_mesh) != np.array(flip_tmpl))}")
    shades = []
    for s in samples:
        img = cv2.imread(str(DATASET / f"images/{s['sid']}.jpg"))
        if img is None:
            from train_real import imread_cn
            img = imread_cn(DATASET / f"images/{s['sid']}.jpg")
        mask = cv2.imread(str(DATASET / f"masks/{s['sid']}.png"),
                          cv2.IMREAD_GRAYSCALE)
        if mask is None:
            from train_real import imread_cn
            data = np.fromfile(str(DATASET / f"masks/{s['sid']}.png"),
                               dtype=np.uint8)
            mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        shades.append(shade_map(img, mask))
    print(f"shading profiles done in {time.time()-t0:.1f}s")

    t1 = time.time()
    print("running v9 LOPO ...")
    summary = run_lopo_v9(samples, flip_mesh, flip_tmpl, shades)
    print(f"v9 LOPO done in {time.time()-t1:.0f}s")

    # ---- vs B0 配对检验（口径与 final_stats.py 一致）----
    root = Path(__file__).resolve().parents[2]
    b0 = json.loads((root / "results/real/b0_persample.json")
                    .read_text(encoding="utf-8"))
    v3 = json.loads((root / "results/real/train_real_report.json")
                    .read_text(encoding="utf-8"))
    b0_cd = v3["summary"]["_per_sample_CD"]["B0_mean"]
    from scipy.stats import wilcoxon
    tests = {}
    for m in [k for k in summary if not k.startswith("_")]:
        ps = summary["_per_sample_metrics"][m]
        cd = summary["_per_sample_CD"][m]
        mv = np.max(np.asarray(ps["morph"], float), axis=1)
        mb = np.max(np.asarray(b0["morph"], float), axis=1)
        row = {}
        for key, ours, ref in (("CD", cd, b0_cd), ("ry", ps["ry"], b0["ry"]),
                               ("rz", ps["rz"], b0["rz"]), ("morph", mv, mb)):
            row[key] = round(float(wilcoxon(ours, ref).pvalue), 5)
        fam = sorted([row["ry"], row["rz"], row["CD"]])
        row["holm_ry"] = round(min(fam[0] * 3, fam[1] * 2, fam[2]), 5)
        tests[m] = row
    summary["_b0_tests"] = tests

    out = Path(args.out) if args.out else root / "results" / "real_v9"
    out.mkdir(parents=True, exist_ok=True)
    report = {"config": {**CONFIG, "v9": V9},
              "n_samples": len(samples),
              "flip_mesh": [bool(x) for x in flip_mesh],
              "flip_tmpl": [bool(x) for x in flip_tmpl],
              "summary": summary}
    (out / "train_real_v9_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n{| method | CD↓ | F@0.05↑ | morph_max↓ | ry_RMSE↓ | rz_RMSE↓ "
          "| p_ry | p_rz | p_CD | holm_ry |}")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m, s in summary.items():
        if m.startswith("_"):
            continue
        t = tests[m]
        print(f"| {m} | {s['CD']:.4f} | {s['F@0.05']:.3f} | "
              f"{s['morph_max']:.4f} | {s['ry_RMSE']:.4f} | "
              f"{s['rz_RMSE']:.4f} | {t['ry']} | {t['rz']} | {t['CD']} | "
              f"{t['holm_ry']} |")
    print("\nsaved ->", (out / "train_real_v9_report.json"))
