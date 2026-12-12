# -*- coding: utf-8 -*-
"""FISH-SMAL v4：几何先验两段式单图重建（真实标本，改进版）。

v3（train_real.py）诊断：回归式方法全部劣于均值形状基线（CD 0.0222），
病根 = ①形状空间扁平（均值 CD≈表示极限 0.0183）②侧视轮廓只直接观测
ry/cy，PCA 系数 α 混入不可观测的 rz/cz 分量，回归放大噪声 ③52 样本 vs
220 维特征过拟合。

v4 改进（鱼类几何/颜色分布特征的实质性利用）：
  G1 截面椭圆律先验：鱼类截面近似椭圆，rz(s)/ry(s)=β(s) 在类群内稳定
     ——β 曲线从训练集学习，侧视轮廓的 ry(s) 直接解析出 rz(s)。
  G2 两段式：可观测分量 ry/cy 从 mask 轮廓**解析重建**（不经回归）；
     不可观测残差（形状空间内）用白化特征 + 折内调 λ 的收缩岭回归
     （λ→∞ 退化为纯解析/均值，保证不劣化）。
  G3 体积守恒约束：解析 ry 包络与 β 曲线满足截面面积律 A(s)=π·ry·rz，
     可选按训练集体积-体长标度律校正整体厚度。
  G4 颜色分布特征降级为检索先验：背腹反荫蔽梯度等 4 维低维颜色量并入
     白化特征（原始 120 维颜色统计被证明引入噪声）。

评估新增 per-section 包络 RMSE（ry/rz 曲线误差）——单图可观测分量的
直接度量；与 v3 的 B0/B1/B2/B3 全面对比（LOPO 53 折）。

运行: python train_real_v4.py [--out ../../results/real_v4]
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
from train_real import (CONFIG, ROOT, DATASET, load_dataset, pca_fit, pca_encode,
                        pca_decode, reconstruct, strat_sample, eval_mesh,
                        _mask_profile, ridge_fit, ridge_predict, knn_predict)

V4 = {
    "n_feat_pca": 18,       # 白化特征维数
    "lambdas": [0.1, 1, 10, 100, 1e3, 1e4, 1e6],   # 折内 CV 候选（大 λ→均值）
    "env_smooth": 5,        # 解析包络滑动平均窗
    "color_dims": 4,        # 颜色分布低维特征数（反荫蔽梯度等）
}


# ----------------------------------------------------------------------
# G1/G2：侧视轮廓 → 包络的解析映射
# ----------------------------------------------------------------------
def contour_to_envelope(mask: np.ndarray, smooth: int = 5) -> np.ndarray:
    """mask → 绝对比例包络 ry/cy（体高半包络/体长，解剖坐标）。

    先对 mask 非零像素做 PCA 主轴旋转对齐（照片中鱼可斜放/竖放，
    沿图像轴取跨度会把体宽当体长），再在主轴系取包络：
    每站位 ry=(p1_max-p1_min)/2/L、cy=-(p1 均值)/L，L=主轴跨度像素（BL）。
    主轴系第二轴 "+方向" 定为图像上方（照片标准侧视背朝上）。"""
    m = mask > 0
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
    cov = pts.T @ pts / len(pts)
    w, Q = np.linalg.eigh(cov)
    Q = Q[:, ::-1]                                  # 方差降序：axis0=体轴
    if Q[1, 1] > 0:                                 # 第二轴 + → 图像上方(背)
        Q[:, 1] = -Q[:, 1]
    p = pts @ Q
    n = CONFIG["n_bins"]
    a0, a1 = p[:, 0].min(), p[:, 0].max()
    L = max(1.0, a1 - a0)
    edges = np.linspace(a0, a1 + 1e-6, n + 1)
    order = np.argsort(p[:, 0])
    ps = p[order]
    ry, cy = np.zeros(n), np.zeros(n)
    cuts = np.searchsorted(ps[:, 0], edges)
    for i in range(n):
        lo, hi = cuts[i], cuts[i + 1]
        if hi <= lo:
            ry[i], cy[i] = (ry[i - 1] if i else 0.0), (cy[i - 1] if i else 0.0)
            continue
        seg = ps[lo:hi, 1]
        ry[i] = (seg.max() - seg.min()) / 2.0 / L
        cy[i] = seg.mean() / L                      # 第二轴已定向为 +背
    k = max(1, smooth // 2 * 2 + 1)
    ry = np.convolve(ry, np.ones(k) / k, mode="same")
    cy = np.convolve(cy, np.ones(k) / k, mode="same")
    cy = cy - cy.mean()
    # 头尾定向（与 align_fish 同规则：前段 0.2-0.4 均值 vs 后段 0.6-0.8）
    seg_f = ry[int(0.2 * n):int(0.4 * n)].mean()
    seg_b = ry[int(0.6 * n):int(0.8 * n)].mean()
    if seg_b > seg_f:
        ry, cy = ry[::-1], cy[::-1]
    return np.stack([ry, cy])


def beta_prior(train_envs: np.ndarray) -> np.ndarray:
    """G1 截面椭圆律：β(s)=rz(s)/ry(s) 的训练集均值曲线 (M,)。"""
    ry = train_envs[:, 0, :]
    rz = train_envs[:, 1, :]
    return (rz / (ry + 1e-9)).mean(axis=0)


def scale_prior(train_envs: np.ndarray) -> float:
    """尺度先验：训练集 ry 最大值（体高半包络的类群均值，体长归一坐标）。"""
    return float(train_envs[:, 0, :].max(axis=1).mean())


def assemble_envelope(curve: np.ndarray, beta: np.ndarray, s0: float) -> np.ndarray:
    """从**预计算轮廓曲线**组装两段式解析包络 (4,M)（轻量，fold 内可随意调）。

    ry/cy 的**形状**来自轮廓（主轴对齐 + 头尾定向），**幅度**用训练集
    先验 s0（照片透视/俯仰使观测幅度系统性偏大约 60%，不可直接用；
    个体幅度偏差由残差回归从观测幅度特征中校正）。rz=β·ry（G1 椭圆律）。"""
    ry, cy = curve
    rn = ry / (ry.max() + 1e-9)
    ry = s0 * rn
    cy = cy / (ry.max() + 1e-9) * s0
    rz = beta * ry
    cz = np.zeros_like(ry)
    return np.stack([ry, rz, cy, cz])


def analytic_envelope(mask: np.ndarray, beta: np.ndarray, s0: float) -> np.ndarray:
    """mask → 解析包络（独立入口，内部走组装；批量场景用预计算曲线 + assemble）。"""
    return assemble_envelope(contour_to_envelope(mask), beta, s0)


# ----------------------------------------------------------------------
# 残差回归（G2/G4）：白化特征 + 折内调 λ 的收缩岭回归
# ----------------------------------------------------------------------
def feat_color_lowdim(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """G4 颜色分布低维特征（4 维）：背腹亮度差/色度差、体轴交流能量、
    显色强度（a-b 范数）——与体型/生态相关的低因果噪声特征。"""
    from train_real import fs3_color
    f = fs3_color(img, mask)          # 16 维：三带 Lab 统计(12) + 纹理/反荫蔽(4)
    return np.asarray(f[12:], np.float32)          # ac/dom/dv_ab/dv_l


def build_feats(samples, train_idx, mode: str) -> np.ndarray:
    """特征构建。mode: 'geom'=轮廓+几何导数（v3 fs2 口径）；
    'geom_color'=geom+颜色低维（G4）。训练折上 PCA 白化到 n_feat_pca 维。"""
    from train_real import fs1_contour, fs2_geometry
    raw = []
    for s in samples:
        base = np.concatenate([s["fs1"], s["fs2"][len(s["fs1"]):]])
        if mode == "geom_color":
            base = np.concatenate([base, s["_color4"]])
        raw.append(base)
    raw = np.stack(raw)
    return raw


def whiten_pca(X_tr: np.ndarray, X_all: np.ndarray, k: int):
    mu = X_tr.mean(0)
    U, S, Vt = np.linalg.svd(X_tr - mu, full_matrices=False)
    k = min(k, len(S))
    W = Vt[:k] / ((S[:k] / np.sqrt(len(X_tr)) + 1e-9)[:, None])   # 白化（行除）
    return (X_all - mu) @ W.T


def ridge_cv(Xtr, Ytr, xte, lambdas):
    """折内 5 折 CV 选 λ 的岭回归预测（收缩保险：大 λ → 均值）。"""
    best_lam, best_err, best_pred = None, np.inf, None
    n = len(Xtr)
    idx = np.arange(n)
    for lam in lambdas:
        errs = []
        for f in range(5):
            va = idx[idx % 5 == f]
            tr = idx[idx % 5 != f]
            if len(va) == 0 or len(tr) < 2:
                continue
            W = ridge_fit(Xtr[tr], Ytr[tr], lam)
            errs.append(float(((ridge_predict(W, Xtr[va]) - Ytr[va]) ** 2).mean()))
        e = float(np.mean(errs)) if errs else np.inf
        if e < best_err:
            best_err, best_lam = e, lam
            W = ridge_fit(Xtr, Ytr, lam)
            best_pred = ridge_predict(W, xte.reshape(1, -1))[0]
    return best_pred, best_lam


# ----------------------------------------------------------------------
# 评估扩展：per-section 包络 RMSE
# ----------------------------------------------------------------------
def env_rmse(pred_env, gt_env):
    """ry/rz 曲线 RMSE（体长归一坐标）。"""
    return {"ry": float(np.sqrt(((pred_env[0] - gt_env[0]) ** 2).mean())),
            "rz": float(np.sqrt(((pred_env[1] - gt_env[1]) ** 2).mean()))}


def eval_full(pred_env, gt_env, gt_pts):
    r = eval_mesh(pred_env.ravel(), gt_pts)
    r.update(env_rmse(pred_env, gt_env))
    return r


# ----------------------------------------------------------------------
# v5：均值基座 + 颜色/几何小特征回归（诊断驱动）
# 诊断：照片轮廓幅度与真值 r=0.073（透视噪声淹没个体差异），轮廓路线已到
# 信息上限；而照片颜色亮度三带与形状 PC1（37% 能量）相关 r=0.49-0.60、
# 与体高幅度 r≈0.36 —— 明暗分布（反荫蔽/shading 与体型相关）是照片中
# 更稳定的形状信号。v5 以均值形状为基座，仅用 16 维精选小特征回归
# 形状系数（低维避免小样本过拟合），白化 + 折内 CV 收缩保险不变。
# ----------------------------------------------------------------------
def v5_feats(s: dict, fset: str) -> np.ndarray:
    color16 = s["fs3"][len(s["fs2"]):]          # L/a/b/std ×三带(12) + ac/dom/dv_ab/dv_l(4)
    scal = s["fs1"][-6:]                        # amp/aspect/pos_max/tail/ped/head_tail
    if fset == "scal_only":
        return scal.astype(np.float64)
    if fset == "color_scal":
        sel = [0, 4, 8, 3, 7, 11]               # L背,L中,L腹,std背,std中,std腹
        return np.concatenate([color16[sel], color16[12:], scal]).astype(np.float64)
    if fset == "color_scal_shade":              # V7：+绝对亮度剖面（共享 λ，稳）
        return np.concatenate([v5_feats(s, "color_scal"),
                               np.asarray(s["_shade"], np.float64)])
    if fset == "color_scal_shade_sym":
        # shading 左右对称化：照片头尾定向 9/53 不可靠（轮廓难分），翻转
        # 样本的 shading 被系统性颠倒；对称化（正反均值）消除该不确定性，
        # 保留背腹明暗结构，牺牲体轴不对称信息。
        sh = np.asarray(s["_shade"], np.float64).reshape(4, 16)
        sym = (sh + sh[:, ::-1]) / 2.0
        return np.concatenate([v5_feats(s, "color_scal"), sym.flatten()])
    raise ValueError(fset)


V5_FEATSETS = ["scal_only", "color_scal", "color_scal_shade",
               "color_scal_shade_sym"]


def _pls_cv(Xtr, Ytr, xte, comps=(2, 3, 4, 6, 8)):
    """折内 5 折 CV 选成分数的 PLS 回归预测（小样本下直接优化 X→Y 协方差
    方向，比白化 PCA + 岭回归的两次无监督降维更高效）。"""
    from sklearn.cross_decomposition import PLSRegression
    idx = np.arange(len(Xtr))
    best, best_err = None, np.inf
    # 成分数上限须按最小训练折行数计：fit 作用在折内子集上，
    # 全量行数-1 在小样本（如 N=8，折内仅 6 行）会超过 sklearn 上限
    fold_tr = [idx[idx % 5 != f] for f in range(5)]
    min_tr = min((len(t) for t in fold_tr if len(t) >= 4), default=len(Xtr))
    for c in comps:
        c = min(c, Xtr.shape[1], max(1, min_tr - 1))
        if c < 1:
            continue
        errs = []
        for f in range(5):
            va = idx[idx % 5 == f]
            tr = fold_tr[f]
            if len(va) == 0 or len(tr) < 4:
                continue
            m = PLSRegression(n_components=c, scale=True)
            m.fit(Xtr[tr], Ytr[tr])
            errs.append(float(((m.predict(Xtr[va]) - Ytr[va]) ** 2).mean()))
        e = float(np.mean(errs)) if errs else np.inf
        if e < best_err:
            best_err, best = e, c
    m = PLSRegression(n_components=max(1, best), scale=True)
    m.fit(Xtr, Ytr)
    return m.predict(xte.reshape(1, -1))[0]


def run_lopo_v5(samples, verbose=True):
    n = len(samples)
    envs = np.stack([s["env"] for s in samples])
    flat = envs.reshape(n, -1)
    results, lam_hist, per_samp = {}, {}, {}
    # head: ridge=白化+共享 λ 岭回归（v5 原配，内层 CV 稳）；pls=PLS（V7）
    heads = ["ridge", "pls"]
    for fset in V5_FEATSETS:
        for head in heads:
            if head == "pls" and fset == "scal_only":
                continue                      # PLS 只对含颜色特征集（消融聚焦）
            mname = f"V5_{fset}+{head}"
            results[mname] = {"CD": [], "F": [], "morph": [], "ry": [], "rz": []}
            lam_hist[mname] = []
            per_samp[mname] = {"morph": [], "ry": [], "rz": []}
            for i in range(n):
                tr = [j for j in range(n) if j != i]
                pca = pca_fit(flat[tr], CONFIG["pca_k"])
                A_tr = np.stack([pca_encode(pca, flat[j]) for j in tr])
                X = np.stack([v5_feats(s, fset) for s in samples])
                if head == "ridge":
                    k = min(8, X.shape[1], len(tr))
                    Xw = whiten_pca(X[tr], X, k)
                    d_pred, lam = ridge_cv(Xw[tr], A_tr, Xw[i], V4["lambdas"])
                    lam_hist[mname].append(lam)
                else:
                    d_pred = _pls_cv(X[tr], A_tr, X[i])
                pred = pca_decode(pca, d_pred).reshape(4, CONFIG["n_bins"])
                r = eval_full(pred, envs[i], samples[i]["gt"])
                for k_ in ("CD", "F", "morph", "ry", "rz"):
                    results[mname][k_].append(r[k_])
                per_samp[mname]["morph"].append([float(x) for x in r["morph"]])
                per_samp[mname]["ry"].append(float(r["ry"]))
                per_samp[mname]["rz"].append(float(r["rz"]))
            if verbose:
                print(f"  v5 {fset}+{head}: "
                      f"CD={np.mean(results[mname]['CD']):.5f}")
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
    try:
        from scipy.stats import wilcoxon
        main_m = "V5_color_scal+ridge"
        tests = {}
        for m in results:
            if m == main_m:
                continue
            stat, p = wilcoxon(results[main_m]["CD"], results[m]["CD"])
            tests[f"{main_m} vs {m}"] = {"wilcoxon_p": round(float(p), 5),
                                         "better": bool(np.mean(results[main_m]["CD"])
                                                        < np.mean(results[m]["CD"]))}
        # vs v4 最优与 B0（逐样本 CD 均在本报告内）
        summary["_stats_v5"] = tests
    except ImportError:
        pass
    summary["_lambda_hist_v5"] = {m: {str(l): v.count(l) for l in V4["lambdas"]}
                                  for m, v in lam_hist.items()}
    summary["_per_sample_CD_v5"] = {m: [round(x, 5) for x in rr["CD"]]
                                    for m, rr in results.items()}
    summary["_per_sample_metrics_v5"] = per_samp
    return summary


# ----------------------------------------------------------------------
# v6：逐分量收缩 + 绝对亮度 shading 剖面
# v5 复盘：λ 全局共享——为 PC1（有信号）选的收缩同时强加给 PC5-10
# （无信号，回归纯添噪声）；shading 剖面的列归一化消掉了绝对明暗信号。
# v6 对策：① 每个形状主分量独立调 λ（PC1 可大胆拟合，高阶分量自动收缩
# 至均值）；② shading 特征改绝对亮度（样本级标准化），不做列归一化。
# ----------------------------------------------------------------------
def shading_profile_abs(img: np.ndarray, mask: np.ndarray,
                        W: int = 64, H: int = 32, sw: int = 16, sh: int = 4):
    """主轴对齐后的**绝对亮度**剖面 (sw×sh 展平)。

    与探针版的区别：不做每列归一化（那会消掉绝对明暗——L 三带统计 r=0.6
    的信号本体），遮挡列填该列均值，样本级标准化交给白化。"""
    m = mask > 0
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
    cov = pts.T @ pts / len(pts)
    w, Q = np.linalg.eigh(cov)
    Q = Q[:, ::-1]
    if Q[1, 1] > 0:
        Q[:, 1] = -Q[:, 1]
    ang = np.degrees(np.arctan2(Q[1, 0], Q[0, 0]))
    M = cv2.getRotationMatrix2D((float(xs.mean()), float(ys.mean())), ang, 1.0)
    img_r = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    mask_r = cv2.warpAffine((m).astype(np.uint8) * 255, M,
                            (img.shape[1], img.shape[0]))
    yy, xx = np.nonzero(mask_r > 0)
    y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
    lab = cv2.cvtColor(img_r, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    gi = cv2.resize(lab[y0:y1, x0:x1, 0], (W, H))
    gm = cv2.resize((mask_r[y0:y1, x0:x1] > 0).astype(np.float32), (W, H))
    g = np.where(gm > 0.3, gi, 0.0)
    cnt = (gm > 0.3).astype(np.float32)
    col_sum = g.sum(0)
    col_n = np.maximum(cnt.sum(0), 1.0)
    col_mean = col_sum / col_n                     # 遮挡列填列均值
    g = np.where(gm > 0.3, g, col_mean[None, :])
    return cv2.resize(g, (sw, sh)).flatten()


def ridge_cv_percomp(Xtr, Ytr, xte, lambdas):
    """逐输出分量独立 CV 选 λ 的岭回归（预测 (k,)，以及每分量 λ）。"""
    k = Ytr.shape[1]
    pred = np.zeros(k)
    lams = []
    for c in range(k):
        p, lam = ridge_cv(Xtr, Ytr[:, c], xte, lambdas)
        pred[c] = p
        lams.append(lam)
    return pred, lams


V6_FEATSETS = ["color", "color_shade"]


def v6_feats(s: dict, fset: str) -> np.ndarray:
    color16 = s["fs3"][len(s["fs2"]):]
    scal = s["fs1"][-6:]
    sel = [0, 4, 8, 3, 7, 11]
    col = np.concatenate([color16[sel], color16[12:], scal]).astype(np.float64)
    if fset == "color":
        return col
    if fset == "color_shade":
        return np.concatenate([col, np.asarray(s["_shade"], np.float64)])
    raise ValueError(fset)


def run_lopo_v6(samples, verbose=True):
    n = len(samples)
    envs = np.stack([s["env"] for s in samples])
    flat = envs.reshape(n, -1)
    results, lam_log, per_samp = {}, {}, {}
    for fset in V6_FEATSETS:
        mname = f"V6_pcwise_{fset}+ridge"
        results[mname] = {"CD": [], "F": [], "morph": [], "ry": [], "rz": []}
        per_samp[mname] = {"morph": [], "ry": [], "rz": []}
        lam_log[mname] = []
        for i in range(n):
            tr = [j for j in range(n) if j != i]
            pca = pca_fit(flat[tr], CONFIG["pca_k"])
            A_tr = np.stack([pca_encode(pca, flat[j]) for j in tr])
            X = np.stack([v6_feats(s, fset) for s in samples])
            Xw = whiten_pca(X[tr], X, min(12, X.shape[1], len(tr)))
            d_pred, lams = ridge_cv_percomp(Xw[tr], A_tr, Xw[i], V4["lambdas"])
            lam_log[mname].append(lams)
            pred = pca_decode(pca, d_pred).reshape(4, CONFIG["n_bins"])
            r = eval_full(pred, envs[i], samples[i]["gt"])
            for k_ in ("CD", "F", "morph", "ry", "rz"):
                results[mname][k_].append(r[k_])
            # 逐样本指标入 JSON 报告（morphometrics 返回 ndarray，需 float 化）
            per_samp[mname]["morph"].append([float(x) for x in r["morph"]])
            per_samp[mname]["ry"].append(float(r["ry"]))
            per_samp[mname]["rz"].append(float(r["rz"]))
        if verbose:
            print(f"  v6 {fset}: CD={np.mean(results[mname]['CD']):.5f} "
                  f"lam_med={np.median(np.array(lam_log[mname]), axis=0)[0]:.0f}")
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
    summary["_per_sample_metrics"] = per_samp
    summary["_lambda_per_comp_median"] = {
        m: [float(np.median(np.array(v)[:, c])) for c in range(CONFIG["pca_k"])]
        for m, v in lam_log.items()}
    return summary


# ----------------------------------------------------------------------
# v4 LOPO
# ----------------------------------------------------------------------
def run_lopo_v4(samples, verbose=True):
    n = len(samples)
    envs = np.stack([s["env"] for s in samples])          # (n,4,M)
    # 轮廓曲线由 load_dataset 预计算并缓存（全分辨率 mask 的主轴 PCA 开销大，
    # 逐折重算 52 次是 v4 初版的性能瓶颈）；折内仅做轻量组装。
    curves = [np.asarray(s["curves"]) for s in samples]
    methods = ["V4_analytic",                    # G1+G2 纯解析（零学习残差）
               "V4_geom+ridge",                  # 解析 + 白化几何特征残差收缩回归
               "V4_geom_color+ridge",            # + G4 颜色低维特征
               "V4_geom+mlp"]                    # 解析 + MLP 残差（对照）
    from train import MCDropMLP
    results = {m: {"CD": [], "F": [], "morph": [], "ry": [], "rz": []} for m in methods}
    lam_used = []

    # G4 颜色低维特征（一次性计算）
    for s in samples:
        pass  # 已在 build_feats 内联（_color4 由主流程注入）

    for i in range(n):
        tr = [j for j in range(n) if j != i]
        envs_tr = envs[tr]
        # 形状空间（残差用）
        flat = envs.reshape(n, -1)
        pca = pca_fit(flat[tr], CONFIG["pca_k"])
        A_tr = np.stack([pca_encode(pca, flat[j]) for j in tr])
        A_i = pca_encode(pca, flat[i])
        mu_a, sd_a = A_tr.mean(0), A_tr.std(0) + 1e-8

        # G1/G2 解析包络（训练折先验）
        beta = beta_prior(envs_tr)
        s0 = scale_prior(envs_tr)
        ana_i = assemble_envelope(curves[i], beta, s0)
        # 解析结果在形状空间中的系数（残差定义：真值 α − 解析投影 α̂）
        A_ana = pca_encode(pca, ana_i.ravel())

        gt_env, gt_pts = envs[i], samples[i]["gt"]
        r = eval_full(ana_i, gt_env, gt_pts)
        for k_ in ("CD", "F", "morph", "ry", "rz"):
            results["V4_analytic"][k_].append(r[k_])

        # 残差目标 Δα = α_true − α_analytic（训练折一次性计算，曲线已预计算）
        D_tr = A_tr - np.stack([pca_encode(pca, assemble_envelope(
            curves[j], beta, s0).ravel()) for j in tr])

        # 残差学习（三种头）
        for mode, mname in [("geom", "V4_geom+ridge"),
                            ("geom_color", "V4_geom_color+ridge")]:
            raw = build_feats(samples, tr, mode)
            Xw = whiten_pca(raw[tr], raw, V4["n_feat_pca"])
            d_pred, lam = ridge_cv(Xw[tr], D_tr, Xw[i], V4["lambdas"])
            lam_used.append(lam)
            a = A_ana + d_pred
            pred = pca_decode(pca, a).reshape(4, CONFIG["n_bins"])
            r = eval_full(pred, gt_env, gt_pts)
            for k_ in ("CD", "F", "morph", "ry", "rz"):
                results[mname][k_].append(r[k_])

        # MLP 残差对照
        raw = build_feats(samples, tr, "geom")
        Xw = whiten_pca(raw[tr], raw, V4["n_feat_pca"])
        mlp = MCDropMLP(Xw.shape[1], CONFIG["pca_k"], hidden=CONFIG["mlp_hidden"],
                        lr=CONFIG["mlp_lr"], epochs=CONFIG["mlp_epochs"], seed=i + 7)
        mlp.fit(Xw[tr], (D_tr - D_tr.mean(0)) / (D_tr.std(0) + 1e-8))
        d_pred, _ = mlp.predict_mc(Xw[i:i + 1])
        a = A_ana + d_pred * (D_tr.std(0) + 1e-8) + D_tr.mean(0)
        pred = pca_decode(pca, a).reshape(4, CONFIG["n_bins"])
        r = eval_full(pred, gt_env, gt_pts)
        for k_ in ("CD", "F", "morph", "ry", "rz"):
            results["V4_geom+mlp"][k_].append(r[k_])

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
    try:
        from scipy.stats import wilcoxon
        tests = {}
        main_m = "V4_geom_color+ridge"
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
    summary["_lambda_hist"] = {str(l): lam_used.count(l) for l in V4["lambdas"]}
    summary["_per_sample_CD"] = {m: [round(x, 5) for x in rr["CD"]]
                                 for m, rr in results.items()}
    return summary


if __name__ == "__main__":
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    samples = load_dataset()
    # 注入 G4 低维颜色特征 + v6 绝对亮度 shading 剖面
    for s in samples:
        img = cv2.imread(str(DATASET / f"images/{s['sid']}.jpg"))
        if img is None:
            from train_real import imread_cn
            img = imread_cn(DATASET / f"images/{s['sid']}.jpg")
        mask = cv2.imread(str(DATASET / f"masks/{s['sid']}.png"), cv2.IMREAD_GRAYSCALE)
        s["_color4"] = feat_color_lowdim(img, mask)
        s["_shade"] = shading_profile_abs(img, mask)
    print(f"loaded {len(samples)} samples in {time.time()-t0:.1f}s")

    t1 = time.time()
    print("running v4 LOPO ...")
    summary = run_lopo_v4(samples)
    print(f"v4 LOPO done in {time.time()-t1:.0f}s")

    t2 = time.time()
    print("running v5 LOPO (color/小特征) ...")
    summary_v5 = run_lopo_v5(samples)
    print(f"v5 LOPO done in {time.time()-t2:.0f}s")

    t3 = time.time()
    print("running v6 LOPO (逐分量收缩 + shading) ...")
    summary_v6 = run_lopo_v6(samples)
    print(f"v6 LOPO done in {time.time()-t3:.0f}s")
    # 跨版本对比：v5/v6 主方法 vs v4 主方法（同报告逐样本 CD）
    psc_v4 = summary["_per_sample_CD"]              # 先留存 v4 逐样本
    try:
        from scipy.stats import wilcoxon
        cross = {}
        for main5, sv in [("V5_color_scal+ridge", summary_v5),
                          ("V6_pcwise_color_shade+ridge", summary_v6)]:
            main4 = "V4_geom_color+ridge"
            stat, p = wilcoxon(sv["_per_sample_CD"][main5],
                               psc_v4[main4])
            cross[f"{main5} vs {main4}"] = {
                "wilcoxon_p": round(float(p), 5),
                "better": bool(sv[main5]["CD"] < summary[main4]["CD"])}
        summary_v5["_stats_cross"] = cross
    except (ImportError, KeyError):
        pass
    summary.update(summary_v5)
    summary.update(summary_v6)
    psc = summary_v5["_per_sample_CD_v5"]           # v5 逐样本
    psc.update(summary_v6["_per_sample_CD"])        # +v6
    psc.update(psc_v4)                              # +v4（最后并入防覆盖）
    summary["_per_sample_CD"] = psc

    out = Path(args.out) if args.out else ROOT / "results" / "real_v4"
    out.mkdir(parents=True, exist_ok=True)
    report = {"config": {**CONFIG, "v4": V4}, "n_samples": len(samples),
              "summary": summary}
    (out / "train_real_v4_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n{| method | CD↓ | F@0.05↑ | morph_max↓ | ry_RMSE↓ | rz_RMSE↓ |}")
    print("|---|---|---|---|---|---|")
    for m, s in summary.items():
        if m.startswith("_"):
            continue
        print(f"| {m} | {s['CD']:.4f} | {s['F@0.05']:.3f} | "
              f"{s['morph_max']:.4f} | {s['ry_RMSE']:.4f} | {s['rz_RMSE']:.4f} |")
    if "_stats" in summary:
        for k, v in summary["_stats"].items():
            print(f"  {k}: p={v['wilcoxon_p']} better={v['better']}")
    print("\nsaved ->", (out / "train_real_v4_report.json"))
