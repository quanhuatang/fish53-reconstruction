# -*- coding: utf-8 -*-
"""FISH-SMAL v8：合成先验 + 真实校正两段式训练（任务3/4 实现）。

流程（LOPO 53 折，严格无泄漏）：
  每折：
    1. 形状空间 PCA 用训练标本拟合（同 v7）
    2. 合成数据：训练标本网格 × 8 视图 → 416 合成样本（特征同口径）
    3. 第一段 F：PLS（折内 CV 选成分数）拟合 [合成特征 → α]
       —— 正交投影无透视噪声，学到干净的「明暗→形状」映射
    4. 第二段 G：真实训练样本上 Δα = α − F(x_real) 的收缩岭回归
       （λ 折内 5 折 CV；λ→∞ 时 G=0 → 纯合成先验，不劣化保险）
    5. 预测：α̂ = F(x_test) + G(x_test) → 形状解码 → 评估

对照方法（同协议）：
  B0 均值形状（v7 报告的最强基线）
  V7_color_scal_shade+pls（原系统主线：均值基座 + 真实特征 PLS）
  V8 两段式（本方法）
  V8_F_only（仅合成先验，消融）
  V8_G_only（仅真实校正，≈v7，消融）

运行: python train_real_v8.py [--out ../../results/real_v8]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import train_real_v4 as V4mod
from train_real import (CONFIG, ROOT, DATASET, load_dataset, pca_fit, pca_encode,
                        pca_decode)
from train_real_v4 import (eval_full, v5_feats, _pls_cv, whiten_pca,
                           ridge_cv, shading_profile_abs, feat_color_lowdim)
from render_synthetic import synth_views, render_fish_view
from render_synthetic_v82 import synth_views_v82, fit_dv_law, amp_of

V8CFG = {
    "n_views": 8,
    "featset": "color_scal_shade_sym",   # v7 验证的最稳特征集（对称化 shading）
    "seed": 20261209,
}


def build_feats_matrix(samples, fset):
    return np.stack([v5_feats(s, fset) for s in samples])


def load_samples_with_shade():
    samples = load_dataset()
    for s in samples:
        img = cv2.imread(str(DATASET / f"images/{s['sid']}.jpg"))
        if img is None:
            from train_real import imread_cn
            img = imread_cn(DATASET / f"images/{s['sid']}.jpg")
        mask = cv2.imread(str(DATASET / f"masks/{s['sid']}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            data = np.fromfile(str(DATASET / f"masks/{s['sid']}.png"), dtype=np.uint8)
            mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        s["_shade"] = shading_profile_abs(img, mask)
        s["_color4"] = feat_color_lowdim(img, mask)
    return samples


def fit_F(X_syn, A_syn):
    """第一段：合成对上的 PLS（成分数折内 CV，复用 v7 的 _pls_cv 逻辑，
    但合成样本量大（416），直接 5 折 CV 选成分后全量拟合）。"""
    from sklearn.cross_decomposition import PLSRegression
    idx = np.arange(len(X_syn))
    best, best_err = None, np.inf
    for c in (2, 3, 4, 6, 8, 12):
        c = min(c, X_syn.shape[1], len(X_syn) - 1)
        if c < 1:
            continue
        errs = []
        for f in range(5):
            va = idx[idx % 5 == f]
            tr = idx[idx % 5 != f]
            if len(va) == 0 or len(tr) < 4:
                continue
            m = PLSRegression(n_components=c, scale=True)
            m.fit(X_syn[tr], A_syn[tr])
            errs.append(float(((m.predict(X_syn[va]) - A_syn[va]) ** 2).mean()))
        e = float(np.mean(errs)) if errs else np.inf
        if e < best_err:
            best_err, best = e, c
    m = PLSRegression(n_components=max(1, best), scale=True)
    m.fit(X_syn, A_syn)
    return m, best


def run_lopo_v8(samples, verbose=True):
    n = len(samples)
    envs = np.stack([s["env"] for s in samples])
    flat = envs.reshape(n, -1)
    fset = V8CFG["featset"]
    rng = np.random.default_rng(V8CFG["seed"])

    methods = ["B0_mean", "V7_pls", "V83_mix_pls", "V83_mix_ridge",
               "V83_mix_pls_synreal", "V83_weighted_pls"]
    results = {m: {"CD": [], "F": [], "morph": [], "ry": [], "rz": []} for m in methods}
    lam_hist = []

    # 真实样本特征（一次性）
    X_real = build_feats_matrix(samples, fset)

    for i in range(n):
        tr = [j for j in range(n) if j != i]
        pca = pca_fit(flat[tr], CONFIG["pca_k"])
        A_all = np.stack([pca_encode(pca, flat[j]) for j in range(n)])
        A_tr = A_all[tr]

        # ---- 合成数据（仅训练标本，v8.2：反荫蔽-体型律纹理）----
        dv_law = fit_dv_law([samples[j]["env"] for j in tr],
                            [samples[j]["fs3"] for j in tr])
        syn = []
        for j in tr:
            syn.extend(synth_views_v82(samples[j]["verts"], samples[j]["fs3"],
                                       samples[j]["env"], dv_law, rng,
                                       V8CFG["n_views"], render_fish_view,
                                       __import__("render_synthetic")))
        X_syn = build_feats_matrix(syn, fset)
        A_syn = np.stack([pca_encode(pca, flat_e.ravel()) for flat_e in
                          [s["env"].ravel() for s in syn]])

        # ---- v8.3：混合增强（synthetic-as-augmentation）----
        # 混合训练集：416 合成 + 52 真实（真实权重 w 倍：合成数量占优，
        # 加权保持真实分布的贡献）
        X_mix = np.vstack([X_syn, X_real[tr], X_real[tr]])
        A_mix = np.vstack([A_syn, A_tr, A_tr])       # 真实复制 2 份（w=2）
        X_mix_sr = np.vstack([X_syn, X_real[tr]])
        A_mix_sr = np.vstack([A_syn, A_tr])

        gt_env, gt_pts = envs[i], samples[i]["gt"]
        preds = {
            "B0_mean": A_tr.mean(0),
            "V7_pls": _pls_cv(X_real[tr], A_tr, X_real[i]),
            "V83_mix_pls": _pls_cv(X_mix, A_mix, X_real[i]),
            "V83_mix_pls_synreal": _pls_cv(X_mix_sr, A_mix_sr, X_real[i]),
        }
        # 加权版：真实 3 倍权重
        X_w = np.vstack([X_syn, X_real[tr], X_real[tr], X_real[tr]])
        A_w = np.vstack([A_syn, A_tr, A_tr, A_tr])
        preds["V83_weighted_pls"] = _pls_cv(X_w, A_w, X_real[i])

        # ridge 头对照（白化 + 共享 λ）
        kw = min(10, X_mix.shape[1], len(X_mix))
        Xw_mix = whiten_pca(X_mix, np.vstack([X_mix, X_real[i:i + 1]]), kw)
        d_pred, lam = ridge_cv(Xw_mix[:len(X_mix)], A_mix, Xw_mix[-1],
                               V4mod.V4["lambdas"])
        lam_hist.append(lam)
        mu_mix = A_mix.mean(0)
        preds["V83_mix_ridge"] = mu_mix + d_pred

        for m, a in preds.items():
            pred = pca_decode(pca, a).reshape(4, CONFIG["n_bins"])
            r = eval_full(pred, gt_env, gt_pts)
            for k_ in ("CD", "F", "morph", "ry", "rz"):
                results[m][k_].append(r[k_])

        if verbose and (i + 1) % 10 == 0:
            print(f"  fold {i+1}/{n}  lam={lam}")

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
        main = "V83_mix_pls"
        tests = {}
        for m in methods:
            if m == main:
                continue
            stat, p = wilcoxon(results[main]["CD"], results[m]["CD"])
            ry_p = wilcoxon(results[main]["ry"], results[m]["ry"])[1]
            rz_p = wilcoxon(results[main]["rz"], results[m]["rz"])[1]
            tests[f"{main} vs {m}"] = {
                "CD_p": round(float(p), 5), "ry_p": round(float(ry_p), 5),
                "rz_p": round(float(rz_p), 5),
                "CD_better": bool(np.mean(results[main]["CD"]) < np.mean(results[m]["CD"])),
            }
        summary["_stats"] = tests
    except ImportError:
        pass
    summary["_lambda_hist"] = {str(l): lam_hist.count(l) for l in V4mod.V4["lambdas"]}
    summary["_per_sample_CD"] = {m: [round(x, 5) for x in rr["CD"]]
                                 for m, rr in results.items()}
    summary["_per_sample_metrics"] = {m: {"ry": rr["ry"], "rz": rr["rz"]}
                                      for m, rr in results.items()}
    return summary


if __name__ == "__main__":
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("loading samples (with shading profiles) ...")
    samples = load_samples_with_shade()
    print(f"loaded {len(samples)} in {time.time()-t0:.1f}s")

    t1 = time.time()
    print("running v8 LOPO (synthetic prior + real correction) ...")
    summary = run_lopo_v8(samples)
    print(f"v8 LOPO done in {time.time()-t1:.0f}s")

    out = Path(args.out) if args.out else ROOT / "results" / "real_v83"
    out.mkdir(parents=True, exist_ok=True)
    report = {"config": {**CONFIG, "v8": V8CFG}, "n_samples": len(samples),
              "summary": summary}
    (out / "train_real_v83_report.json").write_text(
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
            print(f"  {k}: CD_p={v['CD_p']} ry_p={v['ry_p']} rz_p={v['rz_p']} "
                  f"better={v['CD_better']}")
    print("\nsaved ->", (out / "train_real_v8_report.json"))
