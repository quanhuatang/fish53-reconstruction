# -*- coding: utf-8 -*-
"""v10：v1.1.1 GT 修复后的信号榨取（显著性恢复第三轮）。

信息论诊断（2026-12-12，修复后数据）：
  - 轮廓归一形状偏离 vs 真值形状偏离 r=-0.02 → 轮廓形状路线信息死，
    任何逐站位轮廓校准无法超过 B0（V9a 实测 ry=B0 证实）；
  - 轮廓幅度 vs 真值幅度 r=0.341；
  - 颜色三带亮度 vs 形状 PC1 r≈0.49-0.51（V7 全局向量已在用）；
  - 修复后 B0 变强（CD 0.0210 / ry 0.0091 / rz 0.0041），
    V7 ry p=0.0835、rz p=0.0211（Holm×3=0.063 未过线）。

本轮方法（全部折内学习，无泄漏）：
  V7_ref        复刻 V7（PLS on color16sel+color4+scal+shade64），基准确认；
  V10a_shrink   V7 + kNN 距离置信收缩 α←w·α（w=exp(-d/τ)，τ 折内嵌套
                5 折 CV 选；不确定样本拉近 B0，压缩 Wilcoxon 秩尾部损失）；
  V10b_ens      V7 与「校准基座+V7特征残差PLS」的 α 等权集成；
  V10c_stcolor  V7 特征 + 逐站位 Lab 亮度剖面（32×6，shade_map）单段 PLS。

输出：results/real_v10/train_real_v10_report.json（含 _b0_tests Holm 族）
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from train_real import (CONFIG, DATASET, load_dataset, pca_fit, pca_encode,
                        pca_decode)
from train_real_v4 import v5_feats, _pls_cv, eval_full
from train_real_v9 import (V9, shade_map, choose_lambdas, calib_envelope)

M = CONFIG["n_bins"]


# ---------------------------------------------------------------- 收缩
def knn_dist(Xtr: np.ndarray, xte: np.ndarray, k: int = 5) -> float:
    """测试特征到训练集 k 近邻的平均欧氏距离（特征已标准化）。"""
    d = np.linalg.norm(Xtr - xte[None, :], axis=1)
    return float(np.sort(d)[:k].mean())


def pls_alpha(Xtr, A_tr, xte) -> np.ndarray:
    return _pls_cv(Xtr, A_tr, xte)


def choose_tau(Xtr, A_tr, verbose=False) -> tuple[float, np.ndarray, np.ndarray]:
    """折内嵌套 5 折 CV 选收缩尺度 τ。

    对每个内层验证样本：PLS 预测 α、计算到内层训练集的 kNN 距离 d；
    τ 候选 = 该折距离分布的分位数 {q30, q50, q70, q90, ∞}，
    选使收缩后 α 误差最小的 τ。返回 (τ, 标准化统计量 mu/sd 供测试折)。"""
    idx = np.arange(len(Xtr))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xn = (Xtr - mu) / sd
    # 内层预测与距离
    preds, dists, true = [], [], []
    for f in range(5):
        va = idx[idx % 5 == f]
        trf = idx[idx % 5 != f]
        if len(va) == 0 or len(trf) < 6:
            continue
        m2, s2 = Xtr[trf].mean(0), Xtr[trf].std(0) + 1e-9
        X2 = (Xtr - m2) / s2
        for j in va:
            preds.append(pls_alpha(Xtr[trf], A_tr[trf], Xtr[j]))
            dists.append(knn_dist(X2[trf], X2[j]))
            true.append(A_tr[j])
    preds, dists, true = np.asarray(preds), np.asarray(dists), np.asarray(true)
    taus = list(np.quantile(dists, [0.3, 0.5, 0.7, 0.9])) + [np.inf]
    best_tau, best_err = np.inf, np.inf
    for tau in taus:
        w = np.exp(-dists / tau) if np.isfinite(tau) else np.ones_like(dists)
        err = float((((preds * w[:, None]) - true) ** 2).sum(1).mean())
        if err < best_err:
            best_err, best_tau = err, tau
    return float(best_tau), mu, sd


# ---------------------------------------------------------------- LOPO
def run_lopo_v10(samples, verbose=True):
    n = len(samples)
    envs = np.stack([s["env"] for s in samples])
    flat = envs.reshape(n, -1)
    curves = [s["curves"] for s in samples]
    X_v7 = np.stack([v5_feats(s, "color_scal_shade") for s in samples])
    X_st = np.stack([np.asarray(s["_smap"], np.float64) for s in samples])
    X_c = np.concatenate([X_v7, X_st], axis=1)

    methods = ["V7_ref", "V10a_shrink", "V10b_ens", "V10c_stcolor"]
    results = {m: {"CD": [], "F": [], "morph": [], "ry": [], "rz": []}
               for m in methods}
    diag = {"amp_err": [], "shape_err": [], "ry_err": []}

    for i in range(n):
        tr = [j for j in range(n) if j != i]
        pca = pca_fit(flat[tr], CONFIG["pca_k"])
        A_tr = np.stack([pca_encode(pca, flat[j]) for j in tr])
        a0 = np.zeros(CONFIG["pca_k"])

        # ---- V7 基准 ----
        a_v7 = pls_alpha(X_v7[tr], A_tr, X_v7[i])

        # ---- V10a 收缩 ----
        tau, mu, sd = choose_tau(X_v7[tr], A_tr)
        Xin = (X_v7 - mu) / sd
        d_i = knn_dist(Xin[tr], Xin[i])
        w = np.exp(-d_i / tau) if np.isfinite(tau) else 1.0
        a_shr = w * a_v7

        # ---- V10b 校准基座 + 残差 → 集成 ----
        lam = choose_lambdas([curves[j] for j in tr], envs[tr],
                             V9["win"], V9["lambdas"])
        base_te = calib_envelope(curves[i], [curves[j] for j in tr],
                                 envs[tr], V9["win"], lam)
        a_base_te = pca_encode(pca, base_te.ravel())
        # 训练残差目标：每样本基座由其余训练样本的校准给出（折内留一）
        a_base_tr = np.stack([
            pca_encode(pca, calib_envelope(curves[j],
                                           [curves[k] for k in tr if k != j],
                                           envs[[k for k in tr if k != j]],
                                           V9["win"], lam).ravel())
            for j in tr])
        d_res = _pls_cv(X_v7[tr], A_tr - a_base_tr, X_v7[i])
        a_v9b = a_base_te + d_res
        a_ens = 0.5 * (a_v7 + a_v9b)

        # ---- V10c 逐站位颜色 ----
        a_st = pls_alpha(X_c[tr], A_tr, X_c[i])

        for mname, a in (("V7_ref", a_v7), ("V10a_shrink", a_shr),
                         ("V10b_ens", a_ens), ("V10c_stcolor", a_st)):
            pred = pca_decode(pca, a).reshape(4, M)
            r = eval_full(pred, envs[i], samples[i]["gt"])
            for k_ in ("CD", "F", "morph", "ry", "rz"):
                results[mname][k_].append(r[k_])

        # 诊断：V7 ry 误差的幅度/形状分解
        pred = pca_decode(pca, a_v7).reshape(4, M)
        ap, ag = pred[0].max(), envs[i][0].max()
        sp = pred[0] / (ap + 1e-9)
        sg = envs[i][0] / (ag + 1e-9)
        amp_part = abs(ap - ag) * float(np.sqrt((sg ** 2).mean()))
        shape_part = float(np.sqrt((((ap * sp - ag * sg)) ** 2).mean()))
        diag["amp_err"].append(amp_part)
        diag["shape_err"].append(shape_part)
        diag["ry_err"].append(float(np.sqrt(((pred[0] - envs[i][0]) ** 2).mean())))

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
                                          "ry": [float(x) for x in rr["ry"]],
                                          "rz": [float(x) for x in rr["rz"]]}
                                      for m, rr in results.items()}
    summary["_v7_diag"] = {k: [float(x) for x in v] for k, v in diag.items()}
    return summary


# ---------------------------------------------------------------- 主流程
def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    samples = load_dataset()
    for s in samples:
        img = cv2.imread(str(DATASET / f"images/{s['sid']}.jpg"))
        if img is None:
            from train_real import imread_cn
            img = imread_cn(DATASET / f"images/{s['sid']}.jpg")
        mask = cv2.imread(str(DATASET / f"masks/{s['sid']}.png"),
                          cv2.IMREAD_GRAYSCALE)
        if mask is None:
            data = np.fromfile(str(DATASET / f"masks/{s['sid']}.png"),
                               dtype=np.uint8)
            mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        from train_real_v4 import shading_profile_abs
        s["_shade"] = shading_profile_abs(img, mask)
        s["_smap"] = shade_map(img, mask).ravel()
    print(f"loaded {len(samples)} samples in {time.time()-t0:.1f}s")

    t1 = time.time()
    print("running v10 LOPO ...")
    summary = run_lopo_v10(samples)
    print(f"v10 LOPO done in {time.time()-t1:.0f}s")

    d = summary["_v7_diag"]
    amp = np.asarray(d["amp_err"]); shp = np.asarray(d["shape_err"])
    print(f"V7 ry 误差分解: 幅度项 {amp.mean():.5f} / 形状项 {shp.mean():.5f}"
          f" (相关 {np.corrcoef(amp, shp)[0,1]:+.3f})")

    root = Path(__file__).resolve().parents[2]
    b0 = json.loads((root / "results/real/b0_persample.json")
                    .read_text(encoding="utf-8"))
    v3 = json.loads((root / "results/real/train_real_report.json")
                    .read_text(encoding="utf-8"))
    b0_cd = v3["summary"]["_per_sample_CD"]["B0_mean"]
    from scipy.stats import wilcoxon

    def holm(pvals: dict) -> dict:
        items = sorted(pvals.items(), key=lambda kv: kv[1])
        adj, run = {}, 0.0
        for i, (k, p) in enumerate(items):
            run = max(run, min(1.0, (len(items) - i) * p))
            adj[k] = run
        return adj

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
        adj = holm({"ry": row["ry"], "rz": row["rz"], "CD": row["CD"]})
        row["holm_ry"] = round(adj["ry"], 5)
        row["holm_rz"] = round(adj["rz"], 5)
        row["holm_CD"] = round(adj["CD"], 5)
        tests[m] = row
    summary["_b0_tests"] = tests

    out = Path(args.out) if args.out else root / "results" / "real_v10"
    out.mkdir(parents=True, exist_ok=True)
    report = {"config": {**CONFIG, "v9": V9}, "n_samples": len(samples),
              "summary": summary}
    (out / "train_real_v10_report.json").write_text(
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
    print("\nsaved ->", (out / "train_real_v10_report.json"))


if __name__ == "__main__":
    main()
