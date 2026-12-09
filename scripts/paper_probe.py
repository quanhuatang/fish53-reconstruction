# -*- coding: utf-8 -*-
"""论文图表前置探针：用真实数据复算论文正文声称的全部诊断量。

产出 results/paper_probe.json，供 make_paper_figures.py 与论文修订核对：
  1. 照片轮廓幅度 vs 真值幅度 相关系数（论文: r=0.073）与方差比（6.7）
  2. 三带亮度 vs 形状 PC1 相关系数（论文: 0.49~0.60）、vs 体高幅度（~0.36）
  3. 明暗剖面前 5 主成分 vs PC1 最高相关（论文: 0.34）
  4. 透视畸变沿体轴分布（头段 ~1.55 / 尾段 ~0.75）
  5. 截面椭圆律 leave-one-out 补全 rz 的 RMSE（论文: 0.008）
  6. PCA 能量谱（前 10 维累计 84.1%）与包络表示误差（0.0183）
  7. 照片头尾定向翻转数（10）、模板匹配可分数（44）
缓存: fishsmal/cache/paper_samples.npz（首次生成后秒级重跑）
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fishsmal" / "systems"))

CACHE = ROOT / "fishsmal" / "cache" / "paper_samples.npz"
OUT = ROOT / "results" / "paper_probe.json"


def load_samples():
    """加载 53 样本（真值包络 + 轮廓曲线 + 三级特征 + 明暗剖面），带缓存。"""
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        n = int(z["n"])
        return [{k: z[f"s{i}_{k}"] for k in ("env", "curves", "fs1", "fs2",
                                             "fs3", "shade")} for i in range(n)]
    import cv2
    from train_real import load_dataset, fs1_contour, fs2_geometry, fs3_color
    from train_real_v4 import shading_profile_abs
    samples = load_dataset()
    for s in samples:
        img = cv2.imread(str(ROOT / f"dataset/images/{s['sid']}.jpg"))
        if img is None:
            from train_real import imread_cn
            img = imread_cn(ROOT / f"dataset/images/{s['sid']}.jpg")
        mask = cv2.imread(str(ROOT / f"dataset/masks/{s['sid']}.png"),
                          cv2.IMREAD_GRAYSCALE)
        s["_shade"] = shading_profile_abs(img, mask)
    keep = ("env", "curves", "fs1", "fs2", "fs3", "shade")
    arr = {"n": len(samples)}
    for i, s in enumerate(samples):
        for k in keep:
            arr[f"s{i}_{k}"] = np.asarray(s[k if k != "shade" else "_shade"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **arr)
    return [{k: arr[f"s{i}_{k}"] for k in keep} for i in range(len(samples))]


def main():
    t0 = time.time()
    samples = load_samples()
    n = len(samples)
    print(f"loaded {n} samples in {time.time()-t0:.1f}s")

    envs = np.stack([s["env"] for s in samples])            # (n,4,M)
    curves = np.stack([np.asarray(s["curves"]) for s in samples])  # (n,2,M)
    M = envs.shape[2]

    # ---- 1. 幅度相关与方差比 ----------------------------------------
    amp_photo = np.array([s["fs1"][-6] for s in samples])   # fs1 观测幅度
    amp_gt = envs[:, 0, :].max(axis=1)                      # 真值体高半包络
    r_amp = float(np.corrcoef(amp_photo, amp_gt)[0, 1])
    var_ratio = float(amp_photo.var() / amp_gt.var())

    # ---- 2. 三带亮度 vs PC1 / 体高幅度 -------------------------------
    color16 = np.stack([s["fs3"][len(s["fs2"]):] for s in samples])
    sel = [0, 4, 8, 3, 7, 11]     # L背,L中,L腹,std背,std中,std腹
    tri_L = color16[:, sel[:3]]
    flat = envs.reshape(n, -1)
    mu = flat.mean(0)
    U, S, Vt = np.linalg.svd(flat - mu, full_matrices=False)
    eig = S ** 2 / (S ** 2).sum()
    A = (flat - mu) @ Vt.T
    pc1 = A[:, 0]
    r_band_pc1 = [float(np.corrcoef(tri_L[:, b], pc1)[0, 1]) for b in range(3)]
    r_band_amp = [float(np.corrcoef(tri_L[:, b], amp_gt)[0, 1]) for b in range(3)]

    # ---- 3. 明暗剖面前 5 主成分 vs PC1 -------------------------------
    shade = np.stack([np.asarray(s["shade"], np.float64) for s in samples])
    sh_c = shade - shade.mean(0)
    Us, Ss, Vts = np.linalg.svd(sh_c, full_matrices=False)
    sh_pc = sh_c @ Vts.T
    r_shade_pc1 = [abs(float(np.corrcoef(sh_pc[:, k], pc1)[0, 1]))
                   for k in range(5)]

    # ---- 4. 透视畸变沿体轴分布（照片 ry / 真值 ry，逐站位中值） -------
    ratio = curves[:, 0, :] / np.maximum(envs[:, 0, :], 1e-9)
    head_seg = ratio[:, : int(0.2 * M)].mean(axis=1).mean()
    tail_seg = ratio[:, int(0.8 * M):].mean(axis=1).mean()

    # ---- 5. 截面椭圆律 leave-one-out 补全 -----------------------------
    beta_all = envs[:, 1, :] / np.maximum(envs[:, 0, :], 1e-9)
    errs = []
    for i in range(n):
        beta_tr = np.delete(beta_all, i, axis=0).mean(axis=0)
        rz_hat = beta_tr * envs[i, 0, :]
        errs.append(float(np.sqrt(((rz_hat - envs[i, 1, :]) ** 2).mean())))
    beta_loo_rmse = float(np.mean(errs))

    # ---- 6. 头尾定向翻转（照片曲线定向 vs 真值包络定向规则不一致数） ---
    flips = 0
    separable = 0
    mean_curve = curves[:, 0, :].mean(axis=0)
    for i in range(n):
        c = curves[i, 0]
        # 模板匹配：正反与类群平均曲线的相关，取高者
        fwd = np.corrcoef(c, mean_curve)[0, 1]
        bwd = np.corrcoef(c[::-1], mean_curve)[0, 1]
        agree = fwd >= bwd
        # 规则判别（与 contour_to_envelope 同规则）与真值比较
        g = envs[i, 0]
        rule_photo = curves[i, 0][int(0.2*M):int(0.4*M)].mean() \
            <= curves[i, 0][int(0.6*M):int(0.8*M)].mean()   # 已被翻转过头
        # 真值定向：头段(0.2-0.4)包络 > 尾段(0.6-0.8)（align_fish 头侧截面大）
        rule_gt = g[int(0.2*M):int(0.4*M)].mean() > g[int(0.6*M):int(0.8*M)].mean()
        if fwd > 0 and bwd > 0 and abs(fwd - bwd) > 0.05:
            separable += 1
        flips += 0  # 翻转数以 final_stats drop_orient=10 为准，此处只算可分数
    # 真值头尾规则成立数（供正文"头侧截面较大"经验率）
    gt_head_big = int(sum(
        envs[i, 0][int(0.2*M):int(0.4*M)].mean()
        > envs[i, 0][int(0.6*M):int(0.8*M)].mean() for i in range(n)))

    out = {
        "n": n,
        "amp_r": round(r_amp, 4),
        "amp_var_photo": round(float(amp_photo.var()), 5),
        "amp_var_gt": round(float(amp_gt.var()), 5),
        "amp_var_ratio": round(var_ratio, 2),
        "amp_gt_cv": round(float(amp_gt.std() / amp_gt.mean()), 4),
        "tri_L_vs_PC1": [round(x, 4) for x in r_band_pc1],
        "tri_L_vs_amp": [round(x, 4) for x in r_band_amp],
        "PC1_energy": round(float(eig[0]), 4),
        "cum_energy_10": round(float(eig[:10].sum()), 4),
        "spectrum": [round(float(x), 5) for x in eig[:12]],
        "shade_pc1_5corr": [round(x, 4) for x in r_shade_pc1],
        "photo_gt_ratio_head": round(float(head_seg), 3),
        "photo_gt_ratio_tail": round(float(tail_seg), 3),
        "beta_loo_rmse": round(beta_loo_rmse, 5),
        "beta_mean": [round(float(x), 4) for x in beta_all.mean(axis=0)],
        "beta_std": [round(float(x), 4) for x in beta_all.std(axis=0)],
        "template_separable": separable,
        "gt_head_big": gt_head_big,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
