# -*- coding: utf-8 -*-
"""论文《基于明暗分布先验的鱼类单图像三维形状重建》图形生成脚本。

8 张图全部由真实数据生成：
  fig1  数据集与展开包络表示（照片/掩膜/对齐点云/包络曲线）
  fig2  方法总体流程（训练/推理两栏框图）
  fig3  形状空间 PCA 能量谱与 PC1-PC2 平面
  fig4  信号诊断（轮廓幅度失效 / 三带亮度有效 / 轴向畸变分布 / 明暗剖面）
  fig5  截面椭圆律 β(s) 及留一补全精度
  fig6  主结果（逐样本散点 + 方法箱线图）
  fig7  定性重建对比（3 标本 ry/rz 曲线）
  fig8  合成数据增强三轮迭代（负结果）

数据来源：
  fishsmal/cache/paper_samples.npz（scripts/paper_probe.py 生成）
  results/real_v4/final_stats.json（问题样本清单与显著性）
  results/real_v4/train_real_v4_report.json（本文方法及消融逐样本 CD）
  results/real/b0_persample.json、results/real/train_real_report.json、
  results/real_v83/train_real_v83_report.json（基线族逐样本 CD）

输出：docs/paper_figs/fig{1..8}_*.png（300 dpi，宽 160 mm 适配 Word 版心）
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIGD = ROOT / "docs" / "paper_figs"
FIGD.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "fishsmal" / "systems"))

# ---- 视觉规范（dataviz 校验通过的三色系 + 中性墨色） --------------------
C_MAIN = "#2a78d6"   # 蓝：本文方法 / 有效信号
C_REF = "#eb6834"    # 橙：基线 / 对照
C_GT = "#1baf7a"     # 青：真值（直接标注配合，补偿对比度 WARN）
C_MUT = "#898781"    # 灰：参考线 / 轴
INK, INK2 = "#0b0b0b", "#52514e"
GRID = "#e1e0d9"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "SimSun"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK,
    "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.labelsize": 9,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.facecolor": "white", "figure.facecolor": "white",
})

W = 160 / 25.4          # 160 mm 版心宽


def axclean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=2.5, color="#c3c2b7")


def panel(ax, letter):
    ax.text(-0.14, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=10, fontweight="bold", color=INK)


# ---- 数据载入 -----------------------------------------------------------
def load_all():
    z = np.load(ROOT / "fishsmal/cache/paper_samples.npz", allow_pickle=True)
    n = int(z["n"])
    S = {k: np.stack([z[f"s{i}_{k}"] for i in range(n)])
         for k in ("env", "curves", "fs1", "fs2", "fs3", "shade")}
    manifest = json.loads((ROOT / "dataset/manifest.json").read_text(encoding="utf-8"))
    S["sid"] = [r["sample_id"] for r in manifest["samples"]]
    fs = json.loads((ROOT / "results/real_v4/final_stats.json").read_text(encoding="utf-8"))
    v4 = json.loads((ROOT / "results/real_v4/train_real_v4_report.json").read_text(encoding="utf-8"))
    v3 = json.loads((ROOT / "results/real/train_real_report.json").read_text(encoding="utf-8"))
    b0 = json.loads((ROOT / "results/real/b0_persample.json").read_text(encoding="utf-8"))
    v83 = json.loads((ROOT / "results/real_v83/train_real_v83_report.json").read_text(encoding="utf-8"))
    v10 = json.loads((ROOT / "results/real_v10/train_real_v10_report.json").read_text(encoding="utf-8"))
    return S, fs, v4, v3, b0, v83, v10


# =======================================================================
# 图 1：数据集与展开包络表示
# =======================================================================
def fig1(S):
    import cv2
    sid = "FISH6"
    img = cv2.imdecode(np.fromfile(ROOT / f"dataset/images/{sid}.jpg", dtype=np.uint8),
                       cv2.IMREAD_COLOR)[:, :, ::-1]
    mask = cv2.imdecode(np.fromfile(ROOT / f"dataset/masks/{sid}.png", dtype=np.uint8),
                        cv2.IMREAD_GRAYSCALE)
    i = S["sid"].index(sid)
    verts = aligned_verts(S, i)

    fig, axs = plt.subplots(1, 4, figsize=(W, W * 0.22), constrained_layout=True)
    a = axs[0]
    a.imshow(img); a.set_title("侧视照片", fontsize=9, color=INK)
    a = axs[1]
    a.imshow(img)
    m3 = np.zeros((*mask.shape, 4))
    m3[mask > 0] = (C_MAIN, 0.0) if False else (0, 0, 0, 0)
    ov = np.zeros((*mask.shape, 4)); ov[mask > 0, 2] = 0.85; ov[mask > 0, 3] = 0.35
    a.imshow(ov)
    ys, xs = np.nonzero(mask)
    a.plot(xs, ys, ",", color=C_MAIN, markersize=0.05, alpha=0.5)
    a.set_title("检测分割掩膜（v1.1）", fontsize=9, color=INK)
    env = S["env"][i]
    x = np.linspace(0, 1, env.shape[1])
    a = axs[2]
    a.scatter(verts[:, 0], verts[:, 1], s=0.05, color=C_MUT, rasterized=True)
    a.plot(x, env[2] + env[0], color=C_MAIN, lw=1.4, label="ry 包络")
    a.plot(x, env[2] - env[0], color=C_MAIN, lw=1.4)
    a.set_title("对齐点云·侧视 (x–y)", fontsize=9, color=INK)
    a.set_xlabel("体轴 s", fontsize=8); a.set_ylabel("背腹 y", fontsize=8)
    a = axs[3]
    a.scatter(verts[:, 0], verts[:, 2], s=0.05, color=C_MUT, rasterized=True)
    a.plot(x, env[3] + env[1], color=C_MAIN, lw=1.4, label="rz 包络")
    a.plot(x, env[3] - env[1], color=C_MAIN, lw=1.4)
    a.set_title("对齐点云·俯视 (x–z)", fontsize=9, color=INK)
    a.set_xlabel("体轴 s", fontsize=8); a.set_ylabel("左右 z", fontsize=8)
    for a in axs:
        a.grid(False); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color("#c3c2b7")
    axs[2].set_xticks([0, 1]); axs[2].set_yticks([])
    axs[3].set_xticks([0, 1]); axs[3].set_yticks([])
    fig.savefig(FIGD / "fig1_dataset.png")
    plt.close(fig)


def aligned_verts(S, i):
    """该样本对齐网格顶点（与训练管线同口径，含 v1.1.1 定向修复）。

    修复规则与 load_dataset 一致：包络 ry 曲线与留一种群均值反转相关
    更高 → flip_aligned 翻转。为避免整库重载，此处按同规则单库重算。"""
    from train_real import (align_fish, load_obj_verts, envelope,
                            orient_flip_flags, flip_aligned, CONFIG)
    man = json.loads((ROOT / "dataset/manifest.json").read_text(encoding="utf-8"))
    verts_all, envs_all = [], []
    for rec in man["samples"]:
        v = align_fish(load_obj_verts(ROOT / "dataset" / rec["mesh"]["obj"]))
        verts_all.append(v)
        envs_all.append(envelope(v, CONFIG["n_bins"]))
    flags = orient_flip_flags(envs_all)
    sid = S["sid"][i]
    j = next(k for k, rec in enumerate(man["samples"])
             if rec["sample_id"] == sid)
    return flip_aligned(verts_all[j]) if flags[j] else verts_all[j]


# =======================================================================
# 图 2：方法总体流程
# =======================================================================
def fig2(S):
    """三泳道流程图：A 离线形状空间 / B 在线特征提取 / C 推理。

    坐标单位：x 0-100、y 0-46；1 x 单位 ≈ 4.5 pt，8 pt 中文字符 ≈ 1.8 单位宽。
    跨泳道走线统一走 y=21 / y=17.5 / y=14 三条水平走廊，避免穿框。
    """
    E = S["env"].reshape(len(S["env"]), -1)
    Sv = np.linalg.svd(E - E.mean(0), compute_uv=False)
    cum10 = float((Sv[:10] ** 2).sum() / (Sv ** 2).sum())
    fig, ax = plt.subplots(figsize=(W, W * 0.42))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, text, fc="white", ec="#c3c2b7", fs=8, tc=INK, lw=0.9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                                    fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, linespacing=1.45)

    def arrow(x1, y1, x2, y2, style="-|>", c=INK2, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=9, color=c, lw=0.9, ls=ls,
                                     shrinkA=1, shrinkB=1))

    def elbow(pts, c=INK2, ls="-"):
        """折线连接（跨泳道路由），仅末段带箭头。"""
        for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
            ax.plot([x1, x2], [y1, y2], color=c, lw=0.9, ls=ls,
                    solid_capstyle="butt", zorder=1)
        arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], c=c, ls=ls)

    # ---- 泳道 A：离线形状空间构建 --------------------------------------
    ax.text(2, 42.8, "离线：形状空间构建（仅用 53 个扫描网格）", fontsize=9,
            color=INK2, ha="left")
    box(2, 34, 13, 6, "扫描网格\n（44k 顶点）")
    box(17, 34, 14, 6, "主轴对齐\n+ 体长归一")
    box(33, 34, 16, 6, "展开包络表示\n4×64 站位采样")
    box(51, 34, 16, 6, f"PCA 形状空间\nk=10（能量 {cum10*100:.1f}%）", ec=C_MAIN, lw=1.2)
    box(73, 36.5, 13, 5, "均值形状 μ\n（回归基座）", ec=C_MAIN, lw=1.2, fs=7.5)
    box(73, 27.5, 14, 5, "椭圆律曲线 β(s)\n（类群先验）", ec=C_MAIN, lw=1.2, fs=7.5)
    arrow(15, 37, 16.8, 37); arrow(31, 37, 32.8, 37); arrow(49, 37, 50.8, 37)
    elbow([(41, 40), (41, 42.7), (79.5, 42.7), (79.5, 41.8)])       # 包络 -> μ
    elbow([(41.5, 34), (41.5, 31.7), (69, 31.7), (69, 30),
           (72.7, 30)])                                             # 包络 -> β

    # ---- 泳道 B：在线特征提取 ------------------------------------------
    ax.text(2, 31.6, "在线：单张照片 → 明暗分布特征", fontsize=9,
            color=INK2, ha="left")
    box(2, 24, 11, 6, "输入照片\n（手持侧视）", fs=7.5)
    box(15, 24, 13, 6, "两级分割\n+ 阴影修复", fs=7.5)
    box(29, 24, 13, 6, "主轴对齐\n（体轴/背腹）", fs=7.5)
    box(44, 23.75, 22, 7, "明暗分布特征 80 维\n三带亮度 6·背腹对比 4\n几何标量 6·明暗剖面 64",
        fc="#f0f6fe", ec=C_MAIN, lw=1.0, fs=7)
    arrow(13, 27, 14.8, 27); arrow(28, 27, 28.8, 27); arrow(42, 27, 43.8, 27)

    # ---- 泳道 C：推理 --------------------------------------------------
    ax.text(2, 15.2, "推理：均值基座 μ + 特征校正", fontsize=9,
            color=INK2, ha="left")
    box(2, 6, 15, 6, "PLS 回归\n（折内 5 折 CV）", ec=C_MAIN, lw=1.2)
    box(19.5, 6, 17, 6, "形状系数\n$\\hat{\\alpha}=\\Delta\\alpha(\\mathbf{f})$",
        ec=C_MAIN, lw=1.2)
    box(39, 6, 20, 6, "包络解码 + 椭圆律\nrz(s) = β(s)·ry(s)", ec=C_MAIN, lw=1.2)
    box(62, 6, 23, 6, "椭圆截面放样\n→ 三维点云 / 形态测量", ec=C_MAIN, lw=1.2)
    arrow(17, 9, 19.3, 9); arrow(36.5, 9, 38.8, 9); arrow(59, 9, 61.8, 9)

    # ---- 跨泳道路由 ----------------------------------------------------
    elbow([(55, 23.75), (55, 21), (9.5, 21), (9.5, 12.4)])           # 特征 -> PLS
    elbow([(67, 36), (68.7, 36), (68.7, 17.5), (13.5, 17.5), (13.5, 12.4)],
          c=C_MUT, ls=(0, (4, 2)))                                   # 回归目标 -> PLS
    elbow([(80, 27.5), (80, 14), (49, 14), (49, 12.4)],
          c=C_MUT, ls=(0, (4, 2)))                                   # β -> 解码
    elbow([(86, 39), (91.5, 39), (91.5, 9), (85.8, 9)],
          c=C_MUT, ls=(0, (4, 2)))                                   # μ -> 放样
    ax.text(93.8, 24, "训练折供给", fontsize=7.5, color=C_MUT,
            ha="center", va="center", rotation=90)
    ax.text(33, 18.4, "回归目标：PCA 系数", fontsize=7.5, color=C_MUT, ha="center")
    ax.text(62, 14.9, "椭圆律先验", fontsize=7.5, color=C_MUT, ha="center")
    fig.savefig(FIGD / "fig2_pipeline.png")
    plt.close(fig)


# =======================================================================
# 图 3：形状空间（PCA 谱 + PC1-PC2 平面）
# =======================================================================
def fig3(S):
    E = S["env"].reshape(len(S["env"]), -1)
    mu = E.mean(0)
    U, Sv, Vt = np.linalg.svd(E - mu, full_matrices=False)
    eig = (Sv ** 2) / (Sv ** 2).sum()
    A = (E - mu) @ Vt.T
    amp = S["env"][:, 0, :].max(axis=1)

    fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.36), constrained_layout=True)
    a = axs[0]
    k = np.arange(1, 13)
    a.bar(k, eig[:12], width=0.62, color=C_MAIN, edgecolor="white", linewidth=0.5)
    a2 = a  # 共轴：累计能量（同量纲 0-1）
    a2.plot(k, np.cumsum(eig[:12]), color=C_REF, lw=1.6, marker="o",
            markersize=3.2, label="累计能量")
    a.axvline(10.5, color=C_MUT, lw=0.8, ls=(0, (3, 2)))
    a.annotate(f"k=10\n累计 {np.cumsum(eig[:12])[9]*100:.1f}%", xy=(10, eig[9]),
               xytext=(10.8, 0.30),
               fontsize=8, color=INK2,
               arrowprops=dict(arrowstyle="-", color=C_MUT, lw=0.7))
    a.set_xlabel("主成分序号"); a.set_ylabel("能量占比")
    a.set_xticks(k)
    a.set_ylim(0, 1.02)
    a.legend(frameon=False, fontsize=8, loc="center right")
    panel(a, "a"); axclean(a)

    b = axs[1]
    sc = b.scatter(A[:, 0], A[:, 1], c=amp, cmap=LinearSegmentedColormap.from_list("bl", BLUES),
                   s=16, edgecolors="white", linewidths=0.4, zorder=3)
    cb = fig.colorbar(sc, ax=b, pad=0.02)
    cb.set_label("体高半包络幅度（体长归一）", fontsize=8)
    cb.outline.set_visible(False)
    b.set_xlabel(f"PC1（能量 {eig[0]*100:.1f}%）")
    b.set_ylabel(f"PC2（{eig[1]*100:.1f}%）")
    panel(b, "b"); axclean(b)
    fig.savefig(FIGD / "fig3_shapespace.png")
    plt.close(fig)


# =======================================================================
# 图 4：信号诊断
# =======================================================================
def fig4(S, fs):
    E = S["env"].reshape(len(S["env"]), -1)
    mu = E.mean(0)
    U, Sv, Vt = np.linalg.svd(E - mu, full_matrices=False)
    pc1 = (E - mu) @ Vt.T[:, 0]
    n, M = S["env"].shape[0], S["env"].shape[2]
    amp_ph = S["fs1"][:, -6]
    amp_gt = S["env"][:, 0, :].max(axis=1)
    color16 = S["fs3"][:, S["fs2"].shape[1]:]
    tri = color16[:, [0, 4, 8]]

    fig, axs = plt.subplots(2, 2, figsize=(W, W * 0.74), constrained_layout=True)
    a = axs[0, 0]
    a.scatter(amp_gt, amp_ph, s=14, color=C_REF, edgecolors="white",
              linewidths=0.3, zorder=3)
    k, b0 = np.polyfit(amp_gt, amp_ph, 1)
    xs = np.linspace(amp_gt.min(), amp_gt.max(), 50)
    a.plot(xs, k * xs + b0, color=INK2, lw=1.0, ls=(0, (4, 2)), zorder=2)
    r = np.corrcoef(amp_gt, amp_ph)[0, 1]
    ylo, yhi = a.get_ylim(); p = (yhi - ylo) * 0.10
    a.set_ylim(ylo - p * 0.4, yhi + p)
    a.text(0.5, 0.97, f"r = {r:.3f}", transform=a.transAxes, fontsize=9,
           color=INK, ha="center", va="top")
    a.set_xlabel("真值体高半包络幅度")
    a.set_ylabel("照片轮廓观测幅度")
    a.set_title("轮廓幅度：可用但受透视限制", fontsize=9, color=INK)
    panel(a, "a"); axclean(a)

    b = axs[0, 1]
    b.scatter(pc1, tri[:, 1], s=14, color=C_MAIN, edgecolors="white",
              linewidths=0.3, zorder=3)
    k2, b1 = np.polyfit(pc1, tri[:, 1], 1)
    xs = np.linspace(pc1.min(), pc1.max(), 50)
    b.plot(xs, k2 * xs + b1, color=INK2, lw=1.0, ls=(0, (4, 2)), zorder=2)
    rb = np.corrcoef(pc1, tri[:, 1])[0, 1]
    ylo, yhi = b.get_ylim(); p = (yhi - ylo) * 0.10
    b.set_ylim(ylo - p * 0.4, yhi + p)
    b.text(0.5, 0.97, f"r = {rb:.3f}", transform=b.transAxes, fontsize=9,
           color=INK, ha="center", va="top")
    b.set_xlabel("形状第一主成分 PC1")
    b.set_ylabel("中部条带亮度 L")
    b.set_title("三带亮度：更稳定的形状信号", fontsize=9, color=INK)
    panel(b, "b"); axclean(b)

    c = axs[1, 0]
    ratio = S["curves"][:, 0, :] / np.maximum(S["env"][:, 0, :], 1e-9)
    x = np.arange(M) / (M - 1)
    med = np.median(ratio, axis=0)
    q25, q75 = np.percentile(ratio, 25, axis=0), np.percentile(ratio, 75, axis=0)
    c.plot(x, med, color=C_MAIN, lw=1.6, zorder=3)
    c.fill_between(x, q25, q75, color=C_MAIN, alpha=0.15, lw=0, zorder=2)
    c.axhline(1.0, color=C_MUT, lw=0.8, ls=(0, (3, 2)))
    head = np.median(ratio[:, : M // 8]); tail = np.median(ratio[:, -M // 8:])
    c.text(0.05, 0.93, f"头段中位比 {head:.2f}", transform=c.transAxes,
           fontsize=8, color=INK, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5))
    c.text(0.58, 0.06, f"尾段中位比 {tail:.2f}", transform=c.transAxes,
           fontsize=8, color=INK, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5))
    c.set_xlabel("体轴 s"); c.set_ylabel("照片 / 真值 幅度比")
    c.set_title("透视畸变沿体轴不均匀", fontsize=9, color=INK)
    panel(c, "c"); axclean(c)

    d = axs[1, 1]
    prof = S["shade"].reshape(n, 4, 16).mean(axis=0)   # 行=背腹, 列=体轴
    cmap = LinearSegmentedColormap.from_list("seq_b", BLUES[::-1])  # 深=暗
    im = d.imshow(prof, aspect="auto", cmap=cmap, interpolation="nearest")
    cb = fig.colorbar(im, ax=d, pad=0.02)
    cb.set_label("L 通道亮度（归一）", fontsize=8)
    cb.outline.set_visible(False)
    d.set_xticks([0, 8, 15]); d.set_xticklabels(["头", "中", "尾"])
    d.set_yticks([0, 3]); d.set_yticklabels(["背", "腹"])
    d.set_title("类群平均明暗剖面（近似顶光：上亮下暗）", fontsize=9, color=INK)
    d.grid(False)
    panel(d, "d")
    fig.savefig(FIGD / "fig4_diagnosis.png")
    plt.close(fig)
    return {"r_amp": float(r), "r_mid_pc1": float(rb),
            "head_ratio": float(head), "tail_ratio": float(tail)}


# =======================================================================
# 图 5：截面椭圆律
# =======================================================================
def fig5(S):
    E = S["env"]
    beta = E[:, 1, :] / np.maximum(E[:, 0, :], 1e-9)
    M = E.shape[2]
    x = np.arange(M) / (M - 1)
    fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.36), constrained_layout=True)
    a = axs[0]
    for i in range(len(E)):
        a.plot(x, beta[i], color=C_MUT, lw=0.35, alpha=0.28)
    a.plot([], [], color=C_MUT, lw=0.9, label=f"个体样本 (n={len(E)})")
    a.plot(x, beta.mean(0), color=C_MAIN, lw=1.8, zorder=5, label="类群均值")
    a.fill_between(x, beta.mean(0) - beta.std(0), beta.mean(0) + beta.std(0),
                   color=C_MAIN, alpha=0.14, lw=0, zorder=4)
    a.set_xlabel("体轴 s"); a.set_ylabel("椭圆率 β(s) = rz(s)/ry(s)")
    a.set_ylim(0, beta.max() * 1.08)
    a.legend(frameon=False, fontsize=8, loc="upper right")
    panel(a, "a"); axclean(a)

    errs = []
    for i in range(len(E)):
        b_tr = np.delete(beta, i, axis=0).mean(axis=0)
        errs.append(np.sqrt(((b_tr * E[i, 0] - E[i, 1]) ** 2).mean()))
    b = axs[1]
    b.hist(errs, bins=14, color=C_MAIN, edgecolor="white", linewidth=0.6)
    m_err = float(np.mean(errs))
    b.axvline(m_err, color=INK2, lw=1.0, ls=(0, (4, 2)))
    b.annotate(f"均值 {m_err:.4f}", xy=(m_err, b.get_ylim()[1] * 0.84),
               xytext=(5, 0), textcoords="offset points",
               fontsize=9, color=INK, va="center")
    b.set_xlabel("留一法补全 rz 的均方根误差")
    b.set_ylabel("标本数")
    panel(b, "b"); axclean(b)
    fig.savefig(FIGD / "fig5_beta.png")
    plt.close(fig)
    return {"beta_loo_mean": float(np.mean(errs))}


# =======================================================================
# 图 6：主结果（逐样本散点 + 方法箱线）
# =======================================================================
def fig6(S, fs, v4, v3, b0, v83, v10):
    """主结果：a) 主指标 ry 逐样本散点（V10 vs B0）；b) 各方法逐样本 CD 箱线。"""
    from scipy.stats import wilcoxon
    ours_ry = np.array(v10["summary"]["_per_sample_metrics"]["V10a_shrink"]["ry"])
    b0ry = np.array(b0["ry"])
    p_ry = float(wilcoxon(ours_ry, b0ry).pvalue)
    fixed = set(fs.get("orient_fixed", []))
    cats = np.array(["fixed" if sid in fixed else "clean" for sid in S["sid"]])

    fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.40), constrained_layout=True)
    a = axs[0]
    lo = min(b0ry.min(), ours_ry.min()) * 0.9
    hi = max(b0ry.max(), ours_ry.max()) * 1.05
    lim = [lo, hi]
    a.plot(lim, lim, color=C_MUT, lw=0.9, ls=(0, (3, 2)), zorder=1)
    for cat, col, lab in [("clean", C_MAIN, "样本"),
                          ("fixed", C_GT, "网格定向修复样本")]:
        m = cats == cat
        a.scatter(b0ry[m], ours_ry[m], s=17, color=col,
                  edgecolors="white", linewidths=0.35, zorder=3,
                  label=f"{lab} ({m.sum()})")
    a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("均值形状基线 ry RMSE")
    a.set_ylabel("本文方法 ry RMSE")
    wins = int((ours_ry < b0ry).sum())
    a.text(0.05, 0.92, f"对角线以下 = 改进（{wins}/53）\n"
           f"Wilcoxon p = {p_ry:.4f}（Holm 校正后显著）",
           transform=a.transAxes, fontsize=8, color=INK2, va="top")
    h_, l_ = a.get_legend_handles_labels()
    fig.legend(h_, l_, loc="outside upper center", ncol=2, fontsize=7.5,
               frameon=False)
    panel(a, "a"); axclean(a)

    # 箱线图：各方法 53 折逐样本 CD
    pcs = v4["summary"]["_per_sample_CD"]
    v3p = v3["summary"]["_per_sample_CD"]
    data = [v3p["B0_mean"], v3p["B1_knn@fs1_contour"],
            v3p["B2_ridge@fs1_contour"], v3p["B3_mlp@fs1_contour"],
            pcs["V4_geom+ridge"], pcs["V5_color_scal+ridge"],
            v10["summary"]["_per_sample_CD"]["V10a_shrink"],
            pcs["V5_color_scal_shade+pls"],
            v83["summary"]["_per_sample_CD"]["V83_mix_ridge"]]
    names = ["均值形状", "k 近邻", "岭回归", "MLP",
             "解析+残差", "均值+颜色", "本文方法", "V7 无收缩", "合成增强"]
    cols = [C_MUT, "#d99b7c", C_REF, "#b04a1e", "#9ec5f4", "#5598e7",
            C_MAIN, "#9db8d9", C_GT]
    b = axs[1]
    bp = b.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                   medianprops=dict(color=INK, lw=1.2),
                   whiskerprops=dict(color=INK2, lw=0.8),
                   capprops=dict(color=INK2, lw=0.8),
                   boxprops=dict(lw=0.8))
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col); patch.set_alpha(0.8)
        patch.set_edgecolor(INK2)
    b.scatter(np.arange(1, len(data) + 1), [np.mean(d) for d in data], marker="D",
              s=12, color="white", edgecolors=INK, linewidths=0.7, zorder=5)
    b.set_xticks(range(1, len(data) + 1))
    b.set_xticklabels(names, rotation=20, ha="right", fontsize=7.5)
    b.set_ylabel("逐样本倒角距离 CD")
    b.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    b.text(0.02, 0.97, "每方法 n = 53（LOPO），◇ = 均值", transform=b.transAxes,
           fontsize=7.5, color=INK2, va="top")
    panel(b, "b"); axclean(b)
    fig.savefig(FIGD / "fig6_results.png")
    plt.close(fig)


# =======================================================================
# 图 7：定性重建对比（重跑最终方法 LOPO，保存预测包络）
# =======================================================================
def rerun_final(S):
    """V10 主方法（V7 PLS + kNN 置信收缩）全 53 折重跑，返回预测/基线包络。"""
    from train_real import pca_fit, pca_encode, pca_decode
    from train_real_v4 import v5_feats, _pls_cv
    from train_real_v10 import choose_tau, knn_dist
    samples = [{"fs1": s[0], "fs2": s[1], "fs3": s[2], "_shade": s[3]}
               for s in zip(S["fs1"], S["fs2"], S["fs3"], S["shade"])]
    envs = S["env"]
    n = len(samples)
    preds, b0s = [], []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        flat = envs.reshape(n, -1)
        pca = pca_fit(flat[tr], 10)
        A_tr = np.stack([pca_encode(pca, flat[j]) for j in tr])
        X = np.stack([v5_feats(s, "color_scal_shade") for s in samples])
        a_v7 = _pls_cv(X[tr], A_tr, X[i])
        tau, mu, sd = choose_tau(X[tr], A_tr)
        Xin = (X - mu) / sd
        w = np.exp(-knn_dist(Xin[tr], Xin[i]) / tau) if np.isfinite(tau) else 1.0
        preds.append(pca_decode(pca, w * a_v7).reshape(4, envs.shape[2]))
        b0s.append(pca_decode(pca, np.zeros(10)).reshape(4, envs.shape[2]))
    return np.stack(preds), np.stack(b0s)


def fig7(S, fs, v10):
    cache = FIGD / "final_preds.npz"
    if cache.exists():
        z = np.load(cache)
        preds, b0s = z["preds"], z["b0"]
    else:
        preds, b0s = rerun_final(S)
        np.savez_compressed(cache, preds=preds, b0=b0s)
    ours = np.array(v10["summary"]["_per_sample_metrics"]["V10a_shrink"]["ry"])
    b0ry = np.array(json.loads((ROOT / "results/real/b0_persample.json")
                               .read_text(encoding="utf-8"))["ry"])
    gain = b0ry - ours
    order = sorted(range(len(ours)), key=lambda i: gain[i], reverse=True)
    picks = [order[0], order[len(order) // 2], order[-1]]
    x = np.linspace(0, 1, S["env"].shape[2])
    fig, axs = plt.subplots(2, 3, figsize=(W, W * 0.50), constrained_layout=True,
                            sharex=True)
    for c, i in enumerate(picks):
        for r, (comp, name) in enumerate([(0, "体高半包络 ry"), (1, "体宽半包络 rz")]):
            a = axs[r, c]
            a.plot(x, S["env"][i, comp], color=C_GT, lw=1.3, label="真值", zorder=5)
            a.plot(x, b0s[i, comp], color=C_REF, lw=1.1, ls=(0, (4, 2)),
                   label="均值基线", zorder=3)
            a.plot(x, preds[i, comp], color=C_MAIN, lw=1.6, label="本文方法", zorder=4)
            e_o = float(np.sqrt(((preds[i, comp] - S["env"][i, comp]) ** 2).mean()))
            e_b = float(np.sqrt(((b0s[i, comp] - S["env"][i, comp]) ** 2).mean()))
            a.text(0.03, 0.95, f"本文 RMSE {e_o:.4f}\n基线 RMSE {e_b:.4f}",
                   transform=a.transAxes, fontsize=7, color=INK2,
                   va="top", ha="left", linespacing=1.5,
                   bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
            a.set_title(f"{S['sid'][i]}（ry RMSE {ours[i]:.4f}）" if r == 0 else "",
                        fontsize=8.5, color=INK)
            if r == 1:
                a.set_xlabel("体轴 s")
            if c == 0:
                a.set_ylabel(name)
            panel(a, chr(ord("a") + r * 3 + c)); axclean(a)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="outside upper center", ncol=3, frameon=False,
               fontsize=8)
    axs[0, 0].set_xlim(0, 1)
    # 同行三格统一 y 轴范围（留 14% 边距，防止曲线裁顶/贴底）
    for r in range(2):
        lo = min(min(S["env"][i, r].min(), preds[i, r].min(), b0s[i, r].min())
                 for i in picks)
        hi = max(max(S["env"][i, r].max(), preds[i, r].max(), b0s[i, r].max())
                 for i in picks)
        pad = (hi - lo) * 0.14
        for c in range(3):
            axs[r, c].set_ylim(lo - pad * 0.6, hi + pad)
    fig.savefig(FIGD / "fig7_qualitative.png")
    plt.close(fig)
    return {"picks": [S["sid"][i] for i in picks],
            "picks_ry": [float(ours[i]) for i in picks]}


# =======================================================================
# 图 8：合成数据增强迭代（负结果）
# =======================================================================
def fig8(v3, v10, v8, v83):
    v8cd = v8["summary"]["_per_sample_CD"]
    v83cd = v83["summary"]["_per_sample_CD"]
    base = float(np.mean(v10["summary"]["_per_sample_CD"]["V10a_shrink"]))
    rows = [("均值基线\nB0", float(np.mean(
                v3["summary"]["_per_sample_CD"]["B0_mean"])), C_MUT, False),
            ("本文方法", base, C_MAIN, False),
            ("两段式\nv8.0", float(np.mean(v8cd["V8_two_stage"])), C_REF, True),
            ("混合-PLS\nv8.3", float(np.mean(v83cd["V83_mix_pls"])), "#e07a50", True),
            ("混合-ridge\nv8.3", float(np.mean(v83cd["V83_mix_ridge"])), "#f0ae8e", True)]
    fig, a = plt.subplots(figsize=(W * 0.66, W * 0.38), constrained_layout=True)
    xs = np.arange(len(rows))
    bars = a.bar(xs, [r[1] for r in rows], width=0.58,
                 color=[r[2] for r in rows], edgecolor="white", linewidth=0.6)
    for j, (_, v, _, is_syn) in enumerate(rows):
        if is_syn:
            bars[j].set_hatch("///")
            bars[j].set_edgecolor("white")
        lab = f"{v:.4f}\n(+{(v / base - 1) * 100:.0f}%)" if is_syn else f"{v:.4f}"
        a.text(j, v + 0.0004, lab, ha="center", va="bottom",
               fontsize=8, color=INK, linespacing=1.4)
    a.set_xticks(xs)
    a.set_xticklabels([r[0] for r in rows], fontsize=7.5)
    a.set_ylabel("倒角距离 CD（53 折留一法）")
    a.set_ylim(0.018, 0.0305)
    axclean(a)
    fig.savefig(FIGD / "fig8_synthetic.png")
    plt.close(fig)


def main():
    S, fs, v4, v3, b0, v83, v10 = load_all()
    v8 = json.loads((ROOT / "results/real_v8/train_real_v8_report.json")
                    .read_text(encoding="utf-8"))
    cache = FIGD / "final_preds.npz"
    if cache.exists():          # 主方法已换 V10，旧缓存失效
        cache.unlink()
    fig1(S); print("fig1 done")
    fig2(S); print("fig2 done")
    fig3(S); print("fig3 done")
    d4 = fig4(S, fs); print("fig4 done", d4)
    d5 = fig5(S); print("fig5 done", d5)
    fig6(S, fs, v4, v3, b0, v83, v10); print("fig6 done")
    d7 = fig7(S, fs, v10); print("fig7 done", d7)
    fig8(v3, v10, v8, v83); print("fig8 done")
    (FIGD / "fig_data.json").write_text(
        json.dumps({"fig4": d4, "fig5": d5, "fig7": d7}, ensure_ascii=False, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    main()
