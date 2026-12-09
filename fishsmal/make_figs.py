# -*- coding: utf-8 -*-
"""FISH-SMAL 方案文档图形：4 张 PNG + 本文件为可调源。
fig7: FISH-SMAL 改进方案架构图（相对通用 SMAL 的五项鱼类特化）
fig8: 鱼体参数化形状空间（三种体型模板 + 形状模式变形）
fig9: 端到端单图重建结果（输入轮廓→重建网格叠加）
fig10: 游动序列（LBS 蒙皮下的行波，8 帧）
图号承接主报告 assets/fig1-fig6。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "systems"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import core
import train as T
import evaluate as E

OUT = os.path.join(os.path.dirname(__file__), "figs")
os.makedirs(OUT, exist_ok=True)

INK, INK2, MUT = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SURFACE = "#ffffff"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "savefig.edgecolor": "none",
})


# =====================================================================
# 图 7 改进方案架构
# =====================================================================
def fig7():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(11.6, 7.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7.6); ax.axis("off")

    def box(x, y, w, h, fc=SURFACE, ec=(0.04, 0.04, 0.04, 0.18), lw=1.0, r=0.12):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=fc, ec=ec, lw=lw))

    def bar(x, y, h, color, w=0.07):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=color, ec="none"))

    def arrow(x1, y1, x2, y2, color=MUT, lw=1.8):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=14, color=color, lw=lw,
                                     shrinkA=2, shrinkB=2))

    def txt(x, y, s, size=9, color=INK2, weight="normal", ha="left", va="center"):
        ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va)

    # 输入
    box(0.3, 3.3, 1.5, 1.0, fc="#f5f4f1", ec="none")
    txt(1.05, 4.06, "单张鱼体", size=10, color=INK, weight="bold", ha="center")
    txt(1.05, 3.62, "侧视照片", size=9, color=INK2, ha="center")
    arrow(1.9, 3.8, 2.5, 3.8)

    # M1 语义前端
    box(2.5, 1.15, 3.3, 5.3)
    bar(2.5, 1.15, 5.3, C4)
    txt(2.72, 6.06, "M1 鱼体语义前端（全冻结组装）", size=10.5, color=INK, weight="bold")
    items = [
        "SAM/PCS：鱼体整体 + 部件两级掩码",
        "2D amodal：补全被遮挡鳍/尾轮廓",
        "DINO 系特征：跨图像部件对应",
        "深度证据模型：D + 深度方差 σd",
        "侧视轮廓/中轴特征 → 形状特征",
        "鱼种先验库：体型谱 / 游动模式",
    ]
    for i, s in enumerate(items):
        txt(2.72, 5.55 - i * 0.62, "· " + s, size=8.8, color=INK2)

    # M3 不确定性桥
    box(6.3, 4.3, 2.6, 2.15)
    bar(6.3, 4.3, 2.15, C2)
    txt(6.52, 6.14, "M3 不确定性桥", size=10.5, color=INK, weight="bold")
    txt(6.52, 5.66, "语义置信 σs × 深度方差 σd", size=8.8, color=INK2)
    txt(6.52, 5.24, "协方差交叉融合 → 病态度 U", size=8.8, color=INK2)
    txt(6.52, 4.82, "U>τ：遮挡/薄鳍区多假设", size=8.8, color=INK2)
    txt(6.52, 4.44, "水下色偏修正加权", size=8.8, color=INK2)

    # M2 形状回归（鱼特化）
    box(6.3, 1.6, 2.6, 2.3)
    bar(6.3, 1.6, 2.3, C1)
    txt(6.52, 3.64, "M2 形状空间回归", size=10.5, color=INK, weight="bold")
    txt(6.52, 3.18, "FISH-SMAL 形状系数 α", size=8.8, color=INK2)
    txt(6.52, 2.76, "PCA 基：体型/头形/尾柄/鳍", size=8.8, color=INK2)
    txt(6.52, 2.34, "异方差方差头输出 σs", size=8.8, color=INK2)
    txt(6.52, 1.92, "前馈 <1s（无逐实例优化）", size=8.8, color=INK2)

    arrow(5.8, 4.9, 6.3, 5.3)
    arrow(5.8, 2.6, 6.3, 2.9)
    arrow(7.6, 4.3, 7.6, 3.9, color=C2)

    # M4 骨骼驱动
    box(9.4, 4.3, 2.3, 2.15)
    bar(9.4, 4.3, 2.15, C3)
    txt(9.62, 6.14, "M4 骨骼姿态驱动", size=10.5, color=INK, weight="bold")
    txt(9.62, 5.66, "脊柱钉扎：中线 y(x,t)", size=8.8, color=INK2)
    txt(9.62, 5.24, "LBS 蒙皮（水平生骨隔）", size=8.8, color=INK2)
    txt(9.62, 4.82, "Lighthill 行波姿态生成", size=8.8, color=INK2)
    txt(9.62, 4.44, "绑定即 4D 可动画", size=8.8, color=INK2)

    # M5 评估
    box(9.4, 1.6, 2.3, 2.3)
    bar(9.4, 1.6, 2.3, "#7a5af5")
    txt(9.62, 3.64, "M5 评估体系", size=10.5, color=INK, weight="bold")
    txt(9.62, 3.18, "L1 几何：CD/F/IoU", size=8.8, color=INK2)
    txt(9.62, 2.76, "L2 形态学：体尺口径", size=8.8, color=INK2)
    txt(9.62, 2.34, "L3 部件：头/躯/柄/尾 IoU", size=8.8, color=INK2)
    txt(9.62, 1.92, "L4 校准 ECE + 运动学", size=8.8, color=INK2)

    arrow(8.9, 2.9, 9.4, 5.2)
    arrow(8.9, 2.9, 9.4, 2.75)

    # 输出
    box(0.3, 0.3, 11.4, 0.62, fc="#f5f4f1", ec="none", r=0.3)
    txt(6.0, 0.61, "输出：结构化鱼体 3D 资产（参数化网格 + 部件语义 + 骨骼绑定 + "
                   "不确定性 + 可动画序列），对接渔业体尺测量 / 仿生设计 / 虚拟仿真",
        size=9.2, color=INK, ha="center")

    # 数据源标注
    txt(4.15, 0.98, "数据源：ScanAllFish / oVert CT 注册（3.3 万鱼种形态覆盖）"
        " + Animal3D 类单图标注 + 水族馆/养殖场多视角视频", size=8.2, color=MUT, ha="center")
    fig.savefig(os.path.join(OUT, "fig7_architecture.png"), dpi=200,
                bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# 图 8 形状空间
# =====================================================================
def _side_view(ax, verts, color, label, lw=1.4, alpha=1.0):
    x, y = verts[:, 0], verts[:, 1]
    m = verts[:, 2] > 0.95 * np.abs(verts[:, 2]).max()
    ax.plot(x[m], y[m], color=color, lw=lw, alpha=alpha)
    m2 = verts[:, 2] < -0.95 * np.abs(verts[:, 2]).max()
    ax.plot(x[m2], y[m2], color=color, lw=lw, alpha=alpha, ls="--")
    ax.text(0.02, y.max() + 0.045, label, fontsize=8.5, color=color)


def fig8():
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.2))
    for ax in axes.ravel():
        ax.set_xlim(-0.05, 1.15); ax.set_ylim(-0.3, 0.42)
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=MUT, labelsize=7.5)
        ax.set_xlabel("体长方向 x/BL", fontsize=8, color=MUT)
        ax.set_ylabel("背腹 y/BL", fontsize=8, color=MUT)

    # (a) 三种体型
    ax = axes[0, 0]
    for beta, c, name in [
        ((0.10, 1.0, 0.55, 0.8, 0.8, 0.9), C1, "鳗形·低体高·长尾柄"),
        ((0.14, 1.0, 0.35, 1.0, 1.0, 1.0), C3, "鲹形·平均鱼"),
        ((0.20, 1.15, 0.28, 1.15, 1.1, 1.15), C2, "金枪鱼形·高体·细尾柄"),
    ]:
        v, _ = core.make_template(beta)
        _side_view(ax, v, c, name)
    ax.set_title("(a) 形状参数 β 控制的体型谱（实线=左缘，虚线=右缘）",
                 fontsize=9, color=INK)

    # (b) 形状模式
    ax = axes[0, 1]
    base = np.zeros(core.SHAPE_DIM)
    v0, _ = core.make_template(core.beta_from_shape(base))
    _side_view(ax, v0, MUT, "平均鱼")
    for d, c, name in [(0, C1, "模式0：体高 ±"), (2, C2, "模式2：尾柄粗细 ±"),
                       (5, C3, "模式5：尾鳍展长 ±")]:
        a = np.zeros(core.SHAPE_DIM); a[d] = 1.2
        v, _ = core.make_template(core.beta_from_shape(a))
        _side_view(ax, v, c, name)
    ax.set_title("(b) 形状空间的解剖学模式（类比 SMAL 的 PCA 基）",
                 fontsize=9, color=INK)

    # (c) 训练集分布
    ax = axes[1, 0]
    rs = np.random.default_rng(3)
    alphas = rs.normal(0, 0.7, (400, core.SHAPE_DIM))
    betas = np.stack([core.beta_from_shape(a) for a in alphas])
    ax.scatter(betas[:, 0], betas[:, 2], s=6, c=alphas[:, 5], cmap="viridis",
               alpha=0.75, edgecolors="none")
    ax.set_xlabel("体高系数 k_body", fontsize=8, color=MUT)
    ax.set_ylabel("尾柄系数 k_peduncle", fontsize=8, color=MUT)
    ax.set_title("(c) 合成注册集 400 条（颜色=尾鳍展长系数）", fontsize=9, color=INK)

    # (d) 单图回归散点
    ax = axes[1, 1]
    alphas, betas, meshes = T.synthesize_fishes(150, "test")
    sig = np.stack([T.project(m) for m in meshes])
    model = T.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "results", "fish_smal_model.npz"))
    pred, sigma = model["reg"].predict_mc(sig)
    Z = np.stack([model["pca"].encode(b) for b in betas])
    ax.scatter(Z[:, 0], pred[:, 0], s=9, c=sigma[:, 0], cmap="magma",
               alpha=0.85, edgecolors="none")
    lim = 0.9
    ax.plot([-lim, lim], [-lim, lim], color=MUT, lw=0.8, ls="--")
    ev = 1 - ((pred - Z) ** 2).sum() / ((Z - Z.mean(0)) ** 2).sum()
    ax.set_xlabel("真实系数 Z0", fontsize=8, color=MUT)
    ax.set_ylabel("单图回归 Zhat0", fontsize=8, color=MUT)
    ax.set_title(f"(d) 主形状系数回归（R²={float(ev):.2f}，颜色=σs）",
                 fontsize=9, color=INK)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig8_shapespace.png"), dpi=200,
                bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# 图 9 端到端重建对比（俯视投影叠加）
# =====================================================================
def fig9():
    alphas, betas, meshes = T.synthesize_fishes(12, "test")
    model = T.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "results", "fish_smal_model.npz"))
    fig, axes = plt.subplots(3, 4, figsize=(11.2, 3.9))
    for i, ax in enumerate(axes.ravel()):
        gt = meshes[i]
        sig = T.project(gt)[None, :]
        pred, _ = model["reg"].predict_mc(sig)
        beta_hat = model["pca"].decode(pred[0])
        vh, _ = core.make_template(beta_hat)
        # 侧视投影（x-y 密度散点）
        ax.scatter(gt[:, 0], gt[:, 1], s=1.2, c=C1, alpha=0.35, edgecolors="none")
        ax.scatter(vh[:, 0], vh[:, 1], s=1.2, c=C2, alpha=0.5, edgecolors="none")
        cd = E.chamfer(vh, gt, n=800)
        ax.set_xlim(-0.05, 1.1); ax.set_ylim(-0.28, 0.34)
        ax.set_facecolor(SURFACE)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(f"CD={cd:.3f}", fontsize=7.5, color=MUT, pad=2)
    fig.suptitle("端到端单图重建：蓝=真值网格投影，红=FISH-SMAL 重建投影（12 个测试样本）",
                 fontsize=9.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, "fig9_e2e.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# 图 10 游动序列
# =====================================================================
def fig10():
    beta = core.beta_from_shape(np.array([0.35, 0.2, 0, 0.1, 0.1, 0.5]))
    v0, xs = core.make_template(beta)
    sk = core.FishSkeleton(xs)
    W = core.lbs_weights(v0, xs)
    ts = np.linspace(0, 1.0, 8)   # 一个完整尾动周期（f=1.6Hz → T≈0.625s，取整周期演示）
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 3.4))
    for ax, t in zip(axes.ravel(), ts):
        _, y = core.lighthill_wave(xs, t)
        joints, R = sk.pose_midline(y)
        v = core.skin(v0, joints, R, W)
        # 俯视投影（x-y 为游动平面）
        ax.scatter(v[:, 0], v[:, 1], s=0.8, c=C3, alpha=0.4, edgecolors="none")
        ax.plot(joints[:, 0], joints[:, 1], color=INK, lw=1.6)
        ax.set_xlim(-0.12, 1.12); ax.set_ylim(-0.16, 0.16)
        ax.set_facecolor(SURFACE)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(f"t={t:.2f}T", fontsize=8, color=MUT, pad=2)
    fig.suptitle("LBS 蒙皮行波游动序列（俯视，黑线=脊柱中线；鲹形包络 A(x)=c1·x+c2·x²）",
                 fontsize=9.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(OUT, "fig10_swim.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig7(); print("fig7 ok")
    fig8(); print("fig8 ok")
    fig9(); print("fig9 ok")
    fig10(); print("fig10 ok")
