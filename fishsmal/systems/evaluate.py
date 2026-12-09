# -*- coding: utf-8 -*-
"""FISH-SMAL 评估系统。

三层评估（对标 SMAL 家族与 03 方案 PartSense-Bench 的思想，按鱼体改造）：
  L1 几何保真：CD(Chamfer) / F-score@τ / 体积 IoU —— 对标 GSO/Animal3D 协议；
  L2 形态学正确性：体高比/尾柄比/尾展比等鱼体测量学(morphometrics)误差 ——
      鱼体特有（渔业体尺口径，对标蓝点马鲛双目重建文献的误差报告方式）；
  L3 语义部件正确性：头/躯干/尾柄/尾鳍顶点分类 IoU —— 部件级语义评测。
另含运动学评估（波动姿态下的形状稳定性）与不确定性校准（ECE）。
"""
from __future__ import annotations
import numpy as np

from core import make_template, part_labels, FishSkeleton, lighthill_wave, lbs_weights, skin


# ----------------------------------------------------------------------
# L1 几何
# ----------------------------------------------------------------------
def _sample(mesh, n=2000, seed=0, strat_by=None):
    """按轴向截面分层采样（同一截面顶点近乎重合，纯随机采样会失真）。"""
    rs = np.random.default_rng(seed)
    if strat_by is None:
        strat_by = np.round(mesh[:, 0], 6)
    idx = []
    for g in np.unique(strat_by):
        m = np.where(strat_by == g)[0]
        k = max(1, int(round(len(m) * n / len(mesh))))
        idx.append(rs.choice(m, min(k, len(m)), replace=False))
    idx = np.concatenate(idx)
    return mesh[idx]


def chamfer(a, b, n=2000, seed=0):
    A, B = _sample(a, n, seed), _sample(b, n, seed)
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    return float(np.sqrt((d.min(1) ** 2).mean() + (d.min(0) ** 2).mean()))


def f_score(a, b, tau=0.05, n=2000, seed=0):
    A, B = _sample(a, n, seed), _sample(b, n, seed)
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    pa = (d.min(1) < tau).mean()
    pb = (d.min(0) < tau).mean()
    return float(2 * pa * pb / (pa + pb + 1e-12))


def volume_iou(a, b, res=64):
    def vox(m):
        i = np.clip((m[:, 0] * (res - 1)).astype(int), 0, res - 1)
        j = np.clip(((m[:, 1] / (abs(m[:, 1]).max() + 1e-9) + 1) * (res - 1) / 2).astype(int), 0, res - 1)
        k = np.clip(((m[:, 2] / (abs(m[:, 2]).max() + 1e-9) + 1) * (res - 1) / 2).astype(int), 0, res - 1)
        g = np.zeros((res, res, res), bool)
        g[i, j, k] = True
        return g
    ga, gb = vox(a), vox(b)
    return float((ga & gb).sum() / (ga | gb).sum())


# ----------------------------------------------------------------------
# L2 形态学（鱼体测量学口径）
# ----------------------------------------------------------------------
def morphometrics(mesh, n_bins=24):
    """返回鱼体测量学特征（BL 归一）。与渔业体尺定义对齐：
    depth = 最大体高/体长；peduncle = 0.75L 处体高/最大体高；
    tail_span = 尾端(≈0.96L)处体高/最大体高。

    弯体姿态下（LBS 蒙皮后）先估计中线（宽 x 分箱的截面均值，
    Unwind 拉直思想），再取逐段半径包络，保证跨姿态可比。"""
    x, y, z = mesh[:, 0], mesh[:, 1], mesh[:, 2]
    edges = np.linspace(0, 1, n_bins + 1)
    cx, cy, cz, rad = [], [], [], []
    for i in range(n_bins):
        m = (x >= edges[i]) & (x <= edges[i + 1] if i == n_bins - 1
                               else x < edges[i + 1])
        if not m.any():
            cx.append(edges[i]); cy.append(0.0); cz.append(0.0); rad.append(0.0)
            continue
        mx, my, mz = x[m].mean(), y[m].mean(), z[m].mean()
        cx.append(mx); cy.append(my); cz.append(mz)
        rad.append(np.sqrt((y[m] - my) ** 2 + (z[m] - mz) ** 2).max())
    cx, cy, cz, rad = map(np.asarray, (cx, cy, cz, rad))
    s = np.concatenate([[0], np.cumsum(np.sqrt(np.diff(cx) ** 2 + np.diff(cy) ** 2))])
    s = s / (s[-1] + 1e-12)                        # 弧长坐标 ∈[0,1]
    env = np.interp(np.linspace(0, 1, n_bins), s, rad)   # 半径包络(弧长重采样)
    dmax = env.max() + 1e-12
    q = np.linspace(0, 1, n_bins)
    depth = float(dmax)
    ped = float(np.interp(0.75, q, env) / dmax)
    tail = float(np.interp(0.96, q, env) / dmax)
    return np.array([depth, ped, tail])


def morph_error(pred, gt):
    return np.abs(morphometrics(pred) - morphometrics(gt))


# ----------------------------------------------------------------------
# L3 部件语义
# ----------------------------------------------------------------------
PARTS = ["head", "trunk", "peduncle", "caudal_fin"]


def part_ious(pred_mesh, gt_mesh):
    """按解剖坐标规则标注（真实系统由语义前端预测，此处用规则真值）。"""
    lp, lg = part_labels(pred_mesh), part_labels(gt_mesh)
    out = {}
    for p in PARTS:
        mp, mg = lp == p, lg == p
        inter, union = (mp & mg).sum(), (mp | mg).sum()
        out[p] = float(inter / union) if union else 1.0
    return out


# ----------------------------------------------------------------------
# L4 不确定性校准（ECE）与运动学稳定性
# ----------------------------------------------------------------------
def ece(sigma, err, n_bins=5):
    """σ（预测不确定性）与实际误差 |err| 的校准：分箱比较平均 σ 与平均误差。"""
    sigma, err = np.asarray(sigma), np.asarray(err)
    qs = np.quantile(sigma, np.linspace(0, 1, n_bins + 1))
    e, w = 0.0, 0.0
    for i in range(n_bins):
        m = (sigma >= qs[i]) & (sigma <= qs[i + 1] if i == n_bins - 1 else sigma < qs[i + 1])
        if m.sum() == 0:
            continue
        e += m.sum() / len(sigma) * abs(sigma[m].mean() - err[m].mean())
        w += m.sum() / len(sigma)
    return float(e / w) if w else 0.0


def kinematic_consistency(model, beta, n_frames=8, t_end=0.5):
    """游动波激励下的截面半径保持：LBS 蒙皮应保持顶点到其**绑定关节**
    的距离（截面沿脊柱刚性旋转，半径不变）——形状参数在运动中的真不变量。
    用蒙皮权重 argmax 的绑定关节比较（绑定关系由 lbs_weights 固定）。"""
    v0, xs = make_template(beta)
    sk = FishSkeleton(xs)
    W = lbs_weights(v0, xs)
    bind = W.argmax(axis=1)                       # 每顶点主绑定关节
    J0 = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
    d0 = np.linalg.norm(v0 - J0[bind], axis=1)
    errs = []
    for t in np.linspace(0, t_end, n_frames):
        _, y = lighthill_wave(xs, t)
        joints, R = sk.pose_midline(y)
        v = skin(v0, joints, R, W)
        d1 = np.linalg.norm(v - joints[bind], axis=1)
        errs.append(np.abs(d1 - d0).max())
    return float(np.mean(errs))


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def evaluate(pred_mesh, gt_mesh, sigma=None, err=None):
    rep = {
        "CD": round(chamfer(pred_mesh, gt_mesh), 5),
        "F@0.05": round(f_score(pred_mesh, gt_mesh), 4),
        "IoU": round(volume_iou(pred_mesh, gt_mesh), 4),
        "morph_err": [round(float(x), 4) for x in morph_error(pred_mesh, gt_mesh)],
        "part_iou": {k: round(v, 4) for k, v in part_ious(pred_mesh, gt_mesh).items()},
    }
    if sigma is not None and err is not None:
        rep["ECE"] = round(ece(sigma, err), 4)
    return rep


if __name__ == "__main__":
    a, xs = make_template((0.14, 1.0, 0.35, 1.0, 1.0, 1.0))
    b, _ = make_template((0.18, 1.2, 0.30, 1.1, 1.0, 1.2))
    print("同形状:", evaluate(a, a))
    print("异形状:", evaluate(a, b))
