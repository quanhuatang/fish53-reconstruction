# -*- coding: utf-8 -*-
"""FISH-SMAL v8：合成数据引擎（任务3 实现，方案见 docs/08-v8技术方案.md）。

核心思想：v7 诊断表明照片轮廓被透视噪声淹没（r=0.073）而明暗分布携带
形状信号（r=0.49-0.60）；v8 用扫描网格渲染**正交投影**合成照片
（无透视噪声），在「特征→形状系数」的干净合成对上学习映射 F，
再在真实样本上用收缩回归校正域差距 G（λ→∞ 退化为纯合成先验）。

合成管线（对齐 shading_profile_abs 的特征提取口径）：
  1. 顶点网格（已对齐解剖坐标，体长归一）
  2. 正交投影到图像平面（x→列，y→行翻转：背朝上）
  3. Lambert shading：顶光方向光 + 均匀环境光
  4. 反荫蔽纹理：背部深/腹部浅（Lab 三带来源口径），梯度强度从
     训练折照片统计采样
  5. 小扰动视图：绕 x/z 轴 ±5° 旋转（模拟手持不稳）
  6. 与真实照片同尺寸栅格化 → mask + 伪彩色图 → 与真实样本完全相同的
     特征提取器（fs3_color / shading_profile_abs / v5_feats）

严格无泄漏：LOPO 折内只用训练标本网格渲染。
"""
from __future__ import annotations

import numpy as np
import cv2

from train_real import (CONFIG, fs3_color, fs2_geometry, fs1_contour,
                        envelope, align_fish)
from train_real_v4 import (shading_profile_abs, contour_to_envelope,
                           feat_color_lowdim)

V8 = {
    "n_views": 8,            # 每标本合成视图数
    "img_size": 320,         # 合成图像边长（像素）
    "light_dir": (0.0, -0.75, -0.66),   # 顶光（y 负=上方来光）
    "ambient": 0.55,         # 环境光比例（匹配真实照片的平均照度分布）
    "jitter_deg": 5.0,       # 绕 x/z 小旋转
    "tex_dv_quantiles": (0.25, 0.75),    # 反荫蔽梯度采样分位
}


# ----------------------------------------------------------------------
# 1. 网格渲染：正交投影 + Lambert + 反荫蔽
# ----------------------------------------------------------------------
def render_fish_view(verts: np.ndarray, rot_x: float = 0.0, rot_z: float = 0.0,
                     tex_params: dict | None = None, cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """顶点 → (BGR 图, mask)。正交投影，无透视噪声。

    tex_params: {"L_back","L_belly","a","b"} Lab 亮度参数（反荫蔽：
    背部 L 低、腹部 L 高；颜色 a/b 均匀）。
    """
    c = {**V8, **(cfg or {})}
    tex = tex_params or {"L_back": 90.0, "L_belly": 150.0, "a": 2.0, "b": 1.0}

    v = verts.copy()
    # 小扰动旋转（绕 x：俯仰；绕 z：面内滚转）
    if rot_x:
        r = np.deg2rad(rot_x)
        Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        v = v @ Rx.T
    if rot_z:
        r = np.deg2rad(rot_z)
        Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
        v = v @ Rz.T

    # 正交投影：x→u，y→v（翻转使背朝上），z 仅用于 shading。
    # 关键：保持纵横比（体轴长边满幅、短边按同一比例居中），否则轮廓
    # 幅度被拉错（初版 bug：两轴各自归一化到满幅）。
    S = c["img_size"]
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    span_x = max(1e-9, x.max() - x.min())
    span_y = max(1e-9, y.max() - y.min())
    scale = (S - 8) / span_x                       # 统一比例：体轴满幅
    u = (x - x.min()) * scale + 4.0
    vv = (y.max() - y) * scale + (S - span_y * scale) / 2.0   # 背腹居中

    # Lambert shading（顶光）
    L = np.asarray(c["light_dir"], float)
    L = L / np.linalg.norm(L)
    n = np.zeros_like(v)
    # 顶点法线：用邻域协方差最小特征向量近似——网格顶点数大，改为
    # 用位置离散梯度：法线 ≈ (dx,dy,dz) 数值不可得时退化为球面近似。
    # 简化：以径向方向近似法线（鱼体近凸，径向法线与真实法线在
    # 侧视投影下 shading 误差可接受，且合成/真实共用同一特征提取器）。
    ctr = np.array([(x.max() + x.min()) / 2, 0.0, 0.0])
    rad = v - ctr
    rn = np.linalg.norm(rad, axis=1, keepdims=True) + 1e-9
    n = rad / rn
    ndl = np.clip(n @ L, 0, 1)

    # 反荫蔽纹理：背部（y>0）深、腹部（y<0）浅。
    # tex 的 L 参数是照片 Lab L 通道口径（OpenCV 存储 0-255，均值 ~123）；
    # shade∈[ambient,1] 乘性调光。BGR 三通道从 Lab 近似反解：
    #   B≈L*0.9 + b, G≈L*1.0, R≈L*1.1 - a/2（Lab→sRGB 的线性近似，
    #   落在 8bit 动态范围内；合成/真实共用同一特征提取器，残差由
    #   第二段 G 的域校正吸收）。
    t = np.clip((y / max(1e-9, y.max())), -1, 1)          # -1 腹 .. +1 背
    L_pix = tex["L_belly"] + (tex["L_back"] - tex["L_belly"]) * (0.5 + 0.5 * t)
    shade = c["ambient"] + (1 - c["ambient"]) * ndl
    L_out = np.clip(L_pix * shade, 0, 255)

    # 栅格化（CV2 画填充三角形太重，用点密度栅格：顶点直接投影为像素）
    img = np.zeros((S, S, 3), np.uint8)
    mask = np.zeros((S, S), np.uint8)
    ui = np.round(u).astype(int).clip(0, S - 1)
    vi = np.round(vv).astype(int).clip(0, S - 1)
    # 顶点密度 44k 级 → 均匀覆盖（对齐后的网格在投影面分布均匀）
    # Lab→BGR 线性近似（见上注释）
    img[vi, ui, 0] = np.clip(L_out * 0.92 + tex["b"], 0, 255).astype(np.uint8)
    img[vi, ui, 1] = np.clip(L_out * 1.00, 0, 255).astype(np.uint8)
    img[vi, ui, 2] = np.clip(L_out * 1.05 - tex["a"] / 2, 0, 255).astype(np.uint8)
    mask[vi, ui] = 255
    # 稀疏像素 → 膨胀填充（闭合投影区域）
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.dilate(mask, k, iterations=2)
    mask = cv2.medianBlur(mask, 5)
    kernel = np.ones((7, 7), np.float32) / 49
    for ch in range(3):
        sm = cv2.filter2D(img[:, :, ch].astype(np.float32), -1, kernel)
        img[:, :, ch] = np.where(mask > 0, sm, img[:, :, ch]).astype(np.uint8)

    return img, mask


# ----------------------------------------------------------------------
# 2. 纹理参数从真实照片统计（保持颜色域贴近）
# ----------------------------------------------------------------------
def tex_from_sample(fs3: np.ndarray) -> dict:
    """fs3 尾部 22 维颜色统计 → 反荫蔽纹理参数。

    fs3_color 输出：L/a/b/std ×三带(12) + ac/dom/dv_ab/dv_l(4)，
    其中 [0]=L背 [4]=L中 [8]=L腹、[1]=a背 [2]=b背（L 均为 /255 归一化，
    OpenCV 8bit Lab 口径——真实照片 mask 内 L 均值 ≈82/255）。
    背腹差 clip 到 [8, 60]（Lab L 单位）：照片三带含背景阴影污染，
    实际鱼体反荫蔽差约 10-30 Lab 单位。
    """
    Lb = float(np.clip(fs3[0] * 255, 30, 110))
    Lf = float(np.clip(fs3[8] * 255, 50, 150))
    # 背腹差限幅（防阴影污染放大）
    if Lf - Lb > 60:
        Lf = Lb + 60
    elif Lf < Lb + 8:
        Lf = Lb + 8
    return {
        "L_back": Lb, "L_belly": Lf,
        "a": float(fs3[1] * 255), "b": float(fs3[2] * 255),
    }


# ----------------------------------------------------------------------
# 3. 合成样本生成（LOPO 折内调用）
# ----------------------------------------------------------------------
def synth_views(verts: np.ndarray, fs3: np.ndarray, rng: np.random.Generator,
                n_views: int | None = None) -> list[dict]:
    """一个标本 → n_views 个合成视图样本（特征与真实样本同口径）。

    返回列表元素与 train_real.load_dataset 的样本 dict 同构：
    {"sid", "env", "curves", "fs1", "fs2", "fs3", "_shade", "_color4", "gt"}
    其中 gt/env 为该标本真值（合成样本与真值天然配对，无需照片）。
    """
    nv = n_views or V8["n_views"]
    tex = tex_from_sample(fs3)
    env = envelope(verts, CONFIG["n_bins"])
    out = []
    for k in range(nv):
        rot_x = float(rng.uniform(-V8["jitter_deg"], V8["jitter_deg"])) if k else 0.0
        rot_z = float(rng.uniform(-V8["jitter_deg"], V8["jitter_deg"])) if k else 0.0
        # 纹理微扰动（光照/反荫蔽强度个体差）
        tex_k = {kk: val * (1 + 0.1 * rng.standard_normal()) for kk, val in tex.items()}
        img, mask = render_fish_view(verts, rot_x, rot_z, tex_k)
        curves = contour_to_envelope(mask)
        out.append({
            "sid": "synth",
            "env": env,
            "curves": curves,
            "fs1": fs1_contour(curves),
            "fs2": np.concatenate([fs1_contour(curves), fs2_geometry(curves)]),
            "fs3": np.concatenate([fs1_contour(curves), fs2_geometry(curves),
                                   fs3_color(img, mask)]),
            "_shade": shading_profile_abs(img, mask),
            "_color4": feat_color_lowdim(img, mask),
            "gt": None,   # 合成样本不用照片端 gt（真值由 verts 派生，同 env）
        })
    return out
