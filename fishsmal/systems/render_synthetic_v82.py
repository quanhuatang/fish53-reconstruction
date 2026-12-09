# -*- coding: utf-8 -*-
"""FISH-SMAL v8.2：反荫蔽-体型律驱动的合成纹理。

v8.1 诊断：纹理参数直接照抄照片统计时，合成特征的形状相关性 ≈0
（照片三带背腹差被阴影污染，且与该标本体型的关系在合成中丢失）。
v8.2 修正：合成纹理的背腹明暗差 ΔL 由**真值体型驱动**——用折内
训练标本拟合 (体型幅度 amp → 照片实测 ΔL) 的线性关系，注入合成，
使合成数据携带与真实照片一致的「反荫蔽-体型律」信号（文献 F2：
反荫蔽强度与体型/侧面积相关；实验 5.4：三带亮度与 PC1 r=0.49-0.60）。
"""
from __future__ import annotations

import numpy as np


def amp_of(env: np.ndarray) -> float:
    """体型幅度：平均体高（2*ry 均值，体长归一坐标）。"""
    return float(2.0 * env[0].mean())


def dv_of(fs3: np.ndarray) -> float:
    """照片实测背腹亮度差 ΔL（Lab L 单位）：L腹 - L背（反荫蔽强度）。"""
    return float(fs3[8] * 255 - fs3[0] * 255)


def fit_dv_law(envs: list[np.ndarray], fs3s: list[np.ndarray]):
    """折内拟合 ΔL = a * amp + b（收缩：样本少时向均值靠拢）。"""
    amps = np.array([amp_of(e) for e in envs])
    dvs = np.array([dv_of(f) for f in fs3s])
    n = len(amps)
    if n < 4:
        return lambda amp: float(np.clip(dvs.mean(), 5, 60))
    # 标准化线性回归 + 收缩（相关低时斜率趋 0）
    r = float(np.corrcoef(amps, dvs)[0, 1]) if np.std(amps) > 1e-9 and np.std(dvs) > 1e-9 else 0.0
    shrink = max(0.0, min(1.0, r))            # 相关系数作收缩因子
    s = np.polyfit(amps, dvs, 1)
    mu_a, mu_d = amps.mean(), dvs.mean()
    slope = s[0] * shrink

    def law(amp: float) -> float:
        return float(np.clip(mu_d + slope * (amp - mu_a), 4, 70))

    return law


def synth_views_v82(verts, fs3, env, dv_law, rng, n_views,
                    render_fish_view, base_mod):
    """v8.2 合成视图：纹理背腹差由体型律给定，其余同 v8.1。"""
    from train_real import fs3_color, fs2_geometry, fs1_contour
    from train_real_v4 import shading_profile_abs, feat_color_lowdim
    from train_real_v4 import contour_to_envelope
    from train_real import CONFIG

    amp = amp_of(env)
    dv = dv_law(amp)                                # 体型驱动的反荫蔽强度
    # 中段亮度从照片取（颜色域贴近），背腹按 dv 展开
    L_mid = float(np.clip(fs3[4] * 255, 60, 130))
    L_back = np.clip(L_mid - dv / 2, 25, 115)
    L_belly = np.clip(L_mid + dv / 2, 45, 150)
    tex0 = {"L_back": float(L_back), "L_belly": float(L_belly),
            "a": float(fs3[1] * 255), "b": float(fs3[2] * 255)}

    out = []
    jit = base_mod.V8["jitter_deg"]
    for k in range(n_views):
        rot_x = float(rng.uniform(-jit, jit)) if k else 0.0
        rot_z = float(rng.uniform(-jit, jit)) if k else 0.0
        tex_k = {kk: val * (1 + 0.15 * rng.standard_normal()) for kk, val in tex0.items()}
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
            "gt": None,
        })
    return out
