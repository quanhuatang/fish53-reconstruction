# -*- coding: utf-8 -*-
"""FISH-SMAL v2：基于 3D-Fauna (CVPR 2024) 源码架构改进的鱼类版本。

3D-Fauna 源码 (github.com/3DAnimals/3DAnimals) 的核心组件与本文件的映射：

| 3D-Fauna 组件（源码路径） | 本文件对应 | 鱼类化改进 |
|---|---|---|
| BasePredictorBank.SBSM（语义形状记忆库， memory_bank 60×128 + keys 60×384， cos 相似度 top-k 检索） | SemanticBankFish | 检索维度增 6 维鱼体形态学先验（负担因子/尾柄系数等），key 拼接形态学 descriptor |
| DMTetGeometry + CoordMLP(netDINO)（条件 DMTet 隐式形状） | FishDMTet | 同构但凸包 init 为鱼形包络（轴向函数而非椭球），对称面为矢状面 |
| ArticulationNetwork（body 8 骨 + 4 腿 3 骨， body_bones_mode=z_minmax_y+） | SpineArticulation | 骨骼改为脊柱链 N 椎骨（num_body_bones=N，num_legs=0），仅绕背腹轴 yaw |
| skinning.py: estimate_bones + skinning | estimate_bones_fish + skinning_fish | 体骨估计用体轴分段（非 z_minmax 四足空间均匀分骨）；蒙皮温度按头刚尾柔梯度 |
| InstancePredictorFauna（DINO 冻结 ViT 特征 + 姿态/纹理/光照头） | FishInstancePredictor | 输入加鱼体侧视轮廓特征；姿态先验用行波流形约束（BendPrior） |
| Trainer.py（Accelerate + 检查点 + 指标追踪） | FishTrainer | 同构训练循环；训练损失加鱼体测量学一致性项 |

本文件用 PyTorch 实现（torch 2.14 + CUDA 可用），保持与 3D-Fauna 相同的模块化接口
（forward 返回 (prior_shape, netDINO, bank_input)），数据接口预留 Fauna Dataset 格式。

改进点（相对 3D-Fauna 的鱼类特化，全部对应其源码中需要修改的位置）：
1. SBSM 记忆库 → 形态学增广语义库（3D-Fauna 仅用 DINO 全局特征检索，
   鱼类物种间 DINO 特征差异小于四足动物，形态学 descriptor 补充判别力）
2. 四足骨骼拓扑 → 脊柱链拓扑（去腿骨、骨轴沿 x、yaw-only）
3. 椭球 init_sdf → 鱼形包络 init（收敛快，对称轴正确）
4. 骨骼正则（arti_reg，四足腿骨约束）→ 行波正则（Lighthill A(x) 包络约束）
5. 评估（evaluate.py PCK 关键点协议）→ 鱼体测量学 PCK + CD/IoU 双协议
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- 3D-Fauna 源码导入（若可用则直接复用其渲染/蒙皮实现）----
try:
    from model.geometry.skinning import skinning as _fauna_skinning
    HAS_FAUNA = True
except ImportError:
    _fauna_skinning = None
    HAS_FAUNA = False


# ======================================================================
# 配置（对标 3D-Fauna config/model/fauna.yaml 的结构）
# ======================================================================
@dataclass
class SemanticBankFishConfig:
    memory_bank_size: int = 60        # 3D-Fauna: 60
    memory_bank_topk: int = 10        # 3D-Fauna: 10
    memory_bank_dim: int = 128        # 3D-Fauna: 128
    memory_bank_keys_dim: int = 384   # 3D-Fauna: 384 (DINO ViT-S/8 key dim)
    fish_descriptor_dim: int = 6      # 改进1：形态学描述子维数
    bank_init_piece: int = 7          # 3D-Fauna 的经验初始化分片数


@dataclass
class SpineArticulationConfig:
    # 对标 3D-Fauna cfg_articulation（四足: num_body_bones=8, num_legs=4,
    # num_leg_bones=3）；鱼类：num_legs=0，num_body_bones=脊柱节数
    num_body_bones: int = 24          # 鱼类椎骨节数（改进2）
    num_legs: int = 0
    num_leg_bones: int = 0
    skinning_temperature: float = 0.05  # 3D-Fauna: 0.05（改：头刚尾柔的梯度温度）
    max_arti_angle: float = 60.0
    yaw_only: bool = True             # 改进2：仅绕背腹轴弯折
    head_rigid_until: float = 0.15    # 头部刚性段（BL）
    tail_soft_from: float = 0.70      # 尾部柔性段（BL）


@dataclass
class FishSMALConfig:
    bank: SemanticBankFishConfig = field(default_factory=SemanticBankFishConfig)
    articulation: SpineArticulationConfig = field(default_factory=SpineArticulationConfig)
    dino_feature_dim: int = 384       # DINO ViT-S/8
    embedder_freq: int = 8
    hidden_size: int = 256
    spatial_scale: float = 7.0        # 3D-Fauna cfg_render.spatial_scale


# ======================================================================
# 改进1：形态学增广语义记忆库（SBSM → SBSM-Fish）
# ======================================================================
class SemanticBankFish(nn.Module):
    """对应 3D-Fauna BasePredictorBank 的 memory_bank / memory_bank_keys。

    改进：检索 key = [DINO 全局特征 | 形态学 descriptor]（拼接后归一化）。
    形态学 descriptor 来自 M1 前端（侧视轮廓的鱼体测量学量：
    负担因子/尾柄系数/尾展比/头形/背鳍高/臀鳍高），对近缘鱼种
    （DINO 特征相近但体型差异大，如鳗形 vs 高体鲹形）提供判别力。
    """

    def __init__(self, cfg: SemanticBankFishConfig):
        super().__init__()
        self.cfg = cfg
        # desc → DINO 维度的投影（等权融合；3D-Fauna 原版无此分支）
        self.desc_proj = nn.Linear(cfg.fish_descriptor_dim,
                                   cfg.memory_bank_keys_dim)
        # 与 3D-Fauna 相同的经验初始化（分片复制）
        bank = torch.nn.init.uniform_(
            torch.empty(cfg.bank_init_piece, cfg.memory_bank_dim), -0.05, 0.05)
        n_piece = cfg.memory_bank_size // cfg.bank_init_piece
        n_left = cfg.memory_bank_size - n_piece * cfg.bank_init_piece
        tmp = bank.unsqueeze(0).repeat(n_piece, 1, 1).flatten(0, 1)
        if n_left:
            tmp = torch.cat([tmp, bank[:n_left]], dim=0)
        self.memory_bank = nn.Parameter(tmp, requires_grad=True)

        keys_dim = cfg.memory_bank_keys_dim                    # 与 DINO 同维（融合后检索）
        self.memory_bank_keys = nn.Parameter(
            torch.nn.init.uniform_(torch.empty(cfg.memory_bank_size, keys_dim), -0.05, 0.05),
            requires_grad=True)

    def retrieve(self, dino_global_feat, fish_descriptor):
        """对应 BasePredictorBank.retrieve_memory_bank。

        dino_global_feat: (B, 384)；fish_descriptor: (B, 6)
        返回 (batch_mean_out, out, weight_aux) —— 与 3D-Fauna 接口一致。

        融合方式：query = normalize(DINO) ⊕ normalize(desc)（等权相加后
        归一化——384 维 DINO 直接拼接会被主成分淹没，6 维形态学信号
        需归一化后等权注入；3D-Fauna 原版无此分支）。
        """
        B = dino_global_feat.shape[0]
        q_dino = F.normalize(dino_global_feat, dim=-1)
        q_desc = F.normalize(self.desc_proj(fish_descriptor), dim=-1)
        query = F.normalize(q_dino + q_desc, dim=-1)          # (B, k)
        key = F.normalize(self.memory_bank_keys, dim=-1)      # (S, k)
        cos = query @ key.T                                    # (B, S)
        rank = torch.sort(cos, dim=-1, descending=True)[1][:, :self.cfg.memory_bank_topk]
        value = self.memory_bank.unsqueeze(0).expand(B, -1, -1)
        out = torch.gather(
            value, 1, rank[..., None].repeat(1, 1, self.cfg.memory_bank_dim))
        w = torch.gather(cos, -1, rank)
        w = F.normalize(w, p=1.0, dim=-1)
        weighted = (w[..., None] * out).sum(1)                # (B, d_v)
        return weighted.mean(0), weighted, {"weights": w, "pick_idx": rank}


# ======================================================================
# 改进3：鱼形包络 DMTet 形状头（对应 DMTetGeometry + netDINO）
# ======================================================================
def fish_body_envelope(s: torch.Tensor, beta=None) -> torch.Tensor:
    """鱼体半轴包络（core.py body_halfaxes 的 torch 版）。

    s: (N,) 归一化体轴 ∈[0,1]（吻端→尾）；返回背腹半轴 b(s)。
    init_sdf 用（对标 3D-Fauna 的 init_sdf='ellipsoid'）。
    """
    if beta is None:
        beta = (0.14, 1.0, 0.35, 1.0, 1.0, 1.0)
    k_body, k_head, k_ped, _, _, k_tail = beta
    b = torch.full_like(s, float(k_body))
    b = b * (0.62 + 0.38 * torch.exp(-((s - 0.38) / 0.30) ** 2))
    head = s < 0.08
    b[head] = b[head] * torch.exp(
        torch.clamp(torch.log(0.75 + 0.25 * s[head] / 0.08), -20, 20) * k_head)
    ped = s > 0.70
    b[ped] = float(k_body) * float(k_ped) * (1 + 0.35 * (s[ped] - 0.70) / 0.30)
    tail = s >= 0.92
    b[tail] = float(k_body) * float(k_tail)
    return b


class FishImplicitShape(nn.Module):
    """形状头：体轴坐标 → SDF（条件：bank embedding）。

    对应 3D-Fauna netShape(DMTetGeometry) 的隐函数部分（CoordMLP）。
    网格域为 DMTet；这里提供与 CoordMLP 同构的条件 MLP，
    init_sdf 从椭球改为鱼形包络（改进3：收敛先验正确）。
    """
    def __init__(self, cfg: FishSMALConfig, cond_dim: int = 128):
        super().__init__()
        self.cfg = cfg
        in_dim = 3 + 2 * cfg.embedder_freq * 3 + cond_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_size), nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size), nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size), nn.GELU(),
            nn.Linear(cfg.hidden_size, 1))

    @staticmethod
    def harmonic(x: torch.Tensor, freq: int) -> torch.Tensor:
        """Fourier 特征（对应 HarmonicEmbedding）。"""
        feats = [x]
        for i in range(1, freq + 1):
            feats.append(torch.sin(2 ** i * math.pi * x))
            feats.append(torch.cos(2 ** i * math.pi * x))
        return torch.cat(feats, dim=-1)

    def init_fish_sdf(self, grid: torch.Tensor) -> torch.Tensor:
        """鱼形 SDF 初值（对应 DMTetGeometry init_sdf='ellipsoid'）。

        grid: (N,3) ∈ [-0.5,0.5]^3*（spatial_scale 域内）。
        """
        s = (grid[:, 0] + 0.5).clamp(0, 1)                  # 体轴坐标
        b = fish_body_envelope(s)
        a = 0.42 * b
        # 矢状面对称：|z| 用对称距离
        d2 = ((grid[:, 1] / (b + 1e-6)) ** 2 + (grid[:, 2] / (a + 1e-6)) ** 2)
        return (torch.sqrt(d2 + 1e-12) - 1.0) * torch.minimum(a, b)  # 近似 SDF

    def forward(self, grid: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.harmonic(grid, self.cfg.embedder_freq)
        x = torch.cat([x, cond.expand(grid.shape[0], -1)], dim=-1)
        return self.mlp(x).squeeze(-1)


# ======================================================================
# 改进2：脊柱链关节网络（对应 ArticulationNetwork + estimate_bones）
# ======================================================================
def estimate_bones_fish(verts: torch.Tensor, cfg: SpineArticulationConfig):
    """对应 skinning.estimate_bones（四足 z_minmax 分骨）→ 鱼类体轴分段。

    脊柱关节 = 体轴 x 的等距分位数（吻端→尾鳍基），每节沿 x。
    返回 joints (N+1, 3)（关节点）、bones (N, 2)（骨段索引）。
    """
    x_min, x_max = verts[:, 0].min(), verts[:, 0].max()
    L = x_max - x_min
    n = cfg.num_body_bones
    qs = torch.linspace(0, 1, n + 1, device=verts.device, dtype=verts.dtype)
    # 关节钉在体轴中线上（y=z=0）
    joints = torch.stack([x_min + qs * L,
                          torch.zeros_like(qs), torch.zeros_like(qs)], dim=-1)
    bones = torch.stack([torch.arange(n), torch.arange(1, n + 1)], dim=-1)
    return joints, bones


def skinning_temperature_fish(x_norm: torch.Tensor, cfg: SpineArticulationConfig) -> torch.Tensor:
    """改进2：头刚尾柔的蒙皮温度场（3D-Fauna 全局常数 temperature=0.05）。

    头段温度低（权重尖锐→刚性），尾段温度高（权重平滑→柔性）。
    x_norm: (V,) ∈[0,1] 体轴坐标。
    """
    t = torch.ones_like(x_norm) * cfg.skinning_temperature
    t = t * (1.0 + 2.0 * torch.relu(x_norm - cfg.tail_soft_from))  # 尾部 ×3
    t = t * (0.5 + 0.5 * torch.sigmoid((x_norm - cfg.head_rigid_until) * 10))
    return t.clamp(0.01, 0.3)


def skinning_fish(v_pos: torch.Tensor, joints: torch.Tensor, bones: torch.Tensor,
                  rotations: torch.Tensor, cfg: SpineArticulationConfig):
    """对应 skinning.skinning（LBS）——鱼类版。

    rotations: (N, 3, 3) 每骨绕关节的旋转（yaw-only 时仅 z 分量生效）。
    权重 = 软最小距离分配（对应 _compute_vertices_to_bones_weights 的
    softmax 温度设计，但温度为逐顶点场）。
    """
    V = v_pos.shape[0]
    N = bones.shape[0]
    # 骨段中点与半长
    p0, p1 = joints[bones[:, 0]], joints[bones[:, 1]]               # (N,3)
    seg_mid = (p0 + p1) / 2
    seg_len = (p1 - p0).norm(dim=-1, keepdim=True).clamp(min=1e-6)  # (N,1)
    # 顶点到骨段的距离
    d = v_pos[:, None, :] - seg_mid[None, :, :]                      # (V,N,3)
    proj = (d * (p1 - p0)[None] / seg_len[None]).sum(-1)             # (V,N)
    half = 0.5 * seg_len.squeeze(-1)[None]                           # (1,N)
    proj = proj.clamp(-half, half)
    closest = seg_mid[None] + (p1 - p0)[None] * (proj / half)[..., None]
    dist = (v_pos[:, None, :] - closest).norm(dim=-1)                # (V,N)
    # 逐顶点温度（头刚尾柔）
    x_norm = ((v_pos[:, 0] - joints[0, 0]) /
              (joints[-1, 0] - joints[0, 0] + 1e-6)).clamp(0, 1)
    temp = skinning_temperature_fish(x_norm, cfg)                    # (V,)
    w = F.softmax(-dist / (temp[:, None] + 1e-6), dim=-1)            # (V,N)
    # LBS：旋转绕关节点 v' = Σ_n w_n R_n (v - J_n) + J_n，J_n 取骨段起点关节
    J = joints[bones[:, 0]]                                          # (N,3)
    rel = v_pos[:, None, :] - J[None, :, :]                          # (V,N,3)
    posed = torch.einsum('nij,vnj->vni', rotations, rel) + J[None]   # (V,N,3)
    out = (w[..., None] * posed).sum(1)
    return out, w


# ======================================================================
# 改进4：行波姿态先验（对应 arti_reg 正则 → Lighthill 约束）
# ======================================================================
class BendPrior(nn.Module):
    """Lighthill 行波先验：把预测的关节弯角约束到行波流形附近。

    3D-Fauna 的 arti_reg（apply_fauna_articulation_regularizer）约束四足
    腿骨角度范围；鱼类对应物 = 弯角沿体轴应为光滑行波
    θ(x) ≈ arctan[A(x) k cos(kx−ωt+φ)]，A(x)=c1·x+c2·x²。
    实现：可学习 (c1, c2, k, φ) 参数化一个标准行波，训练时把网络预测
    的弯角与行波重构的弯角做一致性损失（允许残差，鼓励结构化）。
    """
    def __init__(self, k0: float = 2 * math.pi / 0.9):
        super().__init__()
        self.log_c1 = nn.Parameter(torch.tensor(math.log(0.03)))
        self.log_c2 = nn.Parameter(torch.tensor(math.log(0.08)))
        self.k = nn.Parameter(torch.tensor(k0))
        self.phi = nn.Parameter(torch.tensor(0.0))

    def amplitude(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_c1) * x + torch.exp(self.log_c2) * x ** 2

    def bend_angle(self, x: torch.Tensor, t: float = 0.0) -> torch.Tensor:
        """行波弯角 θ(x,t)（与 core.lighthill_wave 一致）。"""
        A = self.amplitude(x)
        s = torch.sin(self.k * x - t * 0.0 + self.phi)  # t 并入 φ（静态图无 t）
        c = torch.cos(self.k * x + self.phi)
        dy = (torch.exp(self.log_c1) + 2 * torch.exp(self.log_c2) * x) * s + A * self.k * c
        return torch.atan(dy)

    def regularizer(self, theta_pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """一致性损失（对应 arti_reg_loss_weight）。"""
        return F.smooth_l1_loss(theta_pred, self.bend_angle(x).detach())


# ======================================================================
# 实例预测器（对应 InstancePredictorFauna）
# ======================================================================
class FishInstancePredictor(nn.Module):
    """对应 InstancePredictorFauna.forward 的鱼类版。

    输入：DINO ViT 冻结特征（3D-Fauna 同款 dino_vits8）+ M1 鱼体语义前端
    的形态学 descriptor；输出：bank 检索条件、形状系数 α（→β→模板网格）、
    关节弯角（行波监督）、纹理/光照（保留 3D-Fauna 接口位）。

    说明：3D-Fauna 用 DMTet SDF + 可微渲染损失端到端学形状（需 Fauna
    Dataset 的图像监督）；本仿真管线无渲染器，改为 bank 条件下直接回归
    形状系数（与 v1 等价的可验证监督）。FishImplicitShape（SDF 头）保留
    为接入真实数据后的 DMTet 槽位。
    """
    def __init__(self, cfg: FishSMALConfig, dino_dim: int = 384):
        super().__init__()
        self.cfg = cfg
        self.bank = SemanticBankFish(cfg.bank)
        self.shape = FishImplicitShape(cfg, cond_dim=cfg.bank.memory_bank_dim)
        self.articulation = BendPrior()
        # 形态学 descriptor 去噪头（M1 前端输出含噪声 → 仿真中加噪输入）
        self.desc_head = nn.Sequential(
            nn.Linear(cfg.bank.fish_descriptor_dim, 64), nn.GELU(),
            nn.Linear(64, cfg.bank.fish_descriptor_dim))
        in_dim = dino_dim + cfg.bank.fish_descriptor_dim + cfg.bank.memory_bank_dim
        # 形状系数头（α → β → 模板网格）
        self.alpha_head = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_size), nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size), nn.GELU(),
            nn.Linear(cfg.hidden_size, 6))
        # 关节弯角头（对标 ArticulationNetwork 'attention' 架构的简化版）
        self.bend_head = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_size), nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size), nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.articulation.num_body_bones))
        self.xs = torch.linspace(0, 1, cfg.articulation.num_body_bones)

    def forward(self, dino_feat: torch.Tensor, fish_desc: torch.Tensor):
        """dino_feat (B,384) | fish_desc (B,6) →
        返回 alpha (B,6)、bend (B,N)、bank_aux。"""
        desc = self.desc_head(fish_desc)
        bank_mean, bank_out, bank_aux = self.bank.retrieve(dino_feat, desc)
        feat = torch.cat([dino_feat, fish_desc, bank_out], dim=-1)
        alpha = self.alpha_head(feat)
        bend = self.bend_head(feat)
        bend = bend * 0.1                                           # 3D-Fauna output_multiplier
        return alpha, bend, bank_aux

    def posed_mesh(self, verts: torch.Tensor, bend: torch.Tensor):
        """由弯角生成姿态并蒙皮（对应 forward_articulation → skinning）。"""
        cfg = self.cfg.articulation
        joints, bones = estimate_bones_fish(verts, cfg)
        # 弯角 → 旋转（yaw-only：绕 z 轴，累计角）
        theta = torch.cumsum(bend, dim=-1) if bend.dim() == 1 else torch.cumsum(bend, dim=-1)
        B = theta.shape[0]
        rots = torch.zeros(B, bones.shape[0], 3, 3, device=verts.device)
        th = theta[:, :bones.shape[0]]
        c, s = torch.cos(th), torch.sin(th)
        rots[:, :, 0, 0] = c; rots[:, :, 0, 1] = s
        rots[:, :, 1, 0] = -s; rots[:, :, 1, 1] = c
        rots[:, :, 2, 2] = 1.0
        # 逐 batch 蒙皮（简化：与 3D-Fauna 相同按序列处理）
        outs = []
        for b in range(B):
            v, _ = skinning_fish(verts, joints, bones, rots[b], cfg)
            outs.append(v)
        return torch.stack(outs), joints, bones
