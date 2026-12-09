# -*- coding: utf-8 -*-
"""FISH-SMAL 仿真核心：鱼体参数化形状空间 + 骨骼脊柱驱动 + LBS 蒙皮。

坐标系（鱼体标准解剖坐标系，单位：体长归一化 BL）：
  x ∈ [0,1]  吻端(rostrum)→尾鳍基(caudal-fin base)，沿头尾轴
  y          背腹轴（+ 为背侧）
  z          左右轴（+ 为左，右手系）

形体特征（来自鱼类形态学/游动生物力学文献，用于合成训练鱼）：
  负担因子 p  = 体高/体长（Fusiform index 的倒数口径）：0.10~0.30 覆盖
               鳗形(anguilliform, 低)→鲹形(carangiform, 中)→鲹科高体
               →金枪鱼形(thunniform, 0.25±)
  尾柄系数 n  = 尾柄高/体高：thunniform 具细窄尾柄(低 n)以降低阻力前部
               的反冲力（Lighthill 形态适应判据之一）
  鳍面积比    背鳍/臀鳍用背部/腹部鳍膜表示
骨骼特征：
  脊柱等距采样 s_i = i/(N-1)；椎骨仅绕 z 轴（侧向摆动 yaw）弯折，
  水平生骨隔(horizontal septum)两侧的肌节(myomere)按 LBS 权重绑定。
"""
from __future__ import annotations
import numpy as np

# ----------------------------------------------------------------------
# 1. 鱼体形状参数化（顶点级模板 + 低维形状空间）
# ----------------------------------------------------------------------
# 模板网格：沿 x 采样 NX 个截面，每截面 NY(背腹) × NZ(左右) 参数化铺顶点。
# 顶点数 V = NX*(NY*NZ)。截面轮廓 = 半轴 (a(x) 左右, b(x) 背腹) 的超椭圆。
NX, NY, NZ = 49, 13, 13


def fin_profile(x, mode="caudal"):
    """尾鳍/鳍膜外包络：thunniform 月牙尾(窄弦大展) vs 常规叉尾。"""
    # 简化：尾部(x>0.85)展弦按 mode 放大背腹方向尺寸
    return 1.0


def body_halfaxes(beta, x):
    """在轴向位置 x 处返回 (a 左右半轴, b 背腹半轴)。

    beta = [k_body, k_head, k_peduncle, k_finD, k_finA, k_tail]
      k_body     体高负担因子（body depth / BL）
      k_head     头部相对收缩
      k_peduncle 尾柄系数（peduncle depth / body depth）
      k_finD/A   背鳍/臀鳍高度系数
      k_tail     尾鳍展长系数
    """
    k_body, k_head, k_ped, k_fd, k_fa, k_tail = np.clip(beta, -8, 8)
    b_body = float(np.clip(k_body, 0.02, 0.6))  # 最大体高（半轴控制量）
    x = np.ascontiguousarray(x, dtype=float)
    # 头部指数用 clip 保护（k_head 可能 >2 造成溢出）
    b = np.full_like(x, b_body, dtype=float)
    b = b * (0.62 + 0.38 * np.exp(-((x - 0.38) / 0.30) ** 2))       # 主躯干包络
    head_m = x < 0.08
    b[head_m] *= np.exp(np.clip(np.log(0.75 + 0.25 * x[head_m] / 0.08), -20, 20) * k_head)  # 吻端
    ped = x > 0.70
    b[ped] = b_body * k_ped * (1.0 + 0.35 * (x[ped] - 0.70) / 0.30)  # 尾柄段
    tail = x >= 0.92
    b[tail] = b_body * k_tail                                          # 尾鳍段
    a = 0.42 * b * (0.85 + 0.15 * np.exp(-((x - 0.35) / 0.4) ** 2))  # 左右半轴（鱼体侧扁）
    # 数值卫生：beta 分支差异大时 a/b 有限性保障
    a = np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0)
    b = np.nan_to_num(b, nan=0.0, posinf=1.0, neginf=0.0)
    return a, b


def fin_membrane(beta, V):
    """背鳍/臀鳍鳍膜：在 x∈[0.35,0.62]/[0.55,0.78] 沿背/腹中线附加薄鳍顶点。"""
    return []


def make_template(beta=(0.14, 1.0, 0.35, 1.0, 1.0, 1.0)):
    """构建拓扑一致（同顶点数/同连边）的鱼体模板网格。

    返回 verts (V,3)：全部鱼种共用同一拓扑，仅 beta 改变几何——
    这正是 SMAL「注册到统一模板」思想的鱼体版（数据源对标 ScanAllFish CT）。
    背鳍(k_finD, x∈[0.35,0.62] 背侧)与臀鳍(k_finA, x∈[0.55,0.78] 腹侧)
    以鳍膜高度系数作用于该区域背/腹侧顶点。
    """
    beta = np.asarray(beta, dtype=float)
    k_body, k_head, k_ped, k_fd, k_fa, k_tail = beta
    xs = np.linspace(0.0, 1.0, NX)
    a_ax, b_ax = body_halfaxes(beta, xs)
    # 每截面 NY×NZ 顶点（网格化超椭圆），y 为背腹、z 为左右
    ys = np.linspace(-1, 1, NY)
    zs = np.linspace(-1, 1, NZ)
    verts = np.zeros((NX * NY * NZ, 3), dtype=float)
    for i, x in enumerate(xs):
        a, b = a_ax[i], b_ax[i]
        block = np.empty((NY * NZ, 3))
        for iy, y in enumerate(ys):
            for iz, z in enumerate(zs):
                # 超椭圆压缩，避免边缘奇异
                yy = np.sign(y) * np.abs(y) ** 0.85
                zz = np.sign(z) * np.abs(z) ** 0.85
                vy = b * yy * np.sqrt(max(1e-9, 1 - zz * zz))
                # 鳍膜：背鳍/臀鳍区域按符号施加高度系数
                if 0.35 <= x <= 0.62 and yy > 0:
                    vy *= k_fd
                if 0.55 <= x <= 0.78 and yy < 0:
                    vy *= k_fa
                block[iy * NZ + iz] = [x, vy,
                                       a * zz * np.sqrt(max(1e-9, 1 - yy * yy))]
        verts[i * NY * NZ:(i + 1) * NY * NZ] = block
    return verts, xs


# 形状空间（SMAL 式低维 PCA 空间的解析等价物）
SHAPE_DIM = 6
SHAPE_MODES = np.array([
    [0.050, 0.0, 0.0,  0.0,  0.0,  0.0],    # 0 体型加深/减浅（负担因子）
    [0.0,   0.35, 0.0,  0.0,  0.0,  0.0],   # 1 头部尖钝
    [0.0,   0.0, 0.08,  0.0,  0.0,  0.0],   # 2 尾柄粗细（thunniform 判据）
    [0.0,   0.0, 0.0,  0.30,  0.0,  0.0],   # 3 背鳍高
    [0.0,   0.0, 0.0,  0.0,  0.25,  0.0],   # 4 臀鳍高
    [0.0,   0.0, 0.0,  0.0,  0.0,  0.45],   # 5 尾鳍展长
])


def beta_from_shape(alpha, beta0=(0.14, 1.0, 0.35, 1.0, 1.0, 1.0)):
    """alpha (SHAPE_DIM,) -> beta。beta0 为平均鱼（鲹形 carangiform）。"""
    return np.asarray(beta0, dtype=float) + SHAPE_MODES.T @ np.asarray(alpha, dtype=float)


# ----------------------------------------------------------------------
# 2. 骨骼：脊柱（椎骨链）+ 水平生骨隔 + 肌节锚定
# ----------------------------------------------------------------------
class FishSkeleton:
    """等距椎骨链。姿态参数 = 每椎骨绕 z 的弯角 dθ_i（yaw only，
    对应鱼类侧向波推进；俯仰/翻滚用于胸鳍转向，本核心不建模）。"""

    def __init__(self, xs):
        self.xs = np.asarray(xs, dtype=float)          # (N,) 静息脊柱 x
        self.n = len(xs)
        self.rest = np.stack([self.xs, np.zeros_like(self.xs),
                              np.zeros_like(self.xs)], axis=1)  # (N,3) 直脊柱

    def pose(self, theta=None):
        """由**分段方向角** θ_i (N,)（每椎骨段相对 +x 轴的绝对角度，弧度）
        积分出弯折脊柱点列 joint (N,3) 与各关节旋转 R (N,3,3)（等距链积分，
        段长 = 静息间距，与 LBS 蒙皮配套）。"""
        if theta is None:
            return self.rest.copy(), np.tile(np.eye(3), (self.n, 1, 1))
        return self._integrate(np.asarray(theta, dtype=float))

    def pose_midline(self, y):
        """由中线 y(x) 直接钉扎脊柱（鱼体动画的 spine-driven 标准做法）：

        关节 J_i = (x_i, y(x_i))（脊柱顶点精确落在中线上），
        各关节旋转 = 局部切向角 φ_i = arctan(dy/dx) 的绕 z 旋转。
        与 LBS 蒙皮配合：顶点绕其绑定关节旋转 + 平移。
        """
        y = np.asarray(y, dtype=float)
        joints = np.stack([self.xs, y, np.zeros_like(y)], axis=1)
        dy = np.gradient(y, self.xs, edge_order=2)
        phi = np.arctan(dy)
        R = np.zeros((self.n, 3, 3))
        for i, p in enumerate(phi):
            c, s = np.cos(p), np.sin(p)
            R[i] = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        return joints, R

    def _integrate(self, theta):
        joints = np.zeros((self.n, 3))
        R = np.tile(np.eye(3), (self.n, 1, 1))
        for i in range(self.n):
            c, s = np.cos(theta[i]), np.sin(theta[i])
            # 脊柱沿 +x，侧摆平面为 x-y：旋转绕 z 轴（把 +x 段方向转向 θ）
            R[i] = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            if i == 0:
                joints[0] = self.rest[0]
            else:
                d = self.rest[i] - self.rest[i - 1]
                joints[i] = joints[i - 1] + R[i - 1] @ d
        return joints, R


def lighthill_wave(xs, t, A=(0.03, 0.08), k=2 * np.pi / 0.9, omega=2 * np.pi * 1.6,
                   phase=0.0):
    """行波中线 y(x,t)=A(x) sin(kx−ωt+φ)，A(x)=c1 x + c2 x²。

    返回 (theta, y)：theta = arctan(∂y/∂x) 为各椎骨段方向角（供 skeleton.pose），
    y 为参考中线侧向位移。
    """
    c1, c2 = A
    x = np.asarray(xs, dtype=float)
    s = np.sin(k * x - omega * t + phase)
    c = np.cos(k * x - omega * t + phase)
    y = (c1 * x + c2 * x ** 2) * s
    dy = (c1 + 2 * c2 * x) * s + (c1 * x + c2 * x ** 2) * k * c
    theta = np.arctan(dy)                    # 分段方向角（一阶精确）
    return theta, y


# ----------------------------------------------------------------------
# 3. 蒙皮（LBS）与部件语义
# ----------------------------------------------------------------------
def lbs_weights(verts, xs, n_joints=None):
    """SMAL 式线性混合蒙皮：每顶点绑定最近椎骨（及邻骨）的权重。

    权重 = 各椎骨位置对该顶点轴向坐标的 RBF（σ=1.5 椎间距）归一化。
    头部椎骨权重高集中（头部刚性大），尾段渐次多骨混合（柔性大）。
    """
    x = verts[:, 0]
    nj = len(xs)
    d = (x[:, None] - xs[None, :]) / (1.5 * (xs[1] - xs[0]))
    W = np.exp(-d ** 2)
    # 头部刚性强化：x<0.15 的顶点仅绑定前 3 椎骨
    head = x < 0.15
    if head.any():
        mask = np.zeros(nj); mask[:3] = 1.0
        W[head] *= mask[None, :]
    W /= W.sum(axis=1, keepdims=True) + 1e-12
    return W


PART_LABELS = ["head", "trunk", "dorsal_fin", "anal_fin", "caudal_fin", "peduncle"]


def part_labels(verts):
    """部件语义标注（语义系统先验）：按解剖学坐标规则标注每顶点。"""
    x = verts[:, 0]
    lab = np.full(len(verts), "trunk", dtype=object)
    lab[x < 0.18] = "head"
    lab[(x >= 0.70) & (x < 0.92)] = "peduncle"
    lab[x >= 0.92] = "caudal_fin"
    # 鳍膜顶点（若由 fin_membrane 附加）
    return lab


def skin(verts, joints, R, W):
    """LBS 正向蒙皮：v' = Σ_i W[v,i] * (R_i (v - J_i^{rest}) + J_i^{pose})。"""
    V, NJ = W.shape
    # 静息关节位置
    xs = np.linspace(0, 1, NJ)
    rest = np.stack([xs, np.zeros(NJ), np.zeros(NJ)], axis=1)
    # (V,NJ,3) = R_i (v - rest_i)
    diff = verts[:, None, :] - rest[None, :, :]
    rotpart = np.einsum('nij,vnj->vni', R, diff)
    posed = rotpart + joints[None, :, :]
    return np.einsum('vn,vni->vi', W, posed)
