# -*- coding: utf-8 -*-
"""FISH-SMAL 训练系统。

任务（对标 SMAL/SMPL 系的"形状空间学习 + 单图回归"两段式）：
  T1 形状空间学习：对 N 条"注册鱼"（同拓扑网格）做 PCA，得到低维形状基。
     真实系统的数据源 = ScanAllFish/oVert CT 扫描表面 + 标准鱼模板注册
     （本仿真用 core.make_template 合成注册集，拓扑天然一致）。
  T2 单图回归器：输入侧视轮廓（signature 特征），输出形状系数 α。
     真实系统骨干 = 冻结 2D 基础模型（DINOv3/SAM）+ 轻量回归头；
     本仿真用轮廓矩 + 线性/MLP 回归头，验证管线与不确定性输出。
  T3 不确定性：MC-Dropout 式多次前向的方差作为 σ_s（对标 03 方案的 M3 桥）。
"""
from __future__ import annotations
import json
import numpy as np

from core import (make_template, beta_from_shape, SHAPE_DIM, part_labels,
                  FishSkeleton, lighthill_wave, lbs_weights, skin, NX)

RNG = np.random.default_rng(20261125)


# ----------------------------------------------------------------------
# 数据生成：注册鱼集合（训练集/测试集同分布或跨分布均可）
# ----------------------------------------------------------------------
def synthesize_fishes(n, mode="train"):
    """合成 n 条注册鱼。返回 alphas (n,SHAPE_DIM), betas (n,6), meshes。"""
    if mode == "train":
        alphas = RNG.normal(0, 0.7, size=(n, SHAPE_DIM))
    else:  # 跨分布外推（跨物种泛化测试）
        alphas = RNG.normal(0, 1.2, size=(n, SHAPE_DIM))
    betas, meshes = [], []
    for a in alphas:
        b = beta_from_shape(a)
        v, xs = make_template(b)
        betas.append(b)
        meshes.append(v)
    return alphas, np.array(betas), meshes


def contour_signature(mesh, n_samples=64):
    """侧视轮廓特征（真实系统中由 2D 语义前端给出；此处从网格提取）。

    取每顶点 (x, y)，按 x 分箱取 |y| 最大值 → 上包络（近似侧视轮廓），
    输出归一化轮廓向量 + 形态学特征（最大体高/尾柄高/尾展等）。
    """
    x, y = mesh[:, 0], mesh[:, 1]
    bins = np.linspace(0, 1, n_samples + 1)
    env = np.zeros(n_samples)
    for i in range(n_samples):
        m = (x >= bins[i]) & (x < bins[i + 1])
        env[i] = np.abs(y[m]).max() if m.any() else 0.0
    env = env / (env.max() + 1e-12)
    morph = np.array([env.max(), env[int(0.75 * n_samples)], env[-1],
                      env.mean(), np.argmax(env) / n_samples])
    return np.concatenate([env, morph])


def project(mesh, jitter=0.002):
    """弱透视投影 + 轮廓噪声 → 仿真"单张照片"观测。返回 signature。"""
    m = mesh + RNG.normal(0, jitter, mesh.shape)
    return contour_signature(m)


# ----------------------------------------------------------------------
# T1 形状空间 PCA（真实系统中对 CT 注册网格做；此处对 beta 空间做）
# ----------------------------------------------------------------------
class ShapeSpacePCA:
    def __init__(self, k=4):
        self.k = k

    def fit(self, betas):
        self.mu = betas.mean(axis=0)
        X = betas - self.mu
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        self.V = Vt[: self.k]                     # (k,6)
        self.S = S[: self.k]
        return self

    def encode(self, beta):
        return (np.asarray(beta) - self.mu) @ self.V.T

    def decode(self, alpha):
        return self.mu + alpha @ self.V


# ----------------------------------------------------------------------
# T2 回归器：轮廓 → 形状系数（Adam 训练的 MLP + 异方差 NLL 方差头）
# ----------------------------------------------------------------------
class MCDropMLP:
    """MLP 回归头 + 显式异方差方差头（NLL 训练）。

    真实系统对应：冻结 2D 骨干特征 → 轻量回归头 + 不确定性头
    （M3 桥的 σ_s 有原理性来源：观测噪声越大的特征维度方差越大）。
    """

    def __init__(self, d_in, d_out, hidden=128, lr=1e-3, epochs=3000, seed=7):
        rs = np.random.default_rng(seed)
        self.d_out = d_out
        self.W1 = rs.normal(0, np.sqrt(2 / d_in), (d_in, hidden))
        self.W2 = rs.normal(0, np.sqrt(2 / hidden), (hidden, d_out))
        self.b1 = np.zeros(hidden)
        self.b2 = np.zeros(d_out)
        # 方差头参数：log σ² = Wv·H + bv（异方差）
        self.Wv = rs.normal(0, 0.01, (hidden, d_out))
        self.bv = np.zeros(d_out) - 2.0
        self.lr, self.epochs = lr, epochs

    @staticmethod
    def _relu(x):
        return np.maximum(0, x)

    def forward(self, X):
        H = self._relu(X @ self.W1 + self.b1)
        mu = H @ self.W2 + self.b2
        logvar = H @ self.Wv + self.bv
        return mu, logvar, H

    def fit(self, X, Y):
        """解耦两任务训练（防异方差 NLL 发散，β-NLL 的解耦变体）：
        ① mu 用 MSE 梯度（稳定）；② 方差头用 NLL 梯度、以 detach 的 var
        学习残差幅度（0.5-0.5·err²/var，logvar 夹紧 [-4,3]）。
        输入/输出内部标准化，推理时反变换。"""
        X, Y = np.atleast_2d(X), np.atleast_2d(Y)
        self.xm, self.xs_ = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys_ = Y.mean(0), Y.std(0) + 1e-8
        Xn = (X - self.xm) / self.xs_
        Yn = (Y - self.ym) / self.ys_

        params = [self.W1, self.b1, self.W2, self.b2, self.Wv, self.bv]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_, b2_, eps = 0.9, 0.999, 1e-8
        n = len(Xn)

        def adam_step(step, grads):
            for i, (P, G) in enumerate(zip(params, grads)):
                m[i] = b1_ * m[i] + (1 - b1_) * G
                v[i] = b2_ * v[i] + (1 - b2_) * G * G
                mh = m[i] / (1 - b1_ ** step)
                vh = v[i] / (1 - b2_ ** step)
                P -= self.lr * mh / (np.sqrt(vh) + eps)

        for step in range(1, self.epochs + 1):
            mu, logvar, H = self.forward(Xn)
            err = Yn - mu
            # --- mu 分支：MSE 梯度 ---
            dmu = (-2 * err) / n
            gW2 = H.T @ dmu
            gb2 = dmu.sum(0)
            # --- 方差分支：NLL 梯度（var 视为常数，仅更新 Wv/bv）---
            lv = np.clip(logvar, -4.0, 3.0)
            var = np.exp(lv)
            dlogvar = np.clip(0.5 - 0.5 * err ** 2 / var, -2.0, 2.0) / n
            gWv = H.T @ dlogvar
            gbv = dlogvar.sum(0)
            # 公共隐层：两个分支梯度之和（mu 路径不除 var，稳定）
            gH = dmu @ self.W2.T + dlogvar @ self.Wv.T
            gH[H <= 0] = 0
            gW1 = Xn.T @ gH
            gb1 = gH.sum(0)
            adam_step(step, [gW1, gb1, gW2, gb2, gWv, gbv])
        return self

    def predict_mc(self, X, n_mc=30):
        """返回 (均值 α̂, 逐维标准差 σ_s)。σ 即 M3 不确定性桥的输入。

        不确定性 = 异方差 NLL 方差 ⊕ 观测扰动敏感性（对输入加投影噪声
        的预测散布，模拟真实系统里光照/分割噪声的影响）。
        均值与方差均反变换回 PCA 系数的原量纲。"""
        X = np.atleast_2d(X)
        Xn = (X - self.xm) / self.xs_
        mu, logvar, _ = self.forward(Xn)
        mu = mu * self.ys_ + self.ym
        # 观测扰动敏感性：对输入加小噪声看预测散布
        rs = np.random.default_rng(11)
        outs = [self.forward(Xn + rs.normal(0, 0.01, Xn.shape))[0] for _ in range(n_mc)]
        outs = np.stack(outs) * self.ys_ + self.ym
        total_var = np.exp(np.clip(logvar, -4.0, 3.0)) * self.ys_ ** 2 + outs.var(axis=0)
        return mu, np.sqrt(total_var)


def train(n_train=800, pca_k=6, verbose=True):
    """完整训练流水线：注册集 → PCA 形状空间 → 轮廓回归器。"""
    alphas, betas, meshes = synthesize_fishes(n_train, "train")
    sig = np.stack([project(m) for m in meshes])

    pca = ShapeSpacePCA(pca_k).fit(betas)
    Z = np.stack([pca.encode(b) for b in betas])       # 回归目标 = PCA 系数

    reg = MCDropMLP(sig.shape[1], pca_k, hidden=128, lr=2e-3,
                    epochs=4000).fit(sig, Z)

    if verbose:
        pred, _ = reg.predict_mc(sig)
        rmse = float(np.sqrt(((pred - Z) ** 2).mean()))
        ev = 1 - ((pred - Z) ** 2).sum() / ((Z - Z.mean(0)) ** 2).sum()
        print(f"[train] 注册鱼 {n_train} 条 | PCA {pca_k} 维 "
              f"(能量占比 {float(pca.S[:pca_k].sum()/pca.S.sum()):.3f}) | "
              f"训练集 R²={float(ev):.3f} RMSE={rmse:.4f}")
    return {"pca": pca, "reg": reg, "train_rmse": rmse}


# ----------------------------------------------------------------------
# 保存/加载
# ----------------------------------------------------------------------
def save(model, path):
    pca, reg = model["pca"], model["reg"]
    np.savez(path, mu=pca.mu, V=pca.V, S=pca.S, W1=reg.W1, b1=reg.b1,
             W2=reg.W2, b2=reg.b2, Wv=reg.Wv, bv=reg.bv,
             xm=reg.xm, xs=reg.xs_, ym=reg.ym, ys=reg.ys_)


def load(path):
    d = np.load(path)
    pca = ShapeSpacePCA(k=len(d["V"]))
    pca.mu, pca.V, pca.S = d["mu"], d["V"], d["S"]
    reg = MCDropMLP(1, 1)
    reg.W1, reg.b1, reg.W2, reg.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
    reg.Wv, reg.bv = d["Wv"], d["bv"]
    reg.xm, reg.xs_ = d["xm"], d["xs"]
    reg.ym, reg.ys_ = d["ym"], d["ys"]
    return {"pca": pca, "reg": reg}


if __name__ == "__main__":
    import os
    model = train()
    out = os.path.join(os.path.dirname(__file__), "..", "results", "fish_smal_model.npz")
    save(model, out)
    print("saved ->", os.path.abspath(out))
