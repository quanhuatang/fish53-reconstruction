# -*- coding: utf-8 -*-
"""FISH-SMAL v2 训练系统（基于 3D-Fauna Trainer.py 架构改进）。

3D-Fauna 源码（third_party/3DAnimals/model/Trainer.py）的训练管线：
  get_data_loaders → AnimalModel.forward（重建损失：mask/rgb/dino_feat/sdf_reg
  + 对抗 mask_discriminator + arti_reg/deform_reg 正则）→ Accelerate 多卡
  → checkpoint 周期保存 → meters.MetricsTrace 指标追踪。

本文件的鱼类化改进：
1. 损失 = L_shape（形状系数回归）+ 0.2·L_bend（行波正则，
   对应 3D-Fauna arti_reg 的鱼类替代物）+ L_desc（descriptor 去噪，
   对应 dino_feat_im_loss 的语义监督位）
2. 记忆库 SBSM-Fish 的形态学增广检索参与前向（改进1）
3. 数据管线预留 Fauna Dataset 格式加载（image+mask+dino），
   仿真模式下用合成注册鱼对齐接口（DINO 特征 = 轮廓投影 + 噪声）
4. 验证/测试循环对接 evaluate.py 的 L1–L4 指标（3D-Fauna evaluate.py
   的 PCK 协议保留在 test_v2.py V6）
5. 双优化器组（3D-Fauna cfg_optim_base / cfg_optim_instance 的 lr 分组）
   + 检查点 + history 指标追踪（对应 MetricsTrace）

运行: python train_v2.py [--epochs N] [--out results/v2]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core as C
from model_v2 import (FishSMALConfig, FishInstancePredictor, SemanticBankFish,
                      estimate_bones_fish, skinning_fish, fish_body_envelope,
                      BendPrior)
import evaluate as E

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ======================================================================
# 数据：合成注册鱼（对齐 Fauna Dataset 的 (image, mask, dino) 三元组接口）
# ======================================================================
def make_dataset(n=800, mode="train", desc_noise=0.02):
    """合成注册鱼 → list[(dino_feat(384), fish_desc_noisy(6), desc_gt(6),
    alpha(6), verts)]。

    dino_feat 用真值轮廓的随机投影仿真（真实系统为冻结 DINO ViT-S/8）；
    fish_desc = 6 维形态学 descriptor（真实系统来自 M1 前端，仿真中加噪声
    模拟前端误差——desc_head 的去噪任务由此而来）。
    """
    rs = np.random.default_rng(20261125 if mode == "train" else 625)
    sig = 0.7 if mode == "train" else 1.0
    data = []
    for _ in range(n):
        alpha = rs.normal(0, sig, C.SHAPE_DIM)
        beta = C.beta_from_shape(alpha)
        verts, xs = C.make_template(beta)
        # 形态学 descriptor（L2 口径）
        desc = E.morphometrics(verts).astype(np.float32)      # (3,)
        desc_full = np.concatenate([desc, beta[:3]]).astype(np.float32)  # (6,)
        desc_noisy = desc_full + rs.normal(0, desc_noise, 6).astype(np.float32)
        # 仿真 DINO 特征：轮廓投影 + 噪声（维度 384）
        prof = verts[verts[:, 2] > 0.9 * np.abs(verts[:, 2]).max()]
        dino = np.zeros(384, dtype=np.float32)
        dino[:64] = np.interp(np.linspace(0, 1, 64), prof[:, 0], prof[:, 1] * 5)
        dino += rs.normal(0, 0.05, 384).astype(np.float32)
        data.append((dino, desc_noisy, desc_full, alpha.astype(np.float32), verts))
    return data


# ======================================================================
# 训练循环（对标 3D-Fauna Trainer：Adam 双 lr 组 + 指标追踪 + 检查点）
# ======================================================================
def train_v2(epochs=40, n_train=800, lr=1e-3, out_dir=None, log_every=5,
             batch_size=32):
    torch.manual_seed(0)
    cfg = FishSMALConfig()
    model = FishInstancePredictor(cfg).to(DEV)

    # 3D-Fauna 式双优化器组（base lr 大 / instance lr 小；
    # bank.desc_proj 属 bank 语义检索，articulation 行波参数入 inst 组）
    base_params = [p for n_, p in model.named_parameters()
                   if n_.startswith(("bank.", "shape.", "alpha_head"))]
    inst_params = [p for n_, p in model.named_parameters()
                   if n_.startswith(("bend_head", "desc_head", "articulation"))]
    opt = torch.optim.Adam([
        {"params": base_params, "lr": lr},
        {"params": inst_params, "lr": lr / 10}])

    data = make_dataset(n_train, "train")
    dino_all = torch.tensor(np.stack([d[0] for d in data]), device=DEV)
    desc_all = torch.tensor(np.stack([d[1] for d in data]), device=DEV)
    desc_gt_all = torch.tensor(np.stack([d[2] for d in data]), device=DEV)
    alpha_all = torch.tensor(np.stack([d[3] for d in data]), device=DEV)
    n = len(data)

    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=DEV)
        ep_loss = ep_shape = ep_bend = ep_desc = 0.0
        nb = 0
        for i0 in range(0, n, batch_size):
            idx = perm[i0:i0 + batch_size]
            dino_b, desc_b = dino_all[idx], desc_all[idx]
            desc_gt_b, alpha_b = desc_gt_all[idx], alpha_all[idx]
            alpha_pred, bend, _ = model(dino_b, desc_b)
            # L_shape：形状系数回归（真实系统由渲染重建损失承担）
            L_shape = F.smooth_l1_loss(alpha_pred, alpha_b)
            # L_bend：行波正则（3D-Fauna arti_reg 的鱼类替代物）
            xs_t = model.xs.to(DEV)
            # 累计角与行波弯角一致性（弯角头输出的是每骨增量）
            theta_pred = torch.cumsum(bend, dim=-1)
            theta_wave = model.articulation.bend_angle(xs_t)[None].expand_as(theta_pred)
            L_bend = F.smooth_l1_loss(theta_pred, theta_wave.detach())
            # L_desc：descriptor 去噪（对应 dino_feat_im_loss 语义监督位）
            desc_dn = model.desc_head(desc_b)
            L_desc = F.smooth_l1_loss(desc_dn, desc_gt_b)
            loss = L_shape + 0.2 * L_bend + 0.5 * L_desc
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.detach()); ep_shape += float(L_shape.detach())
            ep_bend += float(L_bend.detach()); ep_desc += float(L_desc.detach())
            nb += 1
        history.append({"epoch": ep, "loss": ep_loss / nb, "shape": ep_shape / nb,
                        "bend": ep_bend / nb, "desc": ep_desc / nb})
        if ep % log_every == 0 or ep == 1:
            print(f"[ep {ep:3d}] loss={ep_loss/nb:.4f} shape={ep_shape/nb:.4f} "
                  f"bend={ep_bend/nb:.4f} desc={ep_desc/nb:.4f} "
                  f"({time.time()-t0:.0f}s)")

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(out_dir, "fish_smal_v2.pth"))
        with open(os.path.join(out_dir, "train_history.json"), "w",
                  encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=1)
    return model, history


# ======================================================================
# 验证/测试（对接 evaluate.py 的 L1–L3；PCK 协议在 test_v2.py V6）
# ======================================================================
def predict_mesh(model, dino, desc):
    """单鱼推理：特征 → α → β → 模板网格（+ 弯角姿态可选）。"""
    with torch.no_grad():
        alpha, bend, _ = model(dino[None].to(DEV), desc[None].to(DEV))
        beta = C.beta_from_shape(alpha[0].cpu().numpy())
        verts, xs = C.make_template(beta)
    return verts, alpha[0].cpu().numpy(), bend[0].cpu().numpy()


def test_v2(model, n_test=60, out_json=None):
    """L1–L3 指标（CD + 形态学 + 部件 IoU）。"""
    data = make_dataset(n_test, "test")
    cds, mors, pis = [], [], []
    for dino, desc, desc_gt, alpha, verts_gt in data:
        verts_p, _, _ = predict_mesh(model, torch.from_numpy(dino),
                                     torch.from_numpy(desc))
        if len(verts_p) < 10:
            continue
        cds.append(E.chamfer(verts_p, verts_gt, n=1200))
        mors.append(np.abs(E.morphometrics(verts_p) - E.morphometrics(verts_gt)).max())
        pis.append(np.mean(list(E.part_ious(verts_p, verts_gt).values())))
    report = {
        "n": len(cds),
        "CD": round(float(np.mean(cds)), 4),
        "morph_err_max": round(float(np.mean(mors)), 4),
        "part_iou": round(float(np.mean(pis)), 4),
        "ok": len(cds) > 0.8 * n_test,
    }
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(__file__), "..", "results", "v2")
    model, hist = train_v2(epochs=args.epochs, out_dir=out)
    rep = test_v2(model, out_json=os.path.join(out, "test_report_v2.json"))
    print("test:", rep)
    print("saved ->", os.path.abspath(out))
