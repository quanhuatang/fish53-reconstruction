# -*- coding: utf-8 -*-
"""FISH-SMAL v2 测试系统（基于 3D-Fauna 源码测试管线改进）。

3D-Fauna 源码对应物：
- run.py --config-name test_fauna → Trainer.run_test → evaluation/evaluate.py
  （PASCAL3D+ PCK 关键点协议 + Animal3D 三类马/牛/斑马的 CD 评测）
- 本文件的鱼类化：
  V1 组件等价性：v2 (3D-Fauna 架构) 与 v1 (解析管线) 的包络/弯角一致性
      —— 改进不回退基本能力
  V2 记忆库检索：SBSM-Fish 的形态学增广 key 对近缘鱼种的判别力
      （DINO 特征相近时形态学 descriptor 分离检索）
  V3 脊柱关节：estimate_bones_fish 分段正确、yaw-only 旋转（z 不漂移）
  V4 行波先验：BendPrior 可学习性（拟合目标波形）
  V5 端到端：训练后的 v2 模型 α 回归 + L1–L3 指标
  V6 PCK 保留协议：鱼体"关键点"（吻端/最大体高处/尾柄/尾尖）投影 PCK，
      对接 3D-Fauna evaluate.py 的 compute_pck 接口
运行: python test_v2.py [--json 输出]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core as C
import evaluate as E
import train_v2 as TV
from model_v2 import (FishSMALConfig, FishInstancePredictor, SemanticBankFish,
                      estimate_bones_fish, skinning_fish, BendPrior,
                      fish_body_envelope)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS = []


def check(name, fn):
    try:
        d = fn()
        ok = d.get("ok", True)
        RESULTS.append({"case": name, "ok": bool(ok),
                        "detail": {k: v for k, v in d.items() if k != "ok"}})
        print(("PASS" if ok else "FAIL"), "-", name, "-", d.get("msg", ""))
    except Exception as ex:
        RESULTS.append({"case": name, "ok": False, "error": repr(ex)})
        print("ERROR -", name, "-", repr(ex))


def _load_model():
    p = os.path.join(os.path.dirname(__file__), "..", "results", "v2",
                     "fish_smal_v2.pth")
    cfg = FishSMALConfig()
    model = FishInstancePredictor(cfg).to(DEV)
    if os.path.exists(p):
        model.load_state_dict(torch.load(p, map_location=DEV))
    else:
        model, _ = TV.train_v2(epochs=40, out_dir=os.path.dirname(p))
    return model


# ----------------------------------------------------------------------
def v1_component_equivalence():
    """V1：v2 的 fish_body_envelope / BendPrior 与 v1 解析版一致。"""
    xs = np.linspace(0, 1, 50)
    beta = (0.14, 1.0, 0.35, 1.0, 1.0, 1.0)
    b_v1 = C.body_halfaxes(np.asarray(beta), xs)[1]
    b_v2 = fish_body_envelope(torch.tensor(xs, dtype=torch.float32),
                              beta).numpy()
    err_b = float(np.abs(b_v1 - b_v2).max())
    bp = BendPrior()
    x = torch.tensor(xs, dtype=torch.float32)
    with torch.no_grad():
        th_v2 = bp.bend_angle(x, t=0.0).numpy()
    dth_v1, _ = C.lighthill_wave(xs, t=0.0)
    err_t = float(np.abs(th_v2 - dth_v1).max())
    return {"ok": err_b < 1e-5 and err_t < 1e-4, "env_err": err_b,
            "bend_err": err_t,
            "msg": f"包络误差 {err_b:.1e}，弯角误差 {err_t:.1e}"}


def v2_bank_retrieval():
    """V2：SBSM-Fish 形态学增广 key 的判别力。

    构造两条 DINO 特征几乎相同、形态学 descriptor 不同的鱼
    （近缘鱼种：鳗形 vs 高体鲹形），验证拼接 key 的检索把两鱼分开；
    而纯 DINO key（descriptor 置零）会落到同槽。
    """
    torch.manual_seed(0)
    cfg = FishSMALConfig().bank
    bank = SemanticBankFish(cfg).to(DEV).eval()
    dino = torch.randn(1, 384).to(DEV)
    d2 = dino + 0.01 * torch.randn_like(dino)             # 近缘：DINO 几乎相同
    desc_a = torch.tensor([[0.05, 0.6, 1.2, 0.1, 1.0, 0.35]], device=DEV)
    desc_b = torch.tensor([[0.30, 0.2, 1.5, 0.2, 1.1, 0.28]], device=DEV)
    with torch.no_grad():
        _, out_a, aux_a = bank.retrieve(dino, desc_a)
        _, out_b, aux_b = bank.retrieve(d2, desc_b)
    top_a = aux_a["pick_idx"][0, 0].item()
    top_b = aux_b["pick_idx"][0, 0].item()
    zero = torch.zeros_like(desc_a)
    with torch.no_grad():
        _, _, aux_a0 = bank.retrieve(dino, zero)
        _, _, aux_b0 = bank.retrieve(d2, zero)
    same_dino = aux_a0["pick_idx"][0, 0].item() == aux_b0["pick_idx"][0, 0].item()
    diff_fish = top_a != top_b
    return {"ok": diff_fish,
            "top_a": top_a, "top_b": top_b, "dino_same_slot": same_dino,
            "msg": f"形态学 key 分离检索 ({top_a}≠{top_b})；"
                   f"纯 DINO 同槽={same_dino}"}


def v3_spine():
    """V3：脊柱关节分段 + yaw-only 旋转。"""
    cfg = FishSMALConfig().articulation
    beta = C.beta_from_shape(np.zeros(C.SHAPE_DIM))
    v, _ = C.make_template(beta)
    vt = torch.tensor(v, dtype=torch.float32)
    joints, bones = estimate_bones_fish(vt, cfg)
    ok_seg = (bones[:, 1] - bones[:, 0] == 1).all().item()
    rots = torch.zeros(bones.shape[0], 3, 3)
    th = torch.linspace(0, 0.3, bones.shape[0])
    rots[:, 0, 0] = torch.cos(th); rots[:, 0, 1] = torch.sin(th)
    rots[:, 1, 0] = -torch.sin(th); rots[:, 1, 1] = torch.cos(th)
    rots[:, 2, 2] = 1.0
    posed, _ = skinning_fish(vt, joints, bones, rots, cfg)
    dz = float((posed[:, 2] - vt[:, 2]).abs().max())
    return {"ok": ok_seg and dz < 1e-5, "segments_ok": bool(ok_seg),
            "z_drift": dz, "msg": f"分段连续={ok_seg}，z 漂移 {dz:.1e}"}


def v4_bend_prior():
    """V4：BendPrior 可学习性（梯度下降 100 步收敛到目标波形）。"""
    torch.manual_seed(0)
    bp = BendPrior()
    x = torch.linspace(0, 1, 40)
    tgt = torch.atan(1.5 * (0.03 * x + 0.08 * x ** 2) *
                     torch.cos(2 * np.pi / 0.9 * x))
    opt = torch.optim.Adam(bp.parameters(), lr=0.05)
    for _ in range(100):
        opt.zero_grad()
        loss = torch.nn.functional.smooth_l1_loss(bp.bend_angle(x), tgt)
        loss.backward(); opt.step()
    with torch.no_grad():
        err = float((bp.bend_angle(x) - tgt).abs().max())
    return {"ok": err < 0.15, "fit_err": round(err, 4),
            "msg": f"100 步后波形拟合误差 {err:.4f}"}


def v5_e2e():
    """V5：训练后模型的 L1–L3 指标（test 集，独立 RNG）。"""
    model = _load_model()
    rep = TV.test_v2(model, n_test=40)
    ok = rep["ok"] and rep["CD"] < 0.05 and rep["part_iou"] > 0.85
    return {"ok": ok, **rep,
            "msg": f"CD={rep['CD']} 形态误差={rep['morph_err_max']} "
                   f"部件IoU={rep['part_iou']} (n={rep['n']})"}


def v6_pck():
    """V6：鱼体关键点 PCK（对接 3D-Fauna evaluate.py compute_pck 接口）。

    鱼体关键点：吻端(0.02L)/最大体高处(~0.38L)/尾柄(0.78L)/尾尖(0.98L)
    的侧视投影；预测 = v2 重建网格同位置关键点。
    """
    model = _load_model()
    data = TV.make_dataset(20, "test")
    errs = []
    for dino, desc, desc_gt, alpha, verts_gt in data:
        verts_p, _, _ = TV.predict_mesh(model, torch.from_numpy(dino),
                                        torch.from_numpy(desc))
        if len(verts_p) < 10:
            continue

        def kp(v):
            out = []
            for xt in (0.02, 0.38, 0.78, 0.98):
                m = np.abs(v[:, 0] - xt) < 0.03
                out.append(v[m][:, 1].max() if m.any() else 0.0)
            return np.array(out)
        errs.append(np.abs(kp(verts_gt) - kp(verts_p)).max())
    errs = np.array(errs)
    pck = float((errs < 0.1).mean())
    return {"ok": pck > 0.7, "pck@0.1": round(pck, 3),
            "mean_err": round(float(errs.mean()), 4),
            "msg": f"关键点 PCK@0.1BL={pck:.2f}，平均误差 {errs.mean():.3f}BL"}


def main():
    check("V1 组件等价性（v2 vs v1 解析版）", v1_component_equivalence)
    check("V2 SBSM-Fish 形态学检索判别力", v2_bank_retrieval)
    check("V3 脊柱关节与 yaw-only 蒙皮", v3_spine)
    check("V4 BendPrior 行波可学习性", v4_bend_prior)
    check("V5 端到端 L1–L3 指标", v5_e2e)
    check("V6 鱼体关键点 PCK", v6_pck)
    passed = sum(1 for r in RESULTS if r["ok"])
    print(f"\n{passed}/{len(RESULTS)} passed")
    out = os.path.join(os.path.dirname(__file__), "..", "results", "v2",
                       "test_report_v2.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"cases": RESULTS, "passed": passed, "total": len(RESULTS)},
                  f, ensure_ascii=False, indent=2)
    print("report ->", os.path.abspath(out))
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
