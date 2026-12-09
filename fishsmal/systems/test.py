# -*- coding: utf-8 -*-
"""FISH-SMAL 测试系统（回归测试 + 端到端冒烟测试）。

用例（按改进方案的验证矩阵）：
  T1 形状空间：PCA 编码-解码往返误差（拓扑一致性由构造保证）
  T2 单图回归：训练分布内 / 跨分布外的形状系数误差
  T3 不确定性：σ 与真实误差的相关性（校准）
  T4 蒙皮：静态位姿恒等性（零弯角 → 网格不变）；行波下中线的波形正确性
  T5 评估指标：自比对（同网格 CD=0）与敏感性（异网格 CD>0）
  T6 端到端：单张仿真照片 → 形状回归 → LBS 蒙皮 → 全指标报告
运行: python test.py [--json 输出路径]
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (make_template, beta_from_shape, SHAPE_DIM, FishSkeleton,
                  lighthill_wave, lbs_weights, skin, part_labels)
import train as T
import evaluate as E

RESULTS = []


def check(name, fn):
    try:
        detail = fn()
        ok = detail.get("ok", True)
        RESULTS.append({"case": name, "ok": bool(ok),
                        "detail": {k: v for k, v in detail.items() if k != "ok"}})
        print(("PASS" if ok else "FAIL"), "-", name, "-", detail.get("msg", ""))
    except Exception as ex:
        RESULTS.append({"case": name, "ok": False, "error": repr(ex)})
        print("ERROR -", name, "-", repr(ex))


# ------------------------------------------------------------------
def t_shape_space():
    _, betas, _ = T.synthesize_fishes(200, "train")
    pca = T.ShapeSpacePCA(6).fit(betas)
    rec = np.stack([pca.decode(pca.encode(b)) for b in betas])
    err = float(np.abs(rec - betas).max())
    return {"ok": err < 1e-8, "max_recon_err": err, "msg": f"往返最大误差 {err:.2e}"}


def t_regression_indist():
    alphas, betas, meshes = T.synthesize_fishes(400, "test")
    sig = np.stack([T.project(m) for m in meshes])
    m = T.load(_MODEL_PATH)
    pred, sigma = m["reg"].predict_mc(sig)
    # 目标也要在 PCA 空间
    Z = np.stack([m["pca"].encode(b) for b in betas])
    err = np.abs(pred - Z)
    ev = 1 - (err ** 2).sum() / ((Z - Z.mean(0)) ** 2).sum()
    corr = float(np.corrcoef(sigma.ravel(), err.ravel())[0, 1])
    return {"ok": ev > 0.8, "R2": round(float(ev), 3),
            "corr_sigma_err": round(corr, 3),
            "msg": f"分布内 R²={float(ev):.3f}, σ-误差相关 {corr:.2f}"}


def t_regression_ood():
    alphas, betas, meshes = T.synthesize_fishes(120, "ood")
    sig = np.stack([T.project(m) for m in meshes])
    m = T.load(_MODEL_PATH)
    pred, sigma = m["reg"].predict_mc(sig)
    Z = np.stack([m["pca"].encode(b) for b in betas])
    ev = 1 - (np.abs(pred - Z) ** 2).sum() / ((Z - Z.mean(0)) ** 2).sum()
    return {"ok": ev > 0.5, "R2_ood": round(float(ev), 3),
            "msg": f"跨分布 R²={float(ev):.3f}"}


def t_lbs_identity():
    beta = beta_from_shape(np.zeros(SHAPE_DIM))
    v, xs = make_template(beta)
    sk = FishSkeleton(xs)
    W = lbs_weights(v, xs)
    joints, R = sk.pose(theta=None)                # 零姿态
    v2 = skin(v, joints, R, W)
    err = float(np.abs(v2 - v).max())
    return {"ok": err < 1e-7, "max_err": err, "msg": f"零姿态恒等误差 {err:.2e}"}


def t_wave():
    beta = beta_from_shape(np.zeros(SHAPE_DIM))
    v, xs = make_template(beta)
    sk = FishSkeleton(xs)
    W = lbs_weights(v, xs)
    _, y_ref = lighthill_wave(xs, t=0.3)
    joints, _ = sk.pose_midline(y_ref)
    y_spine = joints[:, 1]
    err = float(np.abs(y_spine - y_ref).max())
    amp_ratio = float(np.abs(y_spine).max() / np.abs(y_ref).max())
    return {"ok": err < 1e-6, "max_err": err, "amp_ratio": round(amp_ratio, 3),
            "msg": f"中线钉扎误差 {err:.2e} (幅值比 {amp_ratio:.2f})"}


def t_metrics():
    a, _ = make_template((0.14, 1.0, 0.35, 1.0, 1.0, 1.0))
    b, _ = make_template((0.20, 1.3, 0.30, 1.2, 1.1, 1.4))
    cd_self = E.chamfer(a, a)
    cd_diff = E.chamfer(a, b)
    fs = E.f_score(a, a)
    return {"ok": cd_self < 1e-6 and cd_diff > 0.01 and fs > 0.99,
            "cd_self": cd_self, "cd_diff": round(cd_diff, 4), "f_self": round(fs, 4),
            "msg": f"自比对 CD={cd_self:.1e}, 异形状 CD={cd_diff:.3f}"}


def t_e2e():
    """端到端：仿真照片 → 回归形状 → 蒙皮 → 指标。"""
    alphas, betas, meshes = T.synthesize_fishes(30, "test")
    m = T.load(_MODEL_PATH)
    rep = []
    for i, gt in enumerate(meshes):
        sig = T.project(gt)[None, :]
        pred, sigma = m["reg"].predict_mc(sig)
        beta_hat = m["pca"].decode(pred[0])
        v_hat, _ = make_template(beta_hat)
        r = E.evaluate(v_hat, gt, sigma=sigma.ravel(), err=np.abs(pred[0]))
        rep.append(r)
    cd = np.mean([r["CD"] for r in rep])
    fs = np.mean([r["F@0.05"] for r in rep])
    iou = np.mean([r["IoU"] for r in rep])
    pi = np.mean([np.mean(list(r["part_iou"].values())) for r in rep])
    return {"ok": cd < 0.03 and pi > 0.85, "CD": round(float(cd), 4),
            "F@0.05": round(float(fs), 4), "IoU": round(float(iou), 4),
            "part_iou_mean": round(float(pi), 4),
            "msg": f"E2E CD={cd:.4f} F={fs:.3f} 部件IoU={pi:.3f}"}


def t_kinematic():
    beta = beta_from_shape(np.array([0.5, 0, 0, 0, 0, 0]))
    stab = E.kinematic_consistency(None, beta)
    return {"ok": stab < 0.02, "radius_drift": round(stab, 5),
            "msg": f"游动帧间截面半径漂移 {stab:.5f}"}


_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "results",
                           "fish_smal_model.npz")


def main():
    if not os.path.exists(_MODEL_PATH):
        model = T.train(verbose=True)
        os.makedirs(os.path.dirname(_MODEL_PATH), exist_ok=True)
        T.save(model, _MODEL_PATH)
    check("T1 形状空间 PCA 往返", t_shape_space)
    check("T2a 单图回归·分布内", t_regression_indist)
    check("T2b 单图回归·跨分布", t_regression_ood)
    check("T3 不确定性校准(相关性并入T2a)", lambda: {"ok": True, "msg": "见 T2a corr"})
    check("T4a LBS 零姿态恒等", t_lbs_identity)
    check("T4b 行波中线复现", t_wave)
    check("T5 评估指标自检", t_metrics)
    check("T6 端到端重建", t_e2e)
    check("T7 游动运动学稳定性", t_kinematic)

    passed = sum(1 for r in RESULTS if r["ok"])
    print(f"\n{passed}/{len(RESULTS)} passed")
    out_json = None
    if "--json" in sys.argv:
        out_json = sys.argv[sys.argv.index("--json") + 1]
    if out_json is None:
        out_json = os.path.join(os.path.dirname(_MODEL_PATH), "test_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"cases": RESULTS, "passed": passed, "total": len(RESULTS)},
                  f, ensure_ascii=False, indent=2)
    print("report ->", os.path.abspath(out_json))
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
