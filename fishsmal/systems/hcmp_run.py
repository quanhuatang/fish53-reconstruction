# -*- coding: utf-8 -*-
"""横向对比试验统一分析脚本（FISH-53，LOPO 53 折汇总统计）。

数据源（全部由确定性训练/评估代码实际产出，本脚本不训练、只统计）：
  - results/real/b0_persample.json                B0 均值形状逐样本指标
  - results/real/train_real_report.json           v3 基线族（B1/B2/B3，含 _per_sample_CD）
  - results/real_v4/train_real_v4_report.json     v4/v5/v6/v7 逐样本 CD 与包络分量
  - results/real_v8/train_real_v8_report.json     v8.0 两段式合成路线
  - results/real_v83/train_real_v83_report.json   v8.3 混合增强系列
  - results/real_v9/train_real_v9_report.json     v9 轮廓校准/全特征系列
  - results/real_v4/final_stats.json              清洁子集与 v3 族对比检验

统计口径：
  CD / F@0.05 / ry_RMSE / rz_RMSE = 53 折 LOPO 逐样本均值；
  主方法（V7）对其余各方法的配对 Wilcoxon 符号秩检验（双侧，精确/正态近似由样本量决定）；
  效应量 = 成对差的中位数与 V7 相对降幅；多重性 = 主指标族 {ry, rz, CD} Holm 逐步校正。
输出：results/hcmp/horizontal_compare.json（全量数字 + Holm 校正 + 运行元数据）。

运行: python hcmp_run.py [--out ../../results/hcmp]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

SOURCES = {
    "b0": "results/real/b0_persample.json",
    "v3": "results/real/train_real_report.json",
    "v4": "results/real_v4/train_real_v4_report.json",
    "v8": "results/real_v8/train_real_v8_report.json",
    "v83": "results/real_v83/train_real_v83_report.json",
    "v9": "results/real_v9/train_real_v9_report.json",
    "v10": "results/real_v10/train_real_v10_report.json",
    "final": "results/real_v4/final_stats.json",
}


def load_all():
    data = {}
    for k, rel in SOURCES.items():
        p = ROOT / rel
        data[k] = json.loads(p.read_text(encoding="utf-8"))
    return data


# ---------------------------------------------------------------- 方法池构建
def build_method_pool(data):
    """统一抽取各方法的逐样本指标 → {name: {CD,ry,rz,...} 或 CD-only}。"""
    pool = {}

    b0 = data["b0"]
    pool["B0 均值形状"] = {
        "CD": b0["CD"], "F": b0["F"], "morph": b0["morph"],
        "ry": b0["ry"], "rz": b0["rz"],
    }

    v3s = data["v3"]["summary"]
    v3cd = v3s.get("_per_sample_CD", {})
    for m, cd in v3cd.items():
        if m == "B0_mean":          # B0 已由 b0_persample.json 提供（含分量指标）
            continue
        short = (m.replace("B1_knn@", "B1 kNN ")
                   .replace("B2_ridge@", "B2 岭回归 ")
                   .replace("B3_mlp@", "B3 MLP ")
                   .replace("fs1_contour", "FS1")
                   .replace("fs2_geometry", "FS2")
                   .replace("fs3_color", "FS3"))
        pool[short] = {"CD": cd}

    v4s = data["v4"]["summary"]
    v4cd = v4s.get("_per_sample_CD", {})
    v4m = v4s.get("_per_sample_metrics", {})      # v4/v6 族（morph/ry/rz）
    v5m = v4s.get("_per_sample_metrics_v5", {})   # v5/v7 族（morph/ry/rz）
    # v5 段
    for m, cd in v4cd.items():
        if m in v5m:
            pool[m2name(m)] = {"CD": cd, "ry": v5m[m]["ry"], "rz": v5m[m]["rz"],
                               **({"morph": v5m[m]["morph"]} if "morph" in v5m[m] else {})}
    # v4 解析族：仅逐样本 CD；分量指标取报告 summary 标量（无逐样本值→不做配对检验）
    for m in ("V4_analytic", "V4_geom+ridge", "V4_geom_color+ridge", "V4_geom+mlp"):
        if m in v4cd and m in v4s:
            pool[m2name(m)] = {
                "CD": v4cd[m],
                "ry_mean_only": v4s[m].get("ry_RMSE"),
                "rz_mean_only": v4s[m].get("rz_RMSE"),
                "morph_mean_only": v4s[m].get("morph_max"),
            }
    # v4/v6 段（per-sample metrics 字典 _per_sample_metrics）
    for m, mm in v4m.items():
        if m in v4cd:
            pool[m2name(m)] = {"CD": v4cd[m], "ry": mm["ry"], "rz": mm["rz"],
                               **({"morph": mm["morph"]} if "morph" in mm else {})}

    for tag, key in (("v8", "v8"), ("v83", "v83")):
        s = data[tag]["summary"]
        cd = s.get("_per_sample_CD", {})
        mm = s.get("_per_sample_metrics", {})
        for m, c in cd.items():
            name = m2name(m)
            if m in mm:
                pool[name] = {"CD": c, "ry": mm[m]["ry"], "rz": mm[m]["rz"],
                              **({"morph": mm[m]["morph"]} if "morph" in mm[m] else {})}
            else:
                pool[name] = {"CD": c}

    if "v9" in data:                                   # v9 轮廓校准/全特征系列
        s = data["v9"]["summary"]
        for m, mm in s.get("_per_sample_metrics", {}).items():
            cd = s["_per_sample_CD"][m]
            pool[m2name(m)] = {"CD": cd, "ry": mm["ry"], "rz": mm["rz"],
                               **({"morph": mm["morph"]} if "morph" in mm else {})}
    if "v10" in data:                                  # v10 置信收缩系列
        s = data["v10"]["summary"]
        for m, mm in s.get("_per_sample_metrics", {}).items():
            cd = s["_per_sample_CD"][m]
            pool[m2name(m)] = {"CD": cd, "ry": mm["ry"], "rz": mm["rz"],
                               **({"morph": mm["morph"]} if "morph" in mm else {})}
    return pool


def m2name(m):
    """报告内部方法名 → 横向对比统一名称。"""
    mapping = {
        "V4_analytic": "V4 解析（椭圆律）",
        "V4_geom+ridge": "V4 解析+几何残差",
        "V4_geom_color+ridge": "V4 解析+几何+颜色残差",
        "V4_geom+mlp": "V4 解析+MLP",
        "V5_scal_only+ridge": "V5 仅几何标量+ridge",
        "V5_color_scal+ridge": "V5 颜色+几何+ridge",
        "V5_color_scal+pls": "V5 颜色+几何+PLS",
        "V5_color_scal_shade+ridge": "V5 颜色+几何+shading+ridge",
        "V5_color_scal_shade+pls": "V7 主方法（颜色+shading+PLS）",
        "V5_color_scal_shade_sym+ridge": "V5 对称化shading+ridge",
        "V5_color_scal_shade_sym+pls": "V5 对称化shading+PLS",
        "V6_pcwise_color+ridge": "V6 逐分量+颜色+ridge",
        "V6_pcwise_color_shade+ridge": "V6 逐分量+颜色+shading",
        "B0_mean": "B0 均值形状(v8口径)",
        "V7_pls": "V7 复跑(v8报告内)",
        "V8_two_stage": "V8.0 两段式合成",
        "V8_F_only": "V8.0 纯合成前馈F",
        "V8_G_only": "V8.0 纯域校正G",
        "V83_mix_pls": "V8.3 混合增强+PLS",
        "V83_mix_ridge": "V8.3 混合增强+ridge",
        "V83_mix_pls_synreal": "V8.3 纯合成+PLS",
        "V83_weighted_pls": "V8.3 加权混合+PLS",
        "V9a_calib": "V9a 轮廓逐站位校准",
        "V9a_calib_beta": "V9a 校准+椭圆律rz",
        "V9b_calib+pls": "V9b 校准+PLS残差",
        "V9c_full_pls": "V9c 全特征PLS",
        "V9c_full_pls_sym": "V9c 全特征PLS(对称)",
        "V9f_knn": "V9f 轮廓+幅度kNN",
        "V7_ref": "V7 复跑(v10报告)",
        "V10a_shrink": "V10 主方法（PLS+置信收缩）",
        "V10b_ens": "V10b V7×校准集成",
        "V10c_stcolor": "V10c 逐站位颜色PLS",
    }
    return mapping.get(m, m)


# ---------------------------------------------------------------- 统计
def wilcoxon_paired(x, y):
    """配对 Wilcoxon（双侧）。全零差返回 None。"""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0]
    if len(d) < 3:
        return None
    try:
        res = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided",
                             mode="auto")
        return float(res.pvalue)
    except ValueError:
        return None


def morph_max_mean(morph):
    """per-sample morph 为 [depth, ped, tail] 三元组 → 逐样本最大值再平均（报告口径）。"""
    arr = np.asarray(morph, dtype=float)
    if arr.ndim == 2:           # 53×3
        return float(np.mean(arr.max(axis=1)))
    return float(np.mean(arr))  # 53 标量


def holm(pvals):
    """Holm 逐步校正，返回 {name: adj_p}。"""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        a = min(1.0, (m - i) * p)
        running = max(running, a)
        adj[k] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "hcmp"))
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_all()
    pool = build_method_pool(data)

    MAIN = "V10 主方法（PLS+置信收缩）"
    main_m = pool[MAIN]
    n = len(main_m["CD"])

    # ---- 表1：全方法横向对比
    rows = []
    for name, met in pool.items():
        is_main = (name == MAIN)
        ry_list = met.get("ry")
        rz_list = met.get("rz")
        row = {
            "method": name,
            "n": len(met["CD"]),
            "CD": round(float(np.mean(met["CD"])), 5),
            "F@0.05": round(float(np.mean(met["F"])), 4) if "F" in met else None,
            "morph_max": (round(morph_max_mean(met["morph"]), 5) if "morph" in met
                          else met.get("morph_mean_only")),
            "ry_RMSE": (round(float(np.mean(ry_list)), 5) if ry_list is not None
                        else met.get("ry_mean_only")),
            "rz_RMSE": (round(float(np.mean(rz_list)), 5) if rz_list is not None
                        else met.get("rz_mean_only")),
            "per_sample_envelope": ry_list is not None,
            "is_main": is_main,
        }
        if not is_main and len(met["CD"]) == n:
            # CD 对比检验（同量纲方法）
            d = np.asarray(main_m["CD"]) - np.asarray(met["CD"])
            row["CD_p_vs_main"] = wilcoxon_paired(main_m["CD"], met["CD"])
            row["CD_delta_median"] = round(float(np.median(d)), 5)
            for k in ("ry", "rz"):
                if k in met and k in main_m:
                    row[f"{k}_p_vs_main"] = wilcoxon_paired(main_m[k], met[k])
                    row[f"{k}_delta_median"] = round(
                        float(np.median(np.asarray(main_m[k]) - np.asarray(met[k]))), 5)
        rows.append(row)

    # 排序：CD 升序
    rows.sort(key=lambda r: (r["CD"], r["method"]))

    # ---- 主方法 vs B0 的三指标族 + Holm
    b0 = pool["B0 均值形状"]
    fam = {}
    for k in ("ry", "rz", "CD"):
        fam[k] = {
            "main": round(float(np.mean(main_m[k])), 5),
            "b0": round(float(np.mean(b0[k])), 5),
            "rel_impr_pct": round(
                100 * (np.mean(b0[k]) - np.mean(main_m[k])) / np.mean(b0[k]), 2),
            "p": wilcoxon_paired(main_m[k], b0[k]),
        }
    fam_adj = holm({k: v["p"] for k, v in fam.items() if v["p"] is not None})
    for k, v in fam.items():
        v["p_holm"] = fam_adj.get(k)

    # ---- 清洁子集（直接引用 final_stats，含其口径说明）
    final = data["final"]
    clean = {
        "n": final["clean_n"],
        "drop_shadow": final.get("drop_shadow", final.get("drop_unrefined", [])),
        "drop_orient": final["drop_orient"],
        "all": final["all"],
        "clean": final["clean"],
    }

    report = {
        "meta": {
            "task": "FISH-53 单图三维重建 全方法横向对比（LOPO 53 折统一口径）",
            "date": dt.datetime.now().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "main_method": MAIN,
            "protocol": "留一配对（LOPO）53 折；配对 Wilcoxon 双侧；Holm 逐步校正",
            "data_sources": SOURCES,
            "note": "所有逐样本指标均取自确定性训练/评估代码的历史产出 JSON；"
                    "本脚本仅做统一汇总与统计检验，不引入新的随机性。",
        },
        "n_samples": n,
        "table_all_methods": rows,
        "main_vs_b0": fam,
        "clean_subset": clean,
    }

    out = outdir / "horizontal_compare.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"methods compared: {len(rows)}  (n={n})")
    print(f"report -> {out}")

    # 摘要打印
    print("\n[主方法 vs B0 三指标族]")
    for k, v in fam.items():
        print(f"  {k}: {v['main']} vs {v['b0']}  ({v['rel_impr_pct']:+.1f}%)"
              f"  p={v['p']:.4g}  Holm p={v['p_holm']:.4g}")
    print("\n[CD 最优前 8]")
    for r in rows[:8]:
        print(f"  {r['CD']:.5f}  {r['method']}"
              + ("  <-- 主方法" if r["is_main"] else ""))
    print("\n[主方法 vs 其余（配对 Wilcoxon，CD 口径显著者）]")
    for r in rows:
        p = r.get("CD_p_vs_main")
        if p is not None and p < 0.05 and not r["is_main"]:
            print(f"  vs {r['method']}: p={p:.2e} (main CD {'<' if r['CD_delta_median']<0 else '>'} 对方中位差 {r['CD_delta_median']:+.5f})")


if __name__ == "__main__":
    main()
