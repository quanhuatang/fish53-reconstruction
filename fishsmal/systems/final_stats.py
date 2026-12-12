# -*- coding: utf-8 -*-
"""主方法 vs 基线族的配对检验与清洁子集统计（final_stats.json 生成器）。

数据来源：
  results/real_v4/train_real_v4_report.json（v5/v7 族逐样本 CD 与分量指标）
  results/real/b0_persample.json（B0 均值基线逐样本指标）
  results/real/train_real_report.json（v3 基线族逐样本 CD）
  dataset/（定向翻转清单的规则化重算，见下）

输出：results/real_v4/final_stats.json

清洁子集的排除清单（口径，v1.1.1）：
  - v1.1.1 起 load_dataset 内置网格定向修复（orient_flip_flags：包络
    ry 曲线与留一种群均值反转相关更高 → 翻转；align_fish 截面规则在
    9/53 扫描网格上误判头尾，照片轮廓经 9/9 目视确认无误）。本脚本
    另审计修复后仍残留的网格-轮廓不一致（drop_orient，应为空）并在
    报告留档 orient_fixed 清单。
  - drop_shadow（阴影残留嫌疑）：mask 轮廓高宽比 aspect=2·ry_max/BL
    审计。数据集 README 口径：正常 0.2–0.35、含阴影传统版可达 0.7+；
    此处取 0.45 为嫌疑阈值，命中者需对照 previews/ 目检裁决。

运行：python final_stats.py [--root <项目根>（默认脚本位置上两级）]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = Path(__file__).resolve().parents[2]
MAIN = 'V5_color_scal_shade+pls'
MAIN_REPORT = 'results/real_v4/train_real_v4_report.json'   # 主方法逐样本来源
ASPECT_SUSPECT = 0.45


# ---------------------------------------------------------------- 定向重算
def mesh_head_decision(verts: np.ndarray) -> int:
    """网格侧头尾决策（与 train_real.align_fish 同规则）。

    返回 +1 表示「PCA 主轴正方向即头侧」，-1 表示需翻转。
    """
    vc = verts - verts.mean(axis=0)
    cov = vc.T @ vc / len(vc)
    w, Q = np.linalg.eigh(cov)
    Q = Q[:, ::-1]
    a = vc @ Q
    x0, x1 = a[:, 0].min(), a[:, 0].max()
    a = (a - [x0, 0, 0]) / (x1 - x0)
    m_f = (a[:, 0] > 0.2) & (a[:, 0] < 0.4)
    m_b = (a[:, 0] > 0.6) & (a[:, 0] < 0.8)
    r_f = np.sqrt(a[m_f, 1] ** 2 + a[m_f, 2] ** 2).max()
    r_b = np.sqrt(a[m_b, 1] ** 2 + a[m_b, 2] ** 2).max()
    return 1 if r_f >= r_b else -1


def mask_head_decision(mask: np.ndarray) -> tuple[int, float]:
    """照片 mask 侧头尾决策（与 train_real_v4.contour_to_envelope 同规则）。

    返回 (决策, aspect)；决策含义同上，aspect=2·ry_max/BL 供阴影审计。
    """
    m = mask > 0
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
    cov = pts.T @ pts / len(pts)
    w, Q = np.linalg.eigh(cov)
    Q = Q[:, ::-1]
    if Q[1, 1] > 0:
        Q[:, 1] = -Q[:, 1]
    p = pts @ Q
    n = 64
    a0, a1 = p[:, 0].min(), p[:, 0].max()
    L = max(1.0, a1 - a0)
    edges = np.linspace(a0, a1 + 1e-6, n + 1)
    order = np.argsort(p[:, 0])
    ps = p[order]
    ry = np.zeros(n)
    cuts = np.searchsorted(ps[:, 0], edges)
    for i in range(n):
        lo, hi = cuts[i], cuts[i + 1]
        if hi <= lo:
            ry[i] = ry[i - 1] if i else 0.0
            continue
        seg = ps[lo:hi, 1]
        ry[i] = (seg.max() - seg.min()) / 2.0 / L
    k = 5 // 2 * 2 + 1
    ry = np.convolve(ry, np.ones(k) / k, mode='same')
    seg_f = ry[int(0.2 * n):int(0.4 * n)].mean()
    seg_b = ry[int(0.6 * n):int(0.8 * n)].mean()
    return (1 if seg_f >= seg_b else -1), float(2 * ry.max())


def compute_drop_lists(dataset_dir: Path) -> tuple[list[str], list[str], dict, list[str]]:
    """重算定向不一致清单 + 阴影嫌疑审计（v1.1.1 口径）。

    v1.1.1 起 load_dataset 内置网格定向修复（orient_flip_flags 种群一致
    性规则，翻转 align_fish 误判头尾的网格）。此处审计修复后仍存在的
    网格-照片轮廓不一致（env ry 与 mask ry 曲线的反转相关更高），
    并返回 orient_fixed 修复清单供报告留档。"""
    import cv2
    from train_real import load_dataset

    manifest = json.loads((dataset_dir / 'manifest.json').read_text(encoding='utf-8'))
    mask_of = {r['sample_id']: dataset_dir / r['mask'] for r in manifest['samples']}
    drop_orient, aspects, orient_fixed = [], {}, []
    for s in load_dataset(dataset_dir):
        sid = s['sid']
        mask = cv2.imread(str(mask_of[sid]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            data = np.fromfile(str(mask_of[sid]), dtype=np.uint8)
            mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        _, aspect = mask_head_decision(mask)
        aspects[sid] = aspect
        ry_e = np.asarray(s['env'][0])
        ry_c = np.asarray(s['curves'][0])
        a = ry_e - ry_e.mean()
        b = ry_c - ry_c.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-12
        fwd = float(a @ b) / denom
        rev = float(a[::-1] @ b) / denom
        if rev > fwd:
            drop_orient.append(sid)
        if s.get('orient_fixed'):
            orient_fixed.append(sid)
    drop_shadow = [s for s, a in aspects.items() if a >= ASPECT_SUSPECT]
    return drop_orient, sorted(drop_shadow, key=lambda s: -aspects[s]), aspects, orient_fixed


# ---------------------------------------------------------------- 统计
def paired(x, y):
    """配对 Wilcoxon：返回 (mean_x, mean_y, p)。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    stat = wilcoxon(x, y)
    return float(x.mean()), float(y.mean()), float(stat.pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT))
    ap.add_argument('--dataset', default=None,
                    help='数据集目录（默认 <root>/dataset；验证旧报告时可另指）')
    ap.add_argument('--drop-orient', default=None,
                    help='（验证用）显式给定向翻转清单，跳过重算')
    ap.add_argument('--drop-shadow', default=None)
    ap.add_argument('-o', '--out', default=None)
    ap.add_argument('--main', default=None,
                    help='主方法名（默认 V5_color_scal_shade+pls）')
    ap.add_argument('--main-report', default=None,
                    help='主方法逐样本报告路径（相对 root，'
                         '默认 results/real_v4/train_real_v4_report.json）')
    ap.add_argument('--main-metrics-key', default=None,
                    help='报告内逐样本分量指标键（v4 报告为 '
                         '_per_sample_metrics_v5；v9 报告为 _per_sample_metrics）')
    args = ap.parse_args()
    root = Path(args.root)
    main = args.main or MAIN
    main_report = args.main_report or MAIN_REPORT
    metrics_key = args.main_metrics_key or (
        '_per_sample_metrics' if 'v9' in main_report or 'v10' in main_report
        else '_per_sample_metrics_v5')
    cd_key = ('_per_sample_CD' if 'v9' in main_report or 'v10' in main_report
              else '_per_sample_CD_v5')
    v4 = json.loads((root / main_report).read_text(encoding='utf-8'))
    b0 = json.loads((root / 'results/real/b0_persample.json')
                    .read_text(encoding='utf-8'))
    v3 = json.loads((root / 'results/real/train_real_report.json')
                    .read_text(encoding='utf-8'))

    dataset_dir = Path(args.dataset) if args.dataset else root / 'dataset'
    if args.drop_orient is not None:
        drop_orient = json.loads(args.drop_orient)
        drop_shadow = json.loads(args.drop_shadow or '[]')
        aspects = {}
        orient_fixed = []
    else:
        drop_orient, drop_shadow, aspects, orient_fixed = compute_drop_lists(dataset_dir)
        print(f'orient_fixed by load_dataset({len(orient_fixed)}): {orient_fixed}')
        print(f'drop_orient residual({len(drop_orient)}): {drop_orient}')
        print(f'drop_shadow suspects({len(drop_shadow)}, aspect>={ASPECT_SUSPECT}): '
              f'{[(s, round(aspects[s], 3)) for s in drop_shadow]}')

    manifest = json.loads((dataset_dir / 'manifest.json').read_text(encoding='utf-8'))
    sids = [r['sample_id'] for r in manifest['samples']]
    drop = set(drop_orient) | set(drop_shadow)
    clean_idx = [i for i, s in enumerate(sids) if s not in drop]
    print(f'clean subset n={len(clean_idx)}')

    ps = v4['summary'][metrics_key][main]
    cd = v4['summary'][cd_key][main]
    # b0 的 CD 口径：v3 报告 B0_mean 逐样本 CD（与 v4 同管线同顺序；
    # b0_persample.json 的 CD 为独立重算，存在 ~1e-6 浮点差，旧统计以 v3 报告为准）
    b0_cd = v3['summary']['_per_sample_CD']['B0_mean']
    # morph 口径：每样本 3 项体尺相对误差取最大（最差项），再对样本平均
    morph_v4 = np.max(np.asarray(ps['morph'], float), axis=1)
    morph_b0 = np.max(np.asarray(b0['morph'], float), axis=1)

    def block(idx):
        out = {}
        for key, ours, ref in (('CD', [cd[i] for i in idx], [b0_cd[i] for i in idx]),
                               ('ry', [ps['ry'][i] for i in idx], [b0['ry'][i] for i in idx]),
                               ('rz', [ps['rz'][i] for i in idx], [b0['rz'][i] for i in idx]),
                               ('morph', [morph_v4[i] for i in idx], [morph_b0[i] for i in idx])):
            m_ours, m_b0, p = paired(ours, ref)
            out[key] = {'v4': m_ours, 'b0': m_b0, 'p': p}
        return out

    vs_v3 = {}
    for name, cds in v3['summary']['_per_sample_CD'].items():
        if name == 'B0_mean':
            continue
        m_ours, m_v3, p = paired(cd, cds)
        vs_v3[name] = {'p': p, 'v4': m_ours, 'v3': m_v3}

    final = {
        'main_method': main,
        'main_report': main_report,
        'n': len(sids),
        'clean_n': len(clean_idx),
        'orient_fixed': orient_fixed if args.drop_orient is None else [],
        'drop_orient': drop_orient,
        'drop_shadow': drop_shadow,
        # v1.0 清单留档（阴影口径为传统二轮修复失败样本，不适用于检测版 mask）
        'drop_unrefined_v10': ['FISH35', 'FISH40', 'FISH43', 'FISH45', 'FISH46',
                               'FISH49', 'FISH52', 'FISH53', 'FISH54', 'FISH55',
                               'FISH57'],
        'all': block(range(len(sids))),
        'clean': block(clean_idx),
        'vs_v3_family': vs_v3,
    }
    out = Path(args.out) if args.out else root / 'results/real_v4/final_stats.json'
    out.write_text(json.dumps(final, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'saved -> {out}')


if __name__ == '__main__':
    main()
