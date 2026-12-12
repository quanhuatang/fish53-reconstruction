# -*- coding: utf-8 -*-
"""v1.0（github-repo/results，旧 mask）vs v1.1（results，检测版 mask）
关键指标对照表 → results/v10_v11_compare.md

用法：python scripts/compare_v10_v11.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'github-repo' / 'results'
NEW = ROOT / 'results'


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def fmt(x, nd=4):
    return f'{x:.{nd}f}' if isinstance(x, (int, float)) else str(x)


def main():
    rows = []  # (section, name, old_val, new_val, unit)

    # v3 基线族
    o3 = load(OLD / 'real/train_real_report.json')['summary']
    n3 = load(NEW / 'real/train_real_report.json')['summary']
    for m in [k for k in o3 if not k.startswith('_')]:
        rows.append(('v3 基线', m,
                     f"CD {fmt(o3[m]['CD'])} F {fmt(o3[m]['F@0.05'], 3)}",
                     f"CD {fmt(n3[m]['CD'])} F {fmt(n3[m]['F@0.05'], 3)}"))

    # v4-v7 族（含主方法）
    o4 = load(OLD / 'real_v4/train_real_v4_report.json')['summary']
    n4 = load(NEW / 'real_v4/train_real_v4_report.json')['summary']
    for key in o4:
        if not key.startswith('_per_sample_CD'):
            continue
        fam = key.replace('_per_sample_CD', '') or '(v4族)'
        for m in o4[key]:
            ov = o4[key][m]
            nv = n4[key][m]
            rows.append((f'v4 报告 {fam}', m,
                         f'CD {sum(ov)/len(ov):.4f}', f'CD {sum(nv)/len(nv):.4f}'))

    # v8 / v8.3（各轮报告文件名不同：v8 → *_v8_*.json，v8.3 → *_v83_*.json）
    for sec, name, rep in (('real_v8', 'v8', 'train_real_v8_report.json'),
                           ('real_v83', 'v8.3', 'train_real_v83_report.json')):
        op = OLD / sec / rep
        np_ = NEW / sec / rep
        if op.exists() and np_.exists():
            o = load(op)['summary']
            n = load(np_)['summary']
            for m in o:
                if isinstance(o[m], dict) and 'CD' in o[m]:
                    rows.append((name, m,
                                 f"CD {fmt(o[m]['CD'])}", f"CD {fmt(n[m]['CD'])}"))
                elif isinstance(o[m], (int, float)):
                    rows.append((name, m, fmt(o[m]), fmt(n[m])))

    # final_stats
    of = load(OLD / 'real_v4/final_stats.json')
    nf = load(NEW / 'real_v4/final_stats.json')
    for sec in ('all', 'clean'):
        for k in ('CD', 'ry', 'rz', 'morph'):
            rows.append((f'final_stats {sec} n={of["n"] if sec=="all" else of["clean_n"]}'
                         f'→{nf["clean_n"] if sec=="clean" else nf["n"]}',
                         f'{k}: v4/b0/p',
                         f'{of[sec][k]["v4"]:.4f}/{of[sec][k]["b0"]:.4f}/{of[sec][k]["p"]:.4f}',
                         f'{nf[sec][k]["v4"]:.4f}/{nf[sec][k]["b0"]:.4f}/{nf[sec][k]["p"]:.4f}'))

    # hcmp（主方法排名 + 对 B0 的主指标族检验）
    oh = load(OLD / 'hcmp/horizontal_compare.json')
    nh = load(NEW / 'hcmp/horizontal_compare.json')


    def main_row(h):
        t = next(r for r in h['table_all_methods'] if r.get('is_main'))
        return t['method'], t['CD'], t['ry_RMSE'], t['rz_RMSE']


    om, ocd, ory, orz = main_row(oh)
    nm, ncd, nry, nrz = main_row(nh)
    rows.append(('hcmp', f'主方法 CD（{om}）', f'{ocd:.4f}', f'{ncd:.4f}'))
    rows.append(('hcmp', f'主方法 ry/rz', f'{ory:.4f}/{orz:.4f}', f'{nry:.4f}/{nrz:.4f}'))
    for k in ('ry', 'rz', 'CD'):
        rows.append(('hcmp', f'main_vs_b0 {k} p（Wilcoxon/Holm）',
                     f"{oh['main_vs_b0'][k]['p']:.4f}/{oh['main_vs_b0'][k]['p_holm']:.4f}",
                     f"{nh['main_vs_b0'][k]['p']:.4f}/{nh['main_vs_b0'][k]['p_holm']:.4f}"))
    rows.append(('hcmp', '生成时间',
                 str(oh.get('meta', {}).get('date', ''))[:19],
                 str(nh.get('meta', {}).get('date', ''))[:19]))

    out = ['# v1.0（传统 mask）vs v1.1（检测版 mask）关键指标对照\n',
           '| 组 | 方法/指标 | v1.0 | v1.1 |', '|---|---|---|---|']
    for sec, name, o, n in rows:
        out.append(f'| {sec} | {name} | {o} | {n} |')
    dst = NEW / 'v10_v11_compare.md'
    dst.write_text('\n'.join(out), encoding='utf-8')
    print(f'saved -> {dst} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
