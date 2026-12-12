# -*- coding: utf-8 -*-
"""B0 均值形状基线逐样本指标生成器 → results/real/b0_persample.json

B0 定义与 train_real.run_lopo 一致：每折用其余 52 个样本的包络均值
（LOO）作为预测。本脚本独立重算逐样本 CD/F/morph（eval_mesh 口径）
与 ry/rz（包络行 RMSE，env_rmse 口径），供 final_stats / hcmp / v9
的配对检验使用（v3 报告内 B0 CD 与本文件存在 ~1e-6 浮点差，正式
统计以 v3 报告为准）。

v1.1.1 起数据管线含网格定向修复（load_dataset），本脚本自动继承。

用法：python scripts/gen_b0_persample.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fishsmal' / 'systems'))

import numpy as np  # noqa: E402

from train_real import (CONFIG, load_dataset, pca_fit, pca_decode,  # noqa: E402
                        eval_mesh)
from train_real_v4 import env_rmse  # noqa: E402


def main():
    samples = load_dataset()
    envs = np.stack([s['env'].ravel() for s in samples])
    out = {'CD': [], 'F': [], 'morph': [], 'ry': [], 'rz': []}
    for i in range(len(samples)):
        tr = [j for j in range(len(samples)) if j != i]
        pca = pca_fit(envs[tr], CONFIG['pca_k'])
        b0_env = pca_decode(pca, np.zeros(CONFIG['pca_k'])).reshape(4, CONFIG['n_bins'])
        r = eval_mesh(b0_env.ravel(), samples[i]['gt'])
        r.update(env_rmse(b0_env, samples[i]['env']))
        for k in out:
            out[k].append([float(x) for x in r[k]] if k == 'morph' else float(r[k]))
        if (i + 1) % 10 == 0:
            print(f'  {i+1}/{len(samples)}')
    dst = ROOT / 'results' / 'real' / 'b0_persample.json'
    dst.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    print(f'saved -> {dst}')
    print(f"B0 mean CD={np.mean(out['CD']):.4f} ry={np.mean(out['ry']):.4f} "
          f"rz={np.mean(out['rz']):.4f}")


if __name__ == '__main__':
    main()
