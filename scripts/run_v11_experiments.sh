#!/bin/bash
# v1.1 数据集（检测版 mask）全量实验重跑链
# v1.1.1：load_dataset 内置网格定向修复（9 例 align_fish 头尾误判翻转）
# 顺序：b0 基线 → v3 基线 → v4-v7 主方法 → v8 → v8.3 → v9 → hcmp 汇总
#       → final_stats → 信号探针 → 论文图
set -u
cd "$(dirname "$0")/../fishsmal/systems"
R="$(cd "$(dirname "$0")/../results" && pwd)"
STATUS=$R/v11_rerun_status.txt
: > "$STATUS"

echo "=== b0 start $(date '+%F %T') ===" | tee -a "$STATUS"
python "$R/../scripts/gen_b0_persample.py" > "$R/b0_persample.log" 2>&1 \
  && echo "b0 OK $(date '+%F %T')" >> "$STATUS" || echo "b0 FAILED" >> "$STATUS"

echo "=== v3 start $(date '+%F %T') ===" | tee -a "$STATUS"
python train_real.py --out "$R/real" > "$R/real_v3_rerun.log" 2>&1 \
  && echo "v3 OK $(date '+%F %T')" >> "$STATUS" || echo "v3 FAILED" >> "$STATUS"

echo "=== v4 start $(date '+%F %T') ===" | tee -a "$STATUS"
python train_real_v4.py --out "$R/real_v4" > "$R/real_v4_run.log" 2>&1 \
  && echo "v4 OK $(date '+%F %T')" >> "$STATUS" || echo "v4 FAILED" >> "$STATUS"

echo "=== v9 start $(date '+%F %T') ===" | tee -a "$STATUS"
python train_real_v9.py > "$R/real_v9_run.log" 2>&1 \
  && echo "v9 OK $(date '+%F %T')" >> "$STATUS" || echo "v9 FAILED" >> "$STATUS"

echo "=== v8 start $(date '+%F %T') ===" | tee -a "$STATUS"
python train_real_v8.py --out "$R/real_v8" > "$R/real_v8_run.log" 2>&1 \
  && echo "v8 OK $(date '+%F %T')" >> "$STATUS" || echo "v8 FAILED" >> "$STATUS"

echo "=== v83 start $(date '+%F %T') ===" | tee -a "$STATUS"
python train_real_v83.py --out "$R/real_v83" > "$R/real_v83_run.log" 2>&1 \
  && echo "v83 OK $(date '+%F %T')" >> "$STATUS" || echo "v83 FAILED" >> "$STATUS"

echo "=== hcmp start $(date '+%F %T') ===" | tee -a "$STATUS"
python hcmp_run.py > "$R/hcmp_run.log" 2>&1 \
  && echo "hcmp OK $(date '+%F %T')" >> "$STATUS" || echo "hcmp FAILED" >> "$STATUS"

echo "=== v10 start $(date '+%F %T') ===" | tee -a "$STATUS"
python train_real_v10.py > "$R/real_v10_run.log" 2>&1 \
  && echo "v10 OK $(date '+%F %T')" >> "$STATUS" || echo "v10 FAILED" >> "$STATUS"

echo "=== final_stats start $(date '+%F %T') ===" | tee -a "$STATUS"
python final_stats.py --main V10a_shrink \
  --main-report results/real_v10/train_real_v10_report.json \
  > "$R/final_stats.log" 2>&1 \
  && echo "final_stats OK $(date '+%F %T')" >> "$STATUS" || echo "final_stats FAILED" >> "$STATUS"

cd "$(dirname "$0")"
echo "=== probe start $(date '+%F %T') ===" | tee -a "$STATUS"
python paper_probe.py > "$R/paper_probe.log" 2>&1 \
  && echo "probe OK $(date '+%F %T')" >> "$STATUS" || echo "probe FAILED" >> "$STATUS"

echo "=== figs start $(date '+%F %T') ===" | tee -a "$STATUS"
python make_paper_figures.py > "$R/make_paper_figs.log" 2>&1 \
  && echo "figs OK $(date '+%F %T')" >> "$STATUS" || echo "figs FAILED" >> "$STATUS"

echo "ALL DONE $(date '+%F %T')" >> "$STATUS"
