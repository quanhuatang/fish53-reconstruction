# FISH-53：基于真实标本的单图鱼类三维形状重建

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE) [![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-green.svg)](DATASET_LICENSE)

从**单张侧视照片**重建鱼类三维形状：53 对「三维扫描 + 真实标本照片」配对数据集、
统计收缩重建方法（均值基座 + 颜色/明暗 PLS 回归 + kNN 距离置信收缩）、以及一套
**失效诊断驱动的迭代**方法论。截至 2026 年 12 月检索确认，这是首个从单张
照片重建鱼类三维形状的公开方法与数据集。

![框架](paper/figs/fig1_框架图.png)

## 主要结果（LOPO 53 折，v1.1.1 检测版 mask + 网格定向修复）

| 方法 | CD ↓ | F@0.05 ↑ | ry_RMSE ↓ | rz_RMSE ↓ |
|---|---|---|---|---|
| B0 均值形状基线 | 0.0210 | 0.997 | 0.0091 | 0.0041 |
| B1–B3 直接回归（kNN/岭/MLP） | 0.0215–0.0263 | ≤0.994 | — | — |
| V4 解析（椭圆律先验） | 0.0234 | — | 0.0155 | 0.0048 |
| V7 颜色+shading+PLS | 0.0210 | 0.997 | 0.0087 | 0.0039 |
| **V10 主方法（PLS+置信收缩）** | **0.0210** | **0.997** | **0.0088** | **0.0040** |

主方法 vs 均值基线（配对 Wilcoxon + Holm 校正）：**ry p=0.00302、rz p=0.00302
（双双显著）**，CD p=0.33（持平）。显著性来自置信收缩的损失尾部压缩（逐样本
胜负 30→35/53、最大损失 3 倍压缩、中位胜利保留）：典型输入上稳定优于均值形状，
非典型输入安全回退——均值口径与 V7 持平，如实呈现。

**v1.1.1 修订链**：① v1.1 检测版 mask 纠正了 v1.0 分割选错主体的伪影（幅度
相关 r 0.073→0.341）；② v1.1.1 定位并修复 9/53 扫描网格的头尾定向错误
（align_fish 截面规则误判；照片侧经 9/9 目视确认无误，种群一致性规则自动翻转，
`train_real.load_dataset` 内置）；③ 修复后 B0 大幅增强（0.0222→0.0210）、
全表方法挤进 0.0002 平台区，轮廓形状路线的信息上限被定量证伪（轮廓归一形状
偏离 vs 真值 r=-0.02）——单图信号的真实边际落在配对秩结构上。详见
[docs/](docs/) 与 results/v10_v11_compare.md。

## 仓库结构

```
fish53-reconstruction/
├── fishsmal/               # 实验代码（Python + numpy/OpenCV/sklearn）
│   └── systems/
│       ├── train_real.py       # v3：直接回归基线（B0–B3）+ v1.1.1 网格定向修复
│       ├── train_real_v4.py    # v4–v7：几何先验两段式 → 颜色/PLS
│       ├── train_real_v8.py    # v8.2：合成数据增强（两段式）
│       ├── train_real_v83.py   # v8.3：合成+真实混合（负结果）
│       ├── train_real_v9.py    # v9：轮廓校准系列（信息上限证伪）
│       ├── train_real_v10.py   # v10：PLS + kNN 置信收缩（主方法）
│       ├── hcmp_run.py         # 横向对比统计：42 方法统一口径 → results/hcmp/
│       └── evaluate.py         # CD / F-score / 形态学体尺指标
├── scripts/                # 诊断与论文生成脚本
│   ├── run_v11_experiments.sh  # 全链重跑（b0→v3→v4→v9→v8→v83→v10→统计→探针→图）
│   ├── gen_b0_persample.py     # B0 均值基线逐样本指标
│   ├── paper_probe.py         # 信号信息量探针（→ results/paper_probe.json）
│   ├── make_paper_figures.py   # 论文 8 图一键复现（→ docs/paper_figs/）
│   └── paper_md2docx.py       # 论文 md → docx（OMML 原生公式）
├── results/                # 实验结果（JSON 报告 + 运行日志 + 统计检验）
│   ├── real/               # v3 报告 + B0 逐样本指标
│   ├── real_v4/            # v4–v7 报告（含 final_stats.json 全部检验）
│   ├── real_v8/ real_v83/  # 合成增强两轮迭代报告（负结果）
│   ├── real_v9/ real_v10/  # v9 轮廓校准 / v10 置信收缩报告
│   ├── hcmp/               # 42 方法横向对比 + 主指标族 Holm 检验
│   ├── orient_check2/      # 9 例网格定向修复的目视复核照片
│   ├── paper_probe.json    # 信号诊断量（相关系数/方差比/能量谱/β 律）
│   └── *.log               # 各轮运行日志
├── docs/                   # 研究文档 + 论文全文（md/docx）
│   ├── 研究现状.md/.docx     # 研究现状（94 篇精读汇总：参数化模型/合成数据/鱼类形态学/中文期刊 + 三大空白）
│   ├── 实验设计与过程.md/.docx # 全方法横向对比试验（42 方法 × LOPO 53 折统一口径）
│   ├── 10-v9方法迭代.md      # v9/v10 迭代 + v1.1.1 定向修复证据链
│   └── paper_figs/         # 论文 8 图 PNG + 图表数据（fig_data.json）
├── paper/                  # 早期论文版本存档
└── dataset/                # FISH-53 数据集（从 Release 下载后解压到此处）
```

## FISH-53 数据集

53 个真实鱼类标本（编号 FISH6–FISH58），每个标本包含：

- **三维扫描**：obj 网格（44k 顶点级，含 UV 贴图）+ 配套 asc 点云；
- **侧视照片**：4032×3024 / 5712×4284 手持俯拍（受控单色背景、近似顶光）；
- **鱼体 mask**（v1.1）：YOLOE-v8s-seg 视觉提示检测 + SAM2.1-b 框提示精化，
  53/53 成功（v1.0 传统颜色分割约 29/53 选错主体，检测版已全部纠正）；
  逐样本诊断 `segment_det_diag.json`、新旧对比预览 `previews_det/`，
  历史版本备份于 `masks_v1/`（一轮原始）与 `masks_v2/`（v1.0 发行版）；
- **manifest.json**：配对清单与问题样本诊断清单。v1.1.1 起 9 例扫描网格的
  头尾定向错误由数据管线自动修复（`train_real.orient_flip_flags` 种群一致性
  规则，照片侧 9/9 目视复核无误，复核照片见 `results/orient_check2/`）；
  阴影残留嫌疑 0——检测版 mask 轮廓高宽比全部落在正常带 0.17–0.27。

### 版本

| 版本 | mask 方案 | 说明 |
|---|---|---|
| v1.0 | 传统颜色分割 + 阴影修复 | 约 29/53 系统性选错主体（框住背景杂物） |
| v1.1 | YOLOE 检测 + SAM2 精化 | 主体选择全对；阴影残留清零 |
| **v1.1.1（现行）** | 同 v1.1 + 管线内网格定向修复 | 9 例 align_fish 头尾误判网格自动翻转；仓库 `results/` 对应本版 |

### 下载

```bash
# 方式一：浏览器下载
#   https://github.com/quanhuatang/fish53-reconstruction/releases → dataset-fish53-v1.1.zip

# 方式二：命令行
curl -L -o dataset-fish53-v1.1.zip \
  https://github.com/quanhuatang/fish53-reconstruction/releases/download/v1.1/dataset-fish53-v1.1.zip
unzip dataset-fish53-v1.1.zip -d .    # 解压得到 dataset/ 目录
```

数据采用 [CC BY 4.0](DATASET_LICENSE) 许可（署名引用论文即可）。

## 复现

环境：Python 3.9+，`numpy scipy scikit-learn opencv-python`。

```bash
cd fishsmal/systems

# v3 基线（约 12 分钟，含 MLP）
python train_real.py --out ../../results/real

# v4–v7 全量（LOPO 53 折 × 多特征族/回归头，约 10 分钟）
python train_real_v4.py --out ../../results/real_v4

# v10 主方法（PLS + 置信收缩，约 5 分钟）
python train_real_v10.py
```

或从仓库根目录一键全链（b0→v3→v4→v9→v8→v83→v10→hcmp→final_stats→
探针→论文图，约 50 分钟）：

```bash
bash scripts/run_v11_experiments.sh
```

预期输出与 `results/` 内报告一致（同代码同数据重跑已验证：主指标 CD/F/ry/rz
及全部 p 值逐项一致，morph 类差异 ≤2×10⁻⁴，浮点非确定性）。

论文图表与诊断量一键复现（从仓库根目录）：

```bash
# 信号信息量探针：轮廓/明暗通道相关系数、方差比、PCA 能量谱、β 律 LOO
python scripts/paper_probe.py

# 论文全部 8 张图（数据集示例、流程、形状空间、诊断、β 律、合成负结果、主结果、定性）
python scripts/make_paper_figures.py
```

## 引用

```bibtex
@misc{fish53_2026,
  title  = {FISH-53: Single-View 3D Fish Shape Reconstruction from Real
            Specimen Photographs},
  author = {Tang, Quanhua},
  year   = {2026},
  url    = {https://github.com/quanhuatang/fish53-reconstruction}
}
```

## License

- 代码：MIT（见 [LICENSE](LICENSE)）
- 数据集：CC BY 4.0（见 [DATASET_LICENSE](DATASET_LICENSE)）
