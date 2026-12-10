# FISH-53：基于真实标本的单图鱼类三维形状重建

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE) [![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-green.svg)](DATASET_LICENSE)

从**单张侧视照片**重建鱼类三维形状：53 对「三维扫描 + 真实标本照片」配对数据集、
几何先验两段式方法（均值基座 + 截面椭圆律解析补全 + PLS 残差校正）、以及一套
**失效诊断驱动的七轮迭代**方法论。截至 2026 年 12 月检索确认，这是首个从单张
照片重建鱼类三维形状的公开方法与数据集。

![框架](paper/figs/fig1_框架图.png)

## 主要结果（LOPO 53 折）

| 方法 | CD ↓ | F@0.05 ↑ | ry_RMSE ↓ | rz_RMSE ↓ |
|---|---|---|---|---|
| B0 均值形状基线 | 0.0222 | 0.995 | 0.0130 | 0.0051 |
| B1–B3 直接回归（kNN/岭/MLP） | 0.0227–0.0292 | ≤0.993 | — | — |
| V4 解析（椭圆律先验） | 0.0341 | 0.937 | 0.0341 | 0.0080 |
| **V5 颜色+shading+PLS（主方法）** | **0.0219** | **0.995** | **0.0121** | **0.0048** |

主方法 vs 均值基线（配对 Wilcoxon，Holm 校正后仍显著）：ry_RMSE **−6.9%**（p=0.024）、
rz_RMSE **−6.2%**（p=0.013）；清洁子集（n=36）上 CD 亦显著（p=0.013）。

核心发现：照片**轮廓通道**因手持俯拍透视噪声失效（幅度-真值相关 r=0.073，幅度观测
方差 44.9× 个体差异），照片**颜色明暗分布**（三带亮度与绝对 shading 剖面，与形状 PC1
相关 r=0.49–0.60）是对透视不敏感的有效侧信道。详见 [docs/](docs/) 中的论文全文
（含 12 个编号公式、8 表、8 图的完整版）。

## 仓库结构

```
fish53-reconstruction/
├── fishsmal/               # 实验代码（Python + numpy/OpenCV/sklearn）
│   └── systems/
│       ├── train_real.py       # v3：直接回归基线（B0–B3）
│       ├── train_real_v4.py    # v4–v7：几何先验两段式 → 颜色/PLS 主方法
│       ├── train_real_v8.py    # v8.2：合成数据增强（两段式）
│       ├── train_real_v83.py   # v8.3：合成+真实混合（负结果）
│       ├── hcmp_run.py         # 横向对比统计：32 方法统一口径 → results/hcmp/
│       └── evaluate.py         # CD / F-score / 形态学体尺指标
├── scripts/                # 诊断与论文生成脚本
│   ├── paper_probe.py         # 信号信息量探针（→ results/paper_probe.json）
│   ├── make_paper_figures.py   # 论文 8 图一键复现（→ docs/paper_figs/）
│   └── paper_md2docx.py       # 论文 md → docx（OMML 原生公式）
├── results/                # 实验结果（JSON 报告 + 运行日志 + 统计检验）
│   ├── real/               # v3 报告（B0–B3 基线）
│   ├── real_v4/            # v4–v7 报告（含 final_stats.json 全部检验）
│   ├── real_v8/ real_v83/  # 合成增强两轮迭代报告（负结果）
│   ├── paper_probe.json    # 信号诊断量（相关系数/方差比/能量谱/β 律）
│   └── *.log               # 各轮运行日志
├── docs/                   # 研究文档 + 论文全文（md/docx）
│   ├── 研究现状.md/.docx     # 研究现状（94 篇精读汇总：参数化模型/合成数据/鱼类形态学/中文期刊 + 三大空白）
│   ├── 实验设计与过程.md/.docx # 全方法横向对比试验（32 方法 × LOPO 53 折统一口径：设计思路/统计协议/结果/核对）
│   └── paper_figs/         # 论文 8 图 PNG + 图表数据（fig_data.json）
├── paper/                  # 早期论文版本存档
└── dataset/                # FISH-53 数据集（从 Release 下载后解压到此处）
```

## FISH-53 数据集

53 个真实鱼类标本（编号 FISH6–FISH58），每个标本包含：

- **三维扫描**：obj 网格（44k 顶点级，含 UV 贴图）+ 配套 asc 点云；
- **侧视照片**：4032×3024 / 5712×4284 手持俯拍（受控单色背景、近似顶光）；
- **鱼体 mask**：两级分割管线（自动 48 + GrabCut 兜底 1 + 人工覆盖 5）+
  阴影修复（42/53 应用），全部覆盖与修复记录随数据发布；
- **manifest.json**：配对清单与问题样本诊断清单（阴影未修复 11、头尾定向
  翻转 10，去重 17——清洁子集即排除这 17 个）。

### 下载

```bash
# 方式一：浏览器下载
#   https://github.com/quanhuatang/fish53-reconstruction/releases → dataset-fish53-v1.0.zip

# 方式二：命令行
curl -L -o dataset-fish53-v1.0.zip \
  https://github.com/quanhuatang/fish53-reconstruction/releases/download/v1.0/dataset-fish53-v1.0.zip
unzip dataset-fish53-v1.0.zip -d .    # 解压得到 dataset/ 目录
```

数据采用 [CC BY 4.0](DATASET_LICENSE) 许可（署名引用论文即可）。

## 复现

环境：Python 3.9+，`numpy scipy scikit-learn opencv-python`。

```bash
cd fishsmal/systems

# v3 基线（约 1 分钟）
python train_real.py --out ../../results/real

# v4–v7 全量（LOPO 53 折 × 多特征族/回归头，约 10 分钟）
python train_real_v4.py --out ../../results/real_v4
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
