# FISH-53：基于真实标本的单图鱼类三维形状重建

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE) [![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-green.svg)](DATASET_LICENSE)

从**单张侧视照片**重建鱼类三维形状：53 对「三维扫描 + 真实标本照片」配对数据集、
几何先验两段式方法（均值基座 + 截面椭圆律解析补全 + PLS 残差校正）、以及一套
**失效诊断驱动的七轮迭代**方法论。截至 2026 年 12 月检索确认，这是首个从单张
照片重建鱼类三维形状的公开方法与数据集。

![框架](paper/figs/fig1_框架图.png)

## 主要结果（LOPO 53 折，v1.1 检测版 mask）

| 方法 | CD ↓ | F@0.05 ↑ | ry_RMSE ↓ | rz_RMSE ↓ |
|---|---|---|---|---|
| B0 均值形状基线 | 0.0222 | 0.995 | 0.0130 | 0.0051 |
| B1–B3 直接回归（kNN/岭/MLP） | 0.0226–0.0286 | ≤0.994 | — | — |
| V4 解析（椭圆律先验） | 0.0240 | 0.991 | 0.0171 | 0.0056 |
| V5 颜色+shading+PLS（主方法） | 0.0219 | 0.995 | 0.0121 | 0.0048 |

主方法 vs 均值基线：ry_RMSE −7.2%、rz_RMSE −6.0%，但配对 Wilcoxon **不再显著**
（p=0.21 / 0.25；v1.0 数据上为 p=0.024 / 0.013）——v1.0 的显著性部分来自被污染
mask 造成的逐样本误差结构，正确分割后照片侧信道的边际增益落在 n=53 的检验噪声内。

**v1.1 核心发现（相对 v1.0 的修订）**：v1.0 报告的「照片轮廓通道因手持俯拍透视
失效」（幅度-真值相关 r=0.073、幅度观测方差 44.9× 个体差异）实为**分割选错主体
的伪影**——检测版 mask 下幅度相关 r=0.341、方差比 0.76、头部高度透视高估仅 6%，
轮廓测量本身可靠（头尾模板可分 51/53）。其后果：解析轮廓法 V4 大幅改善
（CD 0.0341→0.0240）但仍不敌统计收缩线；全部照片特征方法（0.0217–0.0222）与
均值基线（0.0222）的差异均在噪声内——「53 个标本下照片信息增量触及平台期」的
结论在正确分割下更强。详见 [docs/](docs/) 与 results/v10_v11_compare.md。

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
- **鱼体 mask**（v1.1）：YOLOE-v8s-seg 视觉提示检测 + SAM2.1-b 框提示精化，
  53/53 成功（v1.0 传统颜色分割约 29/53 选错主体，检测版已全部纠正）；
  逐样本诊断 `segment_det_diag.json`、新旧对比预览 `previews_det/`，
  历史版本备份于 `masks_v1/`（一轮原始）与 `masks_v2/`（v1.0 发行版）；
- **manifest.json**：配对清单与问题样本诊断清单（v1.1 头尾定向翻转 9——
  由 `fishsmal/systems/final_stats.py` 按管线同款几何规则重算；阴影残留
  嫌疑 0——检测版 mask 轮廓高宽比全部落在正常带 0.17–0.27；清洁子集 n=44）。

### 版本

| 版本 | mask 方案 | 说明 |
|---|---|---|
| v1.0 | 传统颜色分割 + 阴影修复 | 约 29/53 系统性选错主体（框住背景杂物） |
| **v1.1（现行）** | YOLOE 检测 + SAM2 精化 | 主体选择全对；阴影残留清零；仓库 `results/` 对应本版 |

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
