# TrueSlide（真·切片）v2.1

**面向多重免疫荧光（mIF）全视野病理大图的纯物理零幻觉高清复原、自动光学 PSF 标定、独立防 AI 造假验真裁判与开源空间分析引擎**

[English README](README.md) | **中文说明**

![TrueSlide 零隐私合成切片实测展示](assets/trueslide_synthetic_showcase.png)
*（上图由仓库自带的 `examples/demo_synthetic_slide.py` 使用 100% 合成荧光细胞现场跑出，不含任何真实患者数据：左 1 模糊原图 → 左 2 TrueSlide RND-v2.1 2× 物理高清 → 左 3 DAPI 融合大歪图拉回实测 → 左 4 自动圈肿瘤区 + 单细胞分割。）*

---

## 为什么做 TrueSlide？（先用大白话讲透定位）

- **精准定位：死磕纯光学物理零幻觉，绝不塞大模型/生成式 AI 冗余功能。**
  普通生成式 AI 超分（如 Real-ESRGAN、扩散模型、VLM 猜图）本质上是“看得多、瞎脑补”，会凭空画出原本不存在的细胞或颗粒——在科研论文里属于**学术造假**；而几十万一套的商业软件（如 HALO）又不做光学去模糊、也没有像素级防造假体检。
- **TrueSlide v2.1 的四大硬核能力**：
  1. **RND 值域-零空间物理分解复原（“死会计 + 老木匠”）**：共轭梯度硬锁住显微镜原始光子总账（绝不造假），零空间结合多通道几何结构做 GPU 非局部自相似去麻点 + 沿细胞膜弧线抛光的各向异性相干流，输出 QuPath/HALO 秒开的 **16-bit 5 级金字塔 OME-TIFF**。
  2. **v2.1 新增 · 零配置自动光学 PSF 标定（`--auto-psf`）**：不用再靠经验手填 `--sigmas`！直接从原图尖锐细胞边界（向量化 ESF/LSF 拟合）与孤立亚衍射微点自动测出每个通道的真实光学模糊核（4.5 亿像素 12 通道全片仅需 **9.9 秒**），自动识别离焦通道、自动对超低信噪比噪点通道安全回退，还支持 `--psf-spatial-grid 2` 应对大视场像场弯曲。
  3. **v2.1 新增 · 独立防 AI 造假物理验真裁判（`trueslide verify`）**：给任意外部工具/AI 超分生成的图片做“物理测谎”！通过正向物理退化、光子通量守恒、**细胞尺度局域造假热点追踪**（哪怕全图只偷偷 P 了 1 个假细胞也当场抓出坐标）、**正交非相干高频零空间闸门**（抓专骗下采样的 AI 棋盘/假纹理）和单细胞核保真五重体检，输出客观 `PASS / WARN / HALLUCINATION_FAIL` 裁决 + 逐像素物理锁定度热图。
  4. **DAPI 两轮校准融合（`merge`）+ 开源空间分析（`analyze`）**：带雅可比行列式防拉伸锁（`0.85 <= det(J) <= 1.15`）的平滑弹性对齐，以及自动圈肿瘤区、单细胞分割与免疫浸润距离统计。

---

## 独立防 AI 造假物理测谎仪（`trueslide verify`）

![TrueSlide v2.1 物理验真裁判合成演示](assets/trueslide_verify_showcase.png)
*（100% 合成细胞演示：上行 TrueSlide 物理复原干干净净全项 `PASS`；下行偷偷塞进 2 个假细胞——哪怕全局 SQUIRREL RSP 依然高达 0.9924——照样被细胞尺度残差图一枪爆头判 `HALLUCINATION_FAIL` 并画圈标出造假位置。）*

在真实 12 通道全视野切片上实测 **8 组真实阴性对照（48 个通道实例）× 7 类高难度造假阳性对照**：
- **真物理复原 0 误杀**：v2.0 3 大 ROI、v2.1 自动 PSF 3 大 ROI、2× Lanczos、1× 原图 **8/8 全部 `PASS`（0 FAIL / 0 WARN）**，逐像素物理锁定度 `98.3% – 98.5%`。
- **造假 7/7 全部 100% 揪出 `HALLUCINATION_FAIL`**：
  - 仅偷塞 **2 个假细胞**（面积 <0.1%，全局 RSP 仍 `0.9969`）→ 精确标出 2 处异常（`80.9%`, `Z=53.9`）；
  - 极限偷塞 **1 个暗淡假细胞**（仅 35% 亮度，全局 RSP 高达 `0.9989`）→ 精确揪出（`37.1%`, `Z=24.7`）；
  - **纯零空间 AI 伪纹理**（每 2×2 像素块均值严格为 0，把普通 SQUIRREL 骗到 `0.9991`！）→ 被非相干高频零空间闸门秒杀（`IncHF=0.692`，超限 5.2 倍！）；
  - 抹掉 3 个真细胞、暴力过锐振铃、非物理提亮/伽马拉伸、局部 3.5 px 几何扭曲 → 全部精准拦截。

---

## 全片 4.5 亿像素实测成绩（NVIDIA RTX 4090）

在完整 12 通道 Akoya Opal 全视野切片（`9,564 × 11,749` → `19,128 × 23,498` 像素，跨 3 大组织区、**1,349 个真实单细胞**）上实测对比：

| 核心审计指标 | 初版基线 (`RL-TV`, 8-bit) | v2.0 `RND`（手工参数, 16-bit） | **v2.1 `RND --auto-psf`（零配置自动标定, 16-bit）** |
| :--- | :---: | :---: | :---: |
| **光学 PSF 参数设置** | 手工逐通道调参 | 手工逐通道调参 | **全自动实测（12 通道全片仅 `9.9 秒`）** |
| **6 通道平均 SQUIRREL 误差 RSE**（越低越真） | `1.373`（DAPI `1.787`） | `1.248`（DAPI `1.589`） | **`1.110`（较 v2.0 再降 `-11.1%`，6/6 通道全胜！）** |
| **6 通道平均物理一致率 RSP**（越近 1 越真） | `0.99685` | `0.99733` | **`0.99791`（6/6 通道全涨）** |
| **6 通道边缘清晰度（较 2× Lanczos）** | `1.98×` | **`2.60×`** | `2.39×`（局部 ROI 自动标定达 `2.51×`） |
| **全片总荧光通量守恒误差** | ≤ `0.42%` | ≤ `0.12%` | **≤ `0.083%`**（DAPI `-0.002%`） |
| **1,349 单细胞最差通道相关性 `min r`** | `0.9993` | `0.99896` | **`0.99929`（定量保真度新高）** |
| **细胞核空心伪影占比**（越低越实心） | `5.70%` | `4.77%` | **`4.35%`**（核质心漂移仅 `0.184 px` / `0.09 µm`） |
| **离焦 & 超低 SNR 噪点通道自检** | 手动指定 | 手动指定 | **自动测出离焦通道 `0.982 px`；极低 SNR 噪点自动回退** |

---

## 快速安装与一行命令上手

```bash
git clone https://github.com/benweilu316/TrueSlide.git
cd TrueSlide
pip install -e .
```

### 1. 零数据 10 秒跑通合成演示 & 8 项自动单测
```bash
python examples/demo_synthetic_slide.py
python -m unittest discover -s tests -v
```

### 2. 零配置自动标定 PSF + 16-bit 金字塔高清复原
```bash
trueslide restore \
  -i raw_slide.ome.tif \
  -o restored_2x_16bit.ome.tif \
  --channels 0,1,2,4,5,6 \
  --auto-psf \
  --scale 2 \
  --dtype uint16 \
  --pixel-size 0.4974 \
  --audit-json evidence_bundle.json
```

### 3. 独立防 AI 造假物理验真（支持任意外部/AI 工具输出图）
```bash
trueslide verify \
  --raw raw_slide.ome.tif \
  --candidate any_restored_or_ai_image.ome.tif \
  --out-json verify_report.json \
  --out-map verify_physics_lock_heatmap.png \
  --strict-exit
```

### 4. 一键两轮 DAPI 校准融合 & 开源空间分析
```bash
trueslide merge --ref round1.ome.tif --mov round2.ome.tif -o merged.ome.tif
trueslide analyze -i restored_2x_16bit.ome.tif --dapi-idx 0 --tumor-idx 2 --immune-idx 3 --out-csv cells.csv
```

> **科研合规建议**：建议始终保留一份 0% 像素改动的 1× 无损压缩金字塔用于论文定量统计底账；将 2×/4× TrueSlide 高清版配合 `evidence_bundle.json` 与 `trueslide verify` 验真报告用于高倍特写展示与审稿自证。

## 开源协议

本项目采用 [MIT License](LICENSE) 开源。
