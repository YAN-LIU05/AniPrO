# AniPrO：基于多维语义推理的可解释二次元图像来源检测

<div align="center">

[![论文](https://img.shields.io/badge/Paper-PDF-red.svg)](#引用)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Dataset-blue.svg)](https://huggingface.co/datasets/YAN-LIU05/AniPro)
[![许可证](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

<p><strong>用于区分人类绘制、AI 局部修补与文生图二次元图像的诊断型基准和可解释推理框架。</strong></p>
<p><strong>CGI 2026</strong></p>
<p>Yan Liu, Baoxiang Huang, Zi'an Wang, Wenbo Xie</p>
<p>同济大学</p>
<p><a href="README.md">English</a> | 简体中文</p>

</div>

## 项目概览

生成式模型已经能够创作具有较高视觉质量的二次元插画，也能够对原有图像进行细粒度局部编辑。这给版权归属、内容治理和视觉来源分析带来了新的挑战。二次元图像的检测尤其困难：简化的光影、夸张的人体结构、风格化透视和平涂色块既可能是有意为之的艺术表达，也可能是生成模型留下的痕迹。

**AniPrO** 将二次元图像来源检测视为一个可解释推理问题。与直接要求模型判断图像是否由 AI 生成不同，AniPrO 首先将视觉质量拆解为五个面向二次元图像的语义维度。每个维度分别生成简短的描述和自然度评分，再通过两个互补的评测分支完成来源判断：

- **AniPrO-SFD-Bench**：根据评分分布进行统计特征判别。
- **AniPrO-MFR-Bench**：通过 LLM-as-a-Judge 进行多模态融合推理。

<p align="center">
  <img src="assets/framework.png" width="100%" alt="AniPrO 方法框架">
</p>

## 数据集访问

AniPrO 数据集已发布在 Hugging Face：

- [YAN-LIU05/AniPro](https://huggingface.co/datasets/YAN-LIU05/AniPro)

## 核心特点

- **面向二次元图像的来源分析**：重点关注自然图像检测器容易忽略的二次元视觉规律。
- **三类平衡的诊断型基准**：共 15,000 张图像，`Real`、`Inpainting` 和 `Text2Image` 各 5,000 张。
- **五维语义标注**：分别分析光影、细节、空间结构、线条质量和绘制逻辑。
- **可解释统计指纹**：使用最低分、方差、偏度和宏观-微观差异揭示系统性的生成偏差。
- **多模态推理基准**：结构化描述能够提升对局部修补痕迹的检测能力。
- **多角度实验评测**：覆盖多种 VLM、监督学习 CNN 和 ViT 基线、消融实验以及人工评测。

## 任务定义

AniPrO 研究三种细粒度图像来源：

| 类别 | 说明 |
| --- | --- |
| `Real` | 人类绘制的二次元插画。 |
| `Inpainting` | 局部区域经过生成模型编辑的人类绘制图像。 |
| `Text2Image` | 根据文本提示词生成的二次元图像。 |

在主要来源检测实验中，`Inpainting` 和 `Text2Image` 统一归为 `AI` 类，从而构成 `Real vs. AI` 二分类任务。我们仍然分别统计两种 AI 图像的检测结果，因为局部修补通常比完整的文生图更难识别。

## AniPrO 数据集

AniPrO 基于 AnimeDL-2M 构建。我们首先人工筛选出 5,000 张构图完整、主体清晰且具有代表性二次元风格的人类绘制插画。对于每一张选中的 Real 图像，我们保留对应的 AI 编辑和 AI 生成结果，形成包含 35,000 张图像的候选池。

为了控制标注成本并保证类别间的平衡比较，AniPrO 保留全部 Real 图像，并从两个 AI 类别中分别随机抽取 5,000 张图像。

| 类别 | 候选池数量 | AniPrO 子集数量 |
| --- | ---: | ---: |
| Real | 5,000 | 5,000 |
| Inpainting | 15,000 | 5,000 |
| Text2Image | 15,000 | 5,000 |
| **总计** | **35,000** | **15,000** |

AI 图像由 FLUX.1、Stable Diffusion 和 Stable Diffusion XL 生成。AniPrO 被设计为三类平衡的**诊断型 benchmark**，而不是大规模训练语料。

<p align="center">
  <img src="assets/samples.png" width="100%" alt="Real、Inpainting 和 Text2Image 样例">
</p>

### 尺寸标准化

原始 Real 图像在分辨率和文件大小方面存在较大差异。为了降低模型学习类别特有尺寸线索的风险，我们在保持原始宽高比的前提下，将 Real 图像的长边缩放至中位长度。

<p align="center">
  <img src="assets/file_size_before_after.svg" width="92%" alt="标准化处理前后的图像文件大小分布">
</p>

## 五维语义标注

AniPrO 使用视觉语言模型生成五个维度的结构化描述和自然度评分。标注 prompt 明确禁止模型直接判断图片来源，仅要求报告当前维度下可直接观察到的视觉现象。

| 维度 | 分析内容 |
| --- | --- |
| **光影与材质** | 明暗层级、环境光、阴影、高光、材质纹理和表面质感。 |
| **微观细节** | 局部连贯性、手指和花纹等重复结构、边缘过渡以及细小视觉元素。 |
| **三维结构与空间关系** | 部件连接、物体关系、遮挡、透视和纵深一致性。 |
| **轮廓与线条质量** | 轮廓连续性、边缘稳定性、线条粘连、异常断裂和粗细变化。 |
| **绘制逻辑与人工控制感** | 视觉层次、细节取舍、有意简化以及不同区域完成度的一致性。 |

每条标注统一采用 JSON 格式：

```json
{
  "description": "对当前维度下可直接观察到的视觉现象进行简短描述。",
  "score": 8.5
}
```

评分范围为 `0.0` 至 `10.0`。分数越高，表示对应维度中的视觉连贯性越强。该分数**不代表**对图像来源的直接判断。

### 关于评估协议的说明

论文中报告的低于 5% 的样本排除比例适用于主要基准实验。在不同实验设置下，无效响应比例可能因模型、输入模态及语义配置而有所不同，从而导致有效样本的类别分布不平衡。

无法获得有效预测结果的响应，包括安全机制拒绝、空响应及无法解析的输出，均不纳入定量评估。各类别识别率基于相应类别的有效样本数量计算，而总体准确率（Overall Accuracy）基于各实验设置下的全部有效样本计算。

有效评估子集之间的差异可能引入潜在的样本选择偏差，在比较不同实验设置的结果时应予以考虑。所报告的指标反映的是成功获得有效预测结果条件下的分类性能。

## AniPrO-SFD-Bench

AniPrO-SFD-Bench 用于评估五维自然度评分的统计模式能否捕捉 AI 痕迹。

对于每张图像，我们首先获得五维评分向量：

```text
s = [光影, 细节, 空间结构, 线条, 人工控制感]
```

在此基础上，我们进一步构造四个可解释统计指纹：

| 特征 | 定义 | 直观含义 |
| --- | --- | --- |
| `F_min` | 五维评分中的最低分 | 图像表现最弱的视觉维度，即短板效应。 |
| `F_var` | 五维评分的方差 | 不同语义维度之间的不均衡程度。 |
| `F_skew` | 评分分布的偏度 | 是否存在少数异常低分维度。 |
| `F_gap` | `光影评分 - 细节评分` | 宏观视觉合理性与局部细节连贯性之间的差异。 |

<p align="center">
  <img src="assets/statistical_features.svg" width="100%" alt="二次元图像来源检测的统计特征分布">
</p>

## 仓库结构

- [`llm_annotation_generator/description_generation`](./llm_annotation_generator/description_generation/README.md)：生成五维描述和自然度评分。
- [`llm_evaluation`](./llm_evaluation/README.md)：使用视觉语言模型评估三分类图像来源。
- [`assets`](./assets)：项目文档使用的图表和视觉资源。
- [`README.md`](./README.md)：英文文档。

各代码模块均包含独立的环境配置、参数设置、输入和输出说明。

## 引用

如果 AniPrO 对你的研究有帮助，请引用：

```bibtex
@inproceedings{liu2026anipro,
  title     = {AniPrO: Interpretable Anime Image Provenance Detection via Multi-Dimensional Semantic Reasoning},
  author    = {Liu, Yan and Huang, Baoxiang and Wang, Zi'an and Xie, Wenbo},
  booktitle = {Computer Graphics International},
  year      = {2026}
}
```

## 许可证

本仓库基于 [MIT License](./LICENSE) 发布。

## 致谢

AniPrO 基于 AnimeDL-2M 构建。感谢相关公开数据集、生成模型和多模态模型的作者与维护者，他们的工作为本 benchmark 提供了重要基础。
