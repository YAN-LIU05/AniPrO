# AniPrO: Interpretable Anime Image Provenance Detection via Multi-Dimensional Semantic Reasoning

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-PDF-red.svg)](#citation)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Dataset-blue.svg)](https://huggingface.co/datasets/YAN-LIU05/AniPro)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

<p><strong>A diagnostic benchmark and interpretable reasoning framework for distinguishing human-drawn, AI-inpainted, and text-to-image anime images.</strong></p>
<p><strong>CGI 2026</strong></p>
<p>Yan Liu, Baoxiang Huang, Zi'an Wang, Wenbo Xie</p>
<p>Tongji University</p>
<p>English | <a href="README-ch.md">简体中文</a></p>

</div>

## Overview

Generative models can now create visually convincing anime-style illustrations and perform subtle local edits. This creates practical challenges for copyright attribution, content governance, and visual provenance analysis. Anime images are particularly difficult to verify: simplified shading, exaggerated anatomy, stylized perspective, and flat color blocks may be intentional artistic choices rather than generation artifacts.

**AniPrO** approaches anime image provenance detection as an interpretable reasoning problem. Instead of asking a model to directly guess whether an image is AI-generated, AniPrO decomposes visual quality into five anime-oriented semantic dimensions. Each dimension produces a concise description and a naturalness score. These structured observations are then evaluated through two complementary tracks:

- **AniPrO-SFD-Bench:** statistical feature discrimination based on score distributions.
- **AniPrO-MFR-Bench:** multimodal fusion reasoning with an LLM-as-a-Judge.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Overview of the AniPrO provenance detection framework">
</p>

## Dataset Access

The AniPrO dataset is available on Hugging Face:

- [YAN-LIU05/AniPro](https://huggingface.co/datasets/YAN-LIU05/AniPro)

## Highlights

- **Anime-specific provenance analysis:** AniPrO focuses on visual conventions that are often overlooked by detectors designed for natural photographs.
- **Balanced three-class diagnostic benchmark:** 15,000 images with 5,000 samples each from `Real`, `Inpainting`, and `Text2Image`.
- **Five-dimensional semantic annotation:** lighting, details, spatial structure, line quality, and drawing logic are analyzed separately.
- **Interpretable statistical fingerprints:** the minimum score, variance, skewness, and macro-micro gap expose systematic generation biases.
- **Multimodal reasoning benchmark:** structured descriptions improve the detection of subtle local inpainting artifacts.
- **Multi-perspective evaluation:** experiments cover multiple VLMs, supervised CNN and ViT baselines, ablations, and a human-rater study.

## Task Definition

AniPrO studies three fine-grained provenance categories:

| Category | Description |
| --- | --- |
| `Real` | Human-drawn anime illustrations. |
| `Inpainting` | Human-drawn images with local regions edited by generative models. |
| `Text2Image` | Anime-style images generated from text prompts. |

For the main provenance evaluation, `Inpainting` and `Text2Image` are grouped as `AI`, resulting in a binary `Real vs. AI` task. We still report the two AI categories separately because local inpainting is generally harder to detect than full text-to-image generation.

## AniPrO Dataset

AniPrO is constructed from AnimeDL-2M. We manually curated 5,000 human-drawn illustrations with complete compositions, clear subjects, and representative anime styles. For each selected Real image, we retained the corresponding AI-edited and AI-generated results, forming a candidate pool of 35,000 images.

To control annotation costs while preserving balanced comparisons across categories, AniPrO retains all Real images and randomly samples 5,000 images from each AI category.

| Category | Candidate Pool | AniPrO Subset |
| --- | ---: | ---: |
| Real | 5,000 | 5,000 |
| Inpainting | 15,000 | 5,000 |
| Text2Image | 15,000 | 5,000 |
| **Total** | **35,000** | **15,000** |

The AI images are generated with FLUX.1, Stable Diffusion, and Stable Diffusion XL. AniPrO is designed as a balanced three-class **diagnostic benchmark**, not as a large-scale training corpus.

<p align="center">
  <img src="assets/samples.png" width="100%" alt="Representative Real, Inpainting, and Text2Image samples">
</p>

### Size Standardization

Original Real images vary substantially in resolution and file size. To reduce the risk of models learning category-specific size cues, the longer side of each Real image is resized to the median length while preserving its original aspect ratio.

<p align="center">
  <img src="assets/file_size_before_after.svg" width="92%" alt="Image file-size distributions before and after standardization">
</p>

## Five-Dimensional Semantic Annotation

AniPrO uses vision-language models to generate structured descriptions and naturalness scores along five dimensions. The annotation prompt explicitly prohibits direct source prediction and asks the model to report only visual phenomena that are directly observable within the current dimension.

| Dimension | What It Examines |
| --- | --- |
| **Lighting and Material Textures** | Brightness hierarchy, ambient light, shadows, highlights, material textures, and surface quality. |
| **Fine Details** | Local coherence, repeated structures such as fingers and patterns, edge transitions, and small visual elements. |
| **3D Structures and Spatial Relationships** | Part connections, object relationships, occlusions, perspective, and depth consistency. |
| **Contour and Line Quality** | Outline continuity, edge stability, line adhesion, abrupt breaks, and thickness variation. |
| **Drawing Logic and Manual Control** | Visual hierarchy, detail selection, deliberate simplification, and consistency of completion levels across regions. |

Each annotation follows a unified JSON format:

```json
{
  "description": "A concise description of visual phenomena directly observable within the current dimension.",
  "score": 8.5
}
```

Scores range from `0.0` to `10.0`. A higher score indicates stronger visual coherence within the corresponding dimension. The score is **not** a direct prediction of image provenance.

### Note on Evaluation Protocol

The exclusion rate of less than 5% reported in the paper refers to the main benchmark experiments. Across experimental settings, the rates of invalid responses may vary depending on the models, input modalities, and semantic configurations, potentially resulting in imbalanced category distributions among valid samples.

Responses that fail to yield valid predictions, including safety-related refusals, empty responses, and unparseable outputs, are excluded from quantitative evaluation. Category-wise recognition rates are calculated using their respective valid sample counts, whereas Overall Accuracy is computed over all valid samples within each experimental setting.

Differences in effective evaluation subsets may introduce potential selection bias and should be taken into consideration when comparing results across experimental settings. The reported metrics characterize classification performance conditional on obtaining valid predictions.

## AniPrO-SFD-Bench

AniPrO-SFD-Bench evaluates whether statistical patterns in the five-dimensional naturalness scores can capture AI traces.

For each image, we first obtain a five-dimensional score vector:

```text
s = [lighting, details, spatial_structure, lines, manual_control]
```

We then construct four interpretable statistical fingerprints:

| Feature | Definition | Intuition |
| --- | --- | --- |
| `F_min` | Minimum score across the five dimensions | The image's weakest visual dimension, or the bucket effect. |
| `F_var` | Variance of the five scores | The degree of imbalance across semantic dimensions. |
| `F_skew` | Skewness of the score distribution | Whether a small number of dimensions receive unusually low scores. |
| `F_gap` | `lighting score - detail score` | The gap between global visual plausibility and local detail coherence. |

<p align="center">
  <img src="assets/statistical_features.svg" width="100%" alt="Statistical feature distributions for anime image provenance detection">
</p>

## Repository Structure

- [`llm_annotation_generator/description_generation`](./llm_annotation_generator/description_generation/README.md): generate five-dimensional descriptions and naturalness scores.
- [`llm_evaluation`](./llm_evaluation/README.md): evaluate three-way image provenance with vision-language models.
- [`assets`](./assets): figures and visual assets used by the project documentation.
- [`README-ch.md`](./README-ch.md): Chinese documentation.

Each code module contains its own setup, configuration, input, and output instructions.

## Citation

If you use AniPrO or find this work helpful, please cite:

```bibtex
@inproceedings{liu2026anipro,
  title     = {AniPrO: Interpretable Anime Image Provenance Detection via Multi-Dimensional Semantic Reasoning},
  author    = {Liu, Yan and Huang, Baoxiang and Wang, Zi'an and Xie, Wenbo},
  booktitle = {Computer Graphics International},
  year      = {2026}
}
```

## License

This repository is released under the [MIT License](./LICENSE).

## Acknowledgements

AniPrO is constructed from AnimeDL-2M. We thank the authors and maintainers of the public datasets, generative models, and multimodal models that made this benchmark possible.
