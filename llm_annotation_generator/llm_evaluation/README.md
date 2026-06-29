# LLM Evaluation

This module evaluates image provenance with a vision LLM. It reads five-dimensional
description files, pairs each record with the corresponding source image, and asks
the selected model to classify the image as one of:

- Human drawn
- AI inpainted
- AI text-to-image

The evaluator uses official provider APIs only.

## Files

- `main.py`: evaluation entry point.
- `.env.example`: configuration template. Copy it to `.env` and fill in the API key for the provider you use.
- `requirements.txt`: Python dependencies.
- `description/`: optional pre-generated `benchmark_results_*.json` description files.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`, then run:

```powershell
python main.py
```

## Provider Routing

With `MODEL_PROVIDER=auto`, `main.py` routes models by prefix:

- `gemini*`: Google Gemini official SDK
- `qwen*`: Alibaba Cloud DashScope official OpenAI-compatible endpoint
- `doubao*`: Volcengine Ark official OpenAI-compatible endpoint
- `glm*`: Zhipu AI official OpenAI-compatible endpoint
- other model names: OpenAI official SDK

You can also set `MODEL_PROVIDER` explicitly to one of:

```text
openai
gemini
dashscope
ark
zhipu
```

## Inputs

`JSON_DIR` should contain `benchmark_results_*.json` files. By default:

```text
JSON_DIR=./description
```

`IMAGE_BASE_DIR` should point to an image dataset root with these subfolders:

```text
real/
inpainting/
text2image/
```

## Output

The evaluator writes one text file per input JSON:

```text
GLM_RESULTS/judged_*.txt
```

Each line contains the image path, predicted class, and class confidence scores.
