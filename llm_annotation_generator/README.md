# AniPrO LLM Annotation and Evaluation

This package provides the two-stage vision-language model pipeline used by AniPrO. It first generates interpretable five-dimensional annotations for each image, then combines those annotations with the source image to evaluate anime image provenance.

## Workflow

1. **Description generation:** analyze each image along five semantic dimensions and save the descriptions and naturalness scores as JSON.
2. **LLM evaluation:** pair the generated JSON records with their source images and classify each sample as human drawn, AI inpainted, or AI text-to-image.

## Directory Structure

- [`description_generation`](./description_generation/README.md): generate `benchmark_results_*.json` annotation files.
- [`llm_evaluation`](./llm_evaluation/README.md): evaluate image provenance and write `judged_*.txt` result files.

Each module is self-contained and has its own `.env.example`, `requirements.txt`, and README. Create and activate a separate virtual environment inside the module you want to run.

## Dataset Layout

Both stages expect an image root containing the three AniPrO categories:

```text
benchmark_images/
|-- real/
|-- inpainting/
`-- text2image/
```

Set `IMAGE_FOLDER` for description generation and `IMAGE_BASE_DIR` for evaluation to this dataset root.

## Annotation Schema

The description generator analyzes every image along five dimensions:

- `lighting_and_material`
- `micro_details`
- `3d_structure_and_space`
- `outline_and_lineart`
- `drawing_process_and_control`

It writes one file for each model and provenance category:

```text
benchmark_results_{ACTIVE_MODEL}_{TYPE}.json
```

Point the evaluator's `JSON_DIR` setting to the directory containing these files. Evaluation results are written to:

```text
{OUTPUT_DIR}/judged_benchmark_results_*.txt
```

## Supported Providers

The scripts use official SDKs or official OpenAI-compatible endpoints. With `MODEL_PROVIDER=auto`, providers are selected from the model-name prefix:

| Model prefix | Provider |
| --- | --- |
| `gemini*` | Google Gemini |
| `qwen*` | Alibaba Cloud DashScope |
| `doubao*` | Volcengine Ark |
| `glm*` | Zhipu AI |
| Other model names | OpenAI |

Only the API key for the selected provider is required. See the `.env.example` file in each module for all runtime options.

## License

This package is released under the repository's [MIT License](../LICENSE).
