# Description Generation

生成五维描述文件：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python main.py
```

脚本只使用官方接口：

- OpenAI: OpenAI 官方 SDK
- Gemini: Google Gemini 官方 SDK
- Qwen: 阿里云百炼 DashScope 官方 OpenAI 兼容接口
- Doubao: 火山方舟 Ark 官方 OpenAI 兼容接口
- GLM: 智谱 AI 官方 OpenAI 兼容接口

`IMAGE_FOLDER` 指向包含这些子目录的数据集根目录：

- `real`
- `inpainting`
- `text2image`

输出文件格式：

```text
benchmark_results_{ACTIVE_MODEL}_{TYPE}.json
```

每张图包含五个维度：

- `lighting_and_material`
- `micro_details`
- `3d_structure_and_space`
- `outline_and_lineart`
- `drawing_process_and_control`
