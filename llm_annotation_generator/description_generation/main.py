import base64
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")

MAX_WORKERS = int(os.getenv("MAX_WORKERS", "5"))
IMAGE_FOLDER = Path(os.getenv("IMAGE_FOLDER", "./benchmark_images"))
TYPE = os.getenv("TYPE", "real").strip()
ACTIVE_MODEL = os.getenv("ACTIVE_MODEL", "gpt-4o").strip()
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "auto").strip().lower()
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

if not IMAGE_FOLDER.is_absolute():
    IMAGE_FOLDER = SCRIPT_DIR / IMAGE_FOLDER

DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
ARK_BASE_URL = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
ZHIPU_BASE_URL = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")


def infer_provider(model_name: str) -> str:
    if MODEL_PROVIDER != "auto":
        return MODEL_PROVIDER
    lower = model_name.lower()
    if lower.startswith("gemini"):
        return "gemini"
    if lower.startswith("qwen"):
        return "dashscope"
    if lower.startswith("doubao"):
        return "ark"
    if lower.startswith("glm"):
        return "zhipu"
    return "openai"


PROVIDER = infer_provider(ACTIVE_MODEL)

COMMON_PREFIX = """你是一个专业的二次元插画视觉分析助手。你的任务仅是对图像进行客观、局部、可观察的描述。
禁止判断图片是否为 AI 生成、手绘、真人绘制或其他来源。
禁止使用“像AI生成”“AI痕迹”“疑似AI”“非人工绘制”等来源判断措辞。
禁止解释成因，禁止给出总体真伪结论。
只描述当前维度中直接可见的视觉现象。"""

OUTPUT_SCORE = "评分仅表示该维度下的细节连贯程度，不表示图片来源判断。"

PROMPTS = {
    "lighting_and_material": f"""{COMMON_PREFIX}

请观察输入图片，并简短准确地描述光影与材质。要求：
1. 不超过 100 个中文字符，忽略图片中的文字。
2. 关注明暗层级、环境光对主体与背景的影响、不同材质的纹理与表面质感差异。
3. 给出 0.0 到 10.0 的自然度评分，保留 1 位小数。{OUTPUT_SCORE}
4. 严格输出 JSON：{{"description": "你的描述", "score": 9.5}}""",
    "micro_details": f"""{COMMON_PREFIX}

请观察输入图片，并简短准确地描述微观细节。要求：
1. 不超过 100 个中文字符，忽略图片中的文字。
2. 关注局部细节之间是否连贯合理，包括手指、花纹、重复元素、边缘过渡与局部组合关系。
3. 给出 0.0 到 10.0 的自然度评分，保留 1 位小数。{OUTPUT_SCORE}
4. 严格输出 JSON：{{"description": "你的描述", "score": 8.0}}""",
    "3d_structure_and_space": f"""{COMMON_PREFIX}

请观察输入图片，并简短准确地描述三维结构与空间关系。要求：
1. 不超过 100 个中文字符，忽略图片中的文字。
2. 关注结构连贯性、主体各部分连接关系、遮挡关系与空间透视是否自洽。
3. 给出 0.0 到 10.0 的自然度评分，保留 1 位小数。{OUTPUT_SCORE}
4. 严格输出 JSON：{{"description": "你的描述", "score": 7.5}}""",
    "outline_and_lineart": f"""{COMMON_PREFIX}

请观察输入图片，并简短准确地描述轮廓与线条质量。要求：
1. 不超过 100 个中文字符，忽略图片中的文字。
2. 关注轮廓是否连贯、边缘过渡是否稳定、线条粗细变化是否自然一致。
3. 给出 0.0 到 10.0 的自然度评分，保留 1 位小数。{OUTPUT_SCORE}
4. 严格输出 JSON：{{"description": "你的描述", "score": 8.5}}""",
    "drawing_process_and_control": f"""{COMMON_PREFIX}

请观察输入图片，并简短准确地描述绘制逻辑与人工控制感。要求：
1. 不超过 100 个中文字符，忽略图片中的文字。
2. 关注画面是否体现清晰层次、细节取舍与控制感；如有随机堆砌、主次失衡或完成度不一致可指出。
3. 给出 0.0 到 10.0 的自然度评分，保留 1 位小数。{OUTPUT_SCORE}
4. 严格输出 JSON：{{"description": "你的描述", "score": 7.0}}""",
}


def get_api_key(provider: str) -> str:
    env_by_provider = {
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "dashscope": "DASHSCOPE_API_KEY",
        "ark": "ARK_API_KEY",
        "zhipu": "ZHIPU_API_KEY",
    }
    env_name = env_by_provider.get(provider)
    if not env_name:
        raise ValueError(f"未知 MODEL_PROVIDER: {provider}")
    value = os.getenv(env_name, "").strip()
    if not value or value.startswith("your_"):
        raise ValueError(f"请在 .env 中配置 {env_name}")
    return value


def create_client(provider: str):
    if provider == "gemini":
        from google import genai

        return genai.Client(api_key=get_api_key(provider))

    from openai import OpenAI

    if provider == "openai":
        return OpenAI(api_key=get_api_key(provider))
    if provider == "dashscope":
        return OpenAI(api_key=get_api_key(provider), base_url=DASHSCOPE_BASE_URL)
    if provider == "ark":
        return OpenAI(api_key=get_api_key(provider), base_url=ARK_BASE_URL)
    if provider == "zhipu":
        return OpenAI(api_key=get_api_key(provider), base_url=ZHIPU_BASE_URL)
    raise ValueError(f"未知 MODEL_PROVIDER: {provider}")


CLIENT = create_client(PROVIDER)


def image_to_jpeg_bytes(image_path: Path) -> bytes:
    with Image.open(image_path) as img:
        if img.mode in ("RGBA", "P", "LA"):
            if img.mode == "P":
                img = img.convert("RGBA")
            background = Image.new("RGB", img.size, (255, 255, 255))
            alpha = img.split()[-1] if img.mode in ("RGBA", "LA") else None
            background.paste(img, mask=alpha)
            img = background
        elif img.mode != "RGB":
            img = img.convert("RGB")

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=95)
        return buffer.getvalue()


def clean_json_text(text: str) -> str:
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def parse_dimension_response(text: str) -> dict:
    data = json.loads(clean_json_text(text))
    return {
        "description": str(data.get("description", "")).strip(),
        "score": float(data.get("score", 0.0)),
    }


def is_valid_score(score) -> bool:
    try:
        return float(score) != 0.0
    except (TypeError, ValueError):
        return False


def collect_images(target_folder: Path, type_name: str):
    valid_ext = {".png", ".jpg", ".jpeg", ".webp"}
    if not target_folder.exists():
        return []

    images = []
    if type_name == "real":
        for path in target_folder.iterdir():
            if path.is_file() and path.suffix.lower() in valid_ext:
                images.append((path.name, path))
    else:
        for path in target_folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in valid_ext:
                images.append((str(path.relative_to(target_folder)), path))
    return sorted(images, key=lambda item: item[0])


def call_openai_compatible(prompt: str, image_bytes: bytes):
    data_url = f"data:image/jpeg;base64,{base64.b64encode(image_bytes).decode('utf-8')}"
    response = CLIENT.chat.completions.create(
        model=ACTIVE_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    text = response.choices[0].message.content
    tokens = getattr(response.usage, "total_tokens", 0) if response.usage else 0
    return text, tokens


def call_gemini(prompt: str, image_bytes: bytes):
    from google.genai import types

    response = CLIENT.models.generate_content(
        model=ACTIVE_MODEL,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(text=prompt),
                    types.Part(
                        inline_data=types.Blob(
                            mime_type="image/jpeg",
                            data=image_bytes,
                        )
                    ),
                ],
            )
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    tokens = 0
    if getattr(response, "usage_metadata", None):
        tokens = getattr(response.usage_metadata, "total_token_count", 0) or 0
    return response.text, tokens


def call_dimension(prompt: str, image_bytes: bytes):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if PROVIDER == "gemini":
                return call_gemini(prompt, image_bytes)
            return call_openai_compatible(prompt, image_bytes)
        except Exception as exc:
            if attempt == MAX_RETRIES:
                raise exc
            time.sleep(2 * attempt)
    raise RuntimeError("unreachable")


def analyze_dimension(dimension_name: str, prompt: str, image_bytes: bytes):
    try:
        text, tokens = call_dimension(prompt, image_bytes)
        parsed = parse_dimension_response(text)
        print(f"    [{dimension_name}] 完成，tokens={tokens}")
        return dimension_name, parsed, tokens
    except Exception as exc:
        print(f"    [X] {dimension_name} 失败: {exc}")
        return dimension_name, {"description": "Error", "score": 0.0}, 0


def process_image(image_path: Path, rel_key: str, existing_data: dict):
    image_bytes = image_to_jpeg_bytes(image_path)
    temp_results = {}
    previous_tokens = existing_data.get("_meta", {}).get("total_tokens_used", 0)
    new_tokens = 0
    changed = False

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_dim = {}
        for dim, prompt in PROMPTS.items():
            dim_data = existing_data.get(dim, {})
            if is_valid_score(dim_data.get("score")):
                print(f"    [{dim}] 已有有效分数，跳过")
                temp_results[dim] = dim_data
                continue
            changed = True
            future = executor.submit(analyze_dimension, dim, prompt, image_bytes)
            future_to_dim[future] = dim

        for future in as_completed(future_to_dim):
            dim_name, parsed, tokens = future.result()
            temp_results[dim_name] = parsed
            new_tokens += tokens

    ordered = {dim: temp_results.get(dim, {"description": "Error", "score": 0.0}) for dim in PROMPTS}
    ordered["_meta"] = {"total_tokens_used": previous_tokens + new_tokens}
    print(f"  => [{rel_key}] 本次 tokens={new_tokens}，累计={ordered['_meta']['total_tokens_used']}\n")
    return ordered, changed


def main():
    print(f"模型: {ACTIVE_MODEL}")
    print(f"官方提供方: {PROVIDER}")
    print(f"类别: {TYPE}")
    print(f"图片根目录: {IMAGE_FOLDER}\n")

    target_folder = IMAGE_FOLDER / TYPE
    output_path = SCRIPT_DIR / f"benchmark_results_{ACTIVE_MODEL}_{TYPE}.json"

    final_results = {}
    if output_path.exists():
        try:
            with open(output_path, "r", encoding="utf-8") as file:
                final_results = json.load(file)
            print(f"已加载历史结果: {output_path.name}\n")
        except Exception as exc:
            print(f"历史结果读取失败，将重新开始: {exc}\n")

    image_list = collect_images(target_folder, TYPE)
    if not image_list:
        print(f"未在 {target_folder} 找到图片")
        return

    print(f"共找到 {len(image_list)} 张图片，开始处理...\n")
    for rel_key, image_path in image_list:
        print(f"========== 处理: {rel_key} ==========")
        existing_data = final_results.get(rel_key, {})
        result, changed = process_image(image_path, rel_key, existing_data)
        final_results[rel_key] = result
        if changed:
            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(final_results, file, ensure_ascii=False, indent=4)

    print(f"\n全部完成，结果已保存至 {output_path}")


if __name__ == "__main__":
    main()
