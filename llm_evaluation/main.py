import base64
import concurrent.futures
import json
import os
import random
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")

MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o").strip()
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "auto").strip().lower()
JSON_DIR = Path(os.getenv("JSON_DIR", "./description"))
IMAGE_BASE_DIR = Path(os.getenv("IMAGE_BASE_DIR", "./benchmark_images"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./GLM_RESULTS"))
MAX_WORKERS = int(os.getenv("MAX_CONCURRENT_WORKERS", "5"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
ARK_BASE_URL = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
ZHIPU_BASE_URL = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")

if not JSON_DIR.is_absolute():
    JSON_DIR = SCRIPT_DIR / JSON_DIR
if not IMAGE_BASE_DIR.is_absolute():
    IMAGE_BASE_DIR = SCRIPT_DIR / IMAGE_BASE_DIR
if not OUTPUT_DIR.is_absolute():
    OUTPUT_DIR = SCRIPT_DIR / OUTPUT_DIR

LABEL_REAL = "人类绘制"
LABEL_INPAINTING = "AI局部修改"
LABEL_TEXT2IMAGE = "AI直接生成"
LABELS = [LABEL_REAL, LABEL_INPAINTING, LABEL_TEXT2IMAGE]

file_write_lock = threading.Lock()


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


PROVIDER = infer_provider(MODEL_NAME)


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


def get_mime_type(image_path: Path) -> str:
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(image_path.suffix.lower(), "image/png")


def encode_image_to_base64(image_path: Path) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def build_prompt(descriptions_data: dict) -> str:
    lighting = descriptions_data.get("lighting_and_material", {}).get("description", "无")
    micro = descriptions_data.get("micro_details", {}).get("description", "无")
    structure = descriptions_data.get("3d_structure_and_space", {}).get("description", "无")
    outline = descriptions_data.get("outline_and_lineart", {}).get("description", "无")
    process = descriptions_data.get("drawing_process_and_control", {}).get("description", "无")

    return f"""你是一名图像来源鉴别专家，需要判断输入图片属于以下三类中的哪一类：
1. 人类绘制
2. AI局部修改
3. AI直接生成

【五维描述】
- 光影与材质：{lighting}
- 微观细节：{micro}
- 3D结构与空间：{structure}
- 轮廓与线条：{outline}
- 绘画过程与控制：{process}

【输出规则】
结合图片本身与上述五维描述进行综合判断。
分别给三个类别输出置信度评分，范围 1.0 到 10.0，保留一位小数。
不要输出分析过程，不要使用 Markdown。
严格按以下三行输出，不得增减内容：
人类绘制:X.X
AI局部修改:X.X
AI直接生成:X.X"""


def extract_result(response_text: str):
    if not response_text:
        return None

    scores = {}
    for label in LABELS:
        match = re.search(rf"{re.escape(label)}\s*[:：]\s*(10(?:\.0)?|[0-9](?:\.[0-9])?)", response_text)
        if match:
            scores[label] = max(1.0, min(10.0, float(match.group(1))))

    if len(scores) != 3:
        return None

    return {"predicted": max(scores, key=scores.get), "scores": scores}


def format_output_line(image_rel_path: str, result: dict) -> str:
    scores = result["scores"]
    return (
        f"{image_rel_path} "
        f"预测:{result['predicted']} "
        f"{LABEL_REAL}:{scores[LABEL_REAL]:.1f} "
        f"{LABEL_INPAINTING}:{scores[LABEL_INPAINTING]:.1f} "
        f"{LABEL_TEXT2IMAGE}:{scores[LABEL_TEXT2IMAGE]:.1f}"
    )


def call_openai_compatible(image_path: Path, prompt: str) -> str:
    data_url = f"data:{get_mime_type(image_path)};base64,{encode_image_to_base64(image_path)}"
    response = CLIENT.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "你是一个专业的图像鉴定专家。"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content


def call_gemini(image_path: Path, prompt: str) -> str:
    from google.genai import types

    image_bytes = image_path.read_bytes()
    response = CLIENT.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(text=prompt),
                    types.Part(
                        inline_data=types.Blob(
                            mime_type=get_mime_type(image_path),
                            data=image_bytes,
                        )
                    ),
                ],
            )
        ],
        config=types.GenerateContentConfig(
            system_instruction="你是一个专业的图像鉴定专家。",
            temperature=0.1,
        ),
    )
    return response.text


def call_vision_api_with_retry(image_path: Path, prompt: str):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if PROVIDER == "gemini":
                return call_gemini(image_path, prompt)
            return call_openai_compatible(image_path, prompt)
        except Exception as exc:
            if attempt == MAX_RETRIES:
                print(f"[ERROR] API failed for {image_path}: {exc}")
                return None
            time.sleep(2 * attempt)
    return None


def infer_category(json_file: Path) -> str:
    name = json_file.stem.lower()
    if "text2image" in name or "text_to_image" in name or "t2i" in name:
        return "text2image"
    if "inpainting" in name or "inpaint" in name:
        return "inpainting"
    if "real" in name or "human" in name:
        return "real"
    return json_file.stem.split("_")[-1].lower()


def processed_image_paths(output_path: Path) -> set[str]:
    processed = set()
    if not output_path.exists():
        return processed

    with open(output_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            first_space = line.find(" ")
            if first_space != -1:
                processed.add(line[:first_space])
    return processed


def process_single_task(task: dict):
    image_rel_path = task["image_rel_path"]
    image_path = task["image_path"]
    output_path = task["output_path"]

    if not image_path.exists():
        return False, f"找不到图片: {image_path}"

    prompt = build_prompt(task["evaluation_data"])
    api_response = call_vision_api_with_retry(image_path, prompt)
    if not api_response:
        return False, f"API 调用失败: {image_rel_path}"

    result = extract_result(api_response)
    if result:
        line = format_output_line(image_rel_path, result)
    else:
        raw_preview = api_response.strip().replace("\n", "|")[:120]
        line = f"{image_rel_path} 解析失败_{raw_preview}"

    with file_write_lock:
        with open(output_path, "a", encoding="utf-8") as file:
            file.write(line + "\n")

    return True, ""


def build_tasks(json_file: Path, output_path: Path) -> list[dict]:
    category = infer_category(json_file)
    processed = processed_image_paths(output_path)
    if processed:
        print(f"已检测到历史进度，跳过 {len(processed)} 张已处理图片。")

    with open(json_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    tasks = []
    for image_rel_path, evaluation_data in data.items():
        if image_rel_path in processed:
            continue

        safe_rel_path = Path(*re.split(r"[\\/]+", image_rel_path))
        tasks.append({
            "image_rel_path": image_rel_path,
            "image_path": IMAGE_BASE_DIR / category / safe_rel_path,
            "evaluation_data": evaluation_data,
            "output_path": output_path,
        })
    return tasks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_files = sorted(JSON_DIR.glob("benchmark_results_*.json"))
    if not json_files:
        print(f"在 {JSON_DIR} 下没有找到 benchmark_results_*.json")
        return

    print(f"模型: {MODEL_NAME}")
    print(f"官方提供方: {PROVIDER}")
    print(f"JSON_DIR: {JSON_DIR}")
    print(f"IMAGE_BASE_DIR: {IMAGE_BASE_DIR}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")

    for json_file in json_files:
        output_path = OUTPUT_DIR / f"judged_{json_file.stem}.txt"
        print(f"\n{'=' * 60}")
        print(f"开始测评: {json_file.name}")

        tasks = build_tasks(json_file, output_path)
        if not tasks:
            print("该 JSON 已全部处理完成，跳过。")
            continue

        print(f"待处理图片: {len(tasks)}，并发数: {MAX_WORKERS}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(process_single_task, task) for task in tasks]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="测评进度"):
                success, message = future.result()
                if not success:
                    tqdm.write(f"[WARN] {message}")

    print(f"\n全部测评完成，结果保存在 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
