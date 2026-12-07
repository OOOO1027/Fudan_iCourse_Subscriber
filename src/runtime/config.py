import os

STUDENT_ID = os.environ.get("StuId", "")
PASSWORD = os.environ.get("UISPsw", "")
TOTP_SECRET = os.environ.get("UIS_TOTP_SECRET", "").strip()

WEBVPN_BASE = "https://webvpn.fudan.edu.cn"
IDP_BASE = "https://id.fudan.edu.cn"
ICOURSE_BASE = "https://icourse.fudan.edu.cn"

WEBVPN_AES_KEY = b"wrdvpnisthebest!"
WEBVPN_AES_IV = b"wrdvpnisthebest!"

TENANT_CODE = "222"
GROUP_CODE = "2095000001"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# 模型服务商配置（按列表顺序作为优先级，从前往后尝试）。
# 用户可以在这里随意添加/删除/重排服务商和模型。
# 兼容性：只设置 DASHSCOPE_API_KEY 也能跑（modelscope 项的 api_key 直接读取它）。
# 同名 provider 多次出现 → resolve_model_providers() 把它们的 models 合并到首次出
# 现的那条；这避免 Summarizer 内部按 name 索引 client 字典时被后写覆盖。
MODEL_PROVIDERS: list[dict] = [
    # Google Gemini free tier (per-model daily quota, reset 16:00 CST).
    # Keep only higher-tier free models here; lite models, gemini-2.5-flash
    # (routes to gemini-3.5-flash-lite from 2026-12-01), and
    # gemini-3-flash-preview (produces overly brief 5k-6.5k char notes) are
    # omitted so transient 503s wait for the next run instead of saving thin
    # summaries.
    {
        "name": "gemini",
        "api_key_env": "GEMINI_API_KEY",
        "base_url_env": "GEMINI_BASE_URL",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": [
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
        ],
    },
    {
        "name": "modelscope",
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url_env": "DASHSCOPE_BASE_URL",
        "default_base_url": "https://api-inference.modelscope.cn/v1/",
        "models": [
            "deepseek-ai/DeepSeek-V4-Pro",
            "deepseek-ai/DeepSeek-V4-Flash"
        ],
    },
    {
        "name": "deepseek",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "default_base_url": "https://api.deepseek.com",
        "models": [
            "deepseek-v4-pro"
        ],
    },
    # {
    #     "name": "modelscope",
    #     "api_key_env": "DASHSCOPE_API_KEY",
    #     "base_url_env": "DASHSCOPE_BASE_URL",
    #     "default_base_url": "https://api-inference.modelscope.cn/v1/",
    #     "models": [
    #         "deepseek-ai/DeepSeek-V3.2",
    #         "ZhipuAI/GLM-5",
    #         "MiniMax/MiniMax-M2.5",
    #         "Qwen/Qwen3.5-397B-A17B",
    #     ],
    # },
]


def resolve_model_providers() -> list[dict]:
    """Resolve MODEL_PROVIDERS into runtime configs.

    Drops providers whose api_key env var is unset. Same-name entries get
    their model lists merged into the first occurrence (Summarizer's client
    dict keys on name and would otherwise collide).

    Returns:
        list of {name, api_key, base_url, models}.
    """
    resolved: list[dict] = []
    by_name: dict[str, dict] = {}
    for p in MODEL_PROVIDERS:
        api_key = os.environ.get(p["api_key_env"], "").strip()
        if not api_key:
            continue
        base_url = (
            os.environ.get(p.get("base_url_env", ""), "").strip()
            or p.get("default_base_url", "")
        )
        if not base_url:
            continue
        if p["name"] in by_name:
            existing = by_name[p["name"]]
            for m in p["models"]:
                if m not in existing["models"]:
                    existing["models"].append(m)
            continue
        entry = {
            "name": p["name"],
            "api_key": api_key,
            "base_url": base_url,
            "models": list(p["models"]),
        }
        resolved.append(entry)
        by_name[p["name"]] = entry
    return resolved


# Legacy compatibility shims (kept so other modules importing these don't break)
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# QQ SMTP
SMTP_EMAIL = os.environ.get("SMTP_EMAIL", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
RECEIVER_EMAIL = os.environ.get("RECEIVER_EMAIL", "")
SMTP_HOST = "smtp.qq.com"
SMTP_PORT = 465

# Database & Storage
DATA_DIR = os.environ.get("DATA_DIR", "data")
VIDEO_DIR = os.path.join(DATA_DIR, "videos")
AUDIO_DIR = os.path.join(DATA_DIR, "audio")  # ffmpeg-decoded f32le scratch buffers
DB_PATH = os.environ.get("DB_PATH", os.path.join(DATA_DIR, "icourse.db"))

# Sherpa-onnx ASR model directory.  Default: SenseVoice (zh+en+ja+ko+yue, int8).
# ASR_MODEL_DIR is the new name; SENSEVOICE_MODEL_DIR is the legacy env var
# kept as a fallback so existing CI cache keys keep working.
ASR_MODEL_DIR = os.environ.get(
    "ASR_MODEL_DIR",
    os.environ.get(
        "SENSEVOICE_MODEL_DIR",
        "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
    ),
)
SENSEVOICE_MODEL_DIR = ASR_MODEL_DIR  # alias for any straggler imports
SILERO_VAD_PATH = os.environ.get("SILERO_VAD_PATH", "silero_vad.onnx")

# ASR backend selector — Transcriber dispatches on this.  When changing,
# ASR_MODEL_DIR must point at a matching sherpa-onnx model bundle:
#   sensevoice — sherpa-onnx-sense-voice-* (multi-lang CTC, single model)
#   firered    — sherpa-onnx-fire-red-asr2-ctc-* (CTC, single model.onnx)
#   zipformer  — sherpa-onnx-zipformer-* (transducer, encoder/decoder/joiner)
ASR_BACKEND = os.environ.get("ASR_BACKEND", "sensevoice").strip().lower()
# Inference thread count.  4 fully saturates a 4-vCPU GitHub runner.
ASR_NUM_THREADS = int(os.environ.get("ASR_NUM_THREADS", "4"))

# ── Scheduler concurrency knobs.  All overridable via env. ────────────────
# image_pool: image downloads are tiny and IO-bound, 20 saturates bandwidth
# without hammering the iCourse server.
IMAGE_WORKERS = int(os.environ.get("IMAGE_WORKERS", "20"))
# OCR pool: pool size is the hard ceiling; a fixed BoundedSemaphore(OCR_MAX_TARGET)
# gates live concurrency since RapidOCR is single-threaded CPU-bound.
OCR_MAX_WORKERS = int(os.environ.get("OCR_MAX_WORKERS", "8"))
# Fixed cap — no dynamic CPU-based adjustment.  RapidOCR is single-threaded;
# more than 2 concurrent workers don't increase throughput on 4-core runners.
OCR_MAX_TARGET = int(os.environ.get("OCR_MAX_TARGET", "2"))
# Two concurrent ffmpeg audio extractions: the current lecture being
# transcribed + one pre-decoded for the next lecture.  Bandwidth-fair sharing
# at 20 MB/s split = ~10 MB/s each.
VIDEO_DOWNLOAD_CONCURRENCY = int(
    os.environ.get("VIDEO_DOWNLOAD_CONCURRENCY", "2")
)

# 监控的课程 ID 列表
COURSE_IDS = [
    c.strip()
    for c in os.environ.get("COURSE_IDS", "").split(",")
    if c.strip()
]

# 跳过晚课（第 11 节及以后，或标题含“晚”字样）的课程 ID 列表；留空表示不过滤。
SKIP_EVENING_COURSE_IDS = [
    c.strip()
    for c in os.environ.get("SKIP_EVENING_COURSE_IDS", "").split(",")
    if c.strip()
]

# 是否跳过全校学期课程目录爬取（一次性独立库导课场景设为 1 可节省数分钟）。
SKIP_CATALOG_CRAWL = (
    os.environ.get("SKIP_CATALOG_CRAWL", "").strip().lower()
    in ("1", "true", "yes")
)

# 视频流不可用（No video URL）时是否允许降级：先尝试学校官方字幕接口
# get_transcript()，若仍为空则退回仅基于 PPT OCR 总结（仅在独立导出任务中开启）。
ALLOW_NO_VIDEO_FALLBACK = (
    os.environ.get("ALLOW_NO_VIDEO_FALLBACK", "").strip().lower()
    in ("1", "true", "yes")
)

# 连续总结请求之间的最小冷却秒数（0 表示不限速；独立批量导出设为 65 避开每分钟 TPM 窗口）。
SUMMARIZE_COOLDOWN_SEC = int(
    os.environ.get("SUMMARIZE_COOLDOWN_SEC", "0").strip() or 0
)
# Gemini 模型池的最大重试轮次（0 表示沿用默认；独立批量导出可提高以跨过短时 429/503 波动）。
SUMMARIZE_MAX_PASSES = int(
    os.environ.get("SUMMARIZE_MAX_PASSES", "0").strip() or 0
)

# 板书提取（src/pipeline/board_stage.py）：只对这里列出的课程启用，留空则整个功能关闭。
BOARD_COURSE_IDS = [
    c.strip()
    for c in os.environ.get("BOARD_COURSE_IDS", "").split(",")
    if c.strip()
]
# scripts/board_branch.sh 取回并推送的目录。
BOARD_STORE_DIR = os.environ.get("BOARD_STORE_DIR", os.path.join(DATA_DIR, "boards"))
# 每次运行最多给几节"已有总结但还没并入板书"的课补板书并重写总结；0 表示不补。
BOARD_BACKFILL_PER_RUN = int(os.environ.get("BOARD_BACKFILL_PER_RUN", "").strip() or 0)

# 学期级课程目录爬取（已弃用 — main.py 现在自动发现所有学期）。
# 保留此变量仅用于兼容老部署环境，新部署无需设置。
# 例：CRAWL_TERM=25
CRAWL_TERM = os.environ.get("CRAWL_TERM", "").strip()
