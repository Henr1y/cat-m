from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LLM_ROOT = PROJECT_ROOT.parent
PROJECT_VERSION = "5.0.0"

# The pilot uses only its own configuration and the process environment.
for key, value in dotenv_values(PROJECT_ROOT / ".env").items():
    if value is not None and value.strip():
        os.environ[key] = value.strip()


DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
KNOWLEDGE_ROOT = DATA_ROOT / "knowledge"
KG_ROOT = DATA_ROOT / "kg"
CATALOG_ROOT = DATA_ROOT / "catalog"
SAMPLE_ROOT = DATA_ROOT / "samples"


def env_path(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default))).expanduser().resolve()


AAGNET_ROOT = env_path("AAGNET_PROJECT_ROOT", PROJECT_ROOT / "external" / "AAGNet")
AAGNET_WEIGHTS = env_path(
    "AAGNET_WEIGHTS", AAGNET_ROOT / "weights" / "weight_on_MFInstseg.pth"
)

SMS_RANDOM_SEED = int(os.getenv("SMS_RANDOM_SEED", "20260806"))
SMS_MAX_VISUAL_MAGNIFICATION = float(os.getenv("SMS_MAX_VISUAL_MAGNIFICATION", "200"))
SMS_CLOSED_LOOP_MAX_ITERATIONS = int(os.getenv("SMS_CLOSED_LOOP_MAX_ITERATIONS", "0"))
SMS_CLOSED_LOOP_TARGET_CONFORMANCE = float(
    os.getenv("SMS_CLOSED_LOOP_TARGET_CONFORMANCE", "1.0")
)
AP242_MAX_FILE_MIB = int(os.getenv("AP242_MAX_FILE_MIB", "500"))
AAGNET_INSTANCE_THRESHOLD = float(os.getenv("AAGNET_INSTANCE_THRESHOLD", "0.95"))
AAGNET_MIN_CONFIDENCE = float(os.getenv("AAGNET_MIN_CONFIDENCE", "0.65"))
AAGNET_MAX_INSTANCE_FACE_RATIO = float(
    os.getenv("AAGNET_MAX_INSTANCE_FACE_RATIO", "0.45")
)
FEATURE_CONSOLIDATION_AFFINITY = float(
    os.getenv("FEATURE_CONSOLIDATION_AFFINITY", "0.50")
)


PROVIDER_ORDER = (
    "deepseek",
    "ark_deepseek",
    "openai",
    "qwen",
    "gemini",
    "doubao",
    "openrouter",
    "local_ollama",
)


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    model: str
    api_key: str
    api_style: str = "chat_completions"
    display_label: str = ""

    @property
    def ready(self) -> bool:
        if self.name == "local_ollama":
            enabled = os.getenv("LOCAL_LLM_ENABLED", "0").strip().lower() in {"1", "true", "yes"}
            return enabled and bool(self.base_url.strip())
        value = self.api_key.strip()
        return bool(value and value.lower() not in {"xxx", "your-api-key-here", "sk-xxx", "none"})


def _provider(name: str) -> ProviderConfig:
    presets = {
        "deepseek": ProviderConfig(
            "deepseek",
            os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
            os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
            os.getenv("DEEPSEEK_API_KEY", ""),
            "chat_completions",
            "DeepSeek Official",
        ),
        "ark_deepseek": ProviderConfig(
            "ark_deepseek",
            os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/"),
            os.getenv("ARK_DEEPSEEK_MODEL", "deepseek-v4.1-flash"),
            os.getenv("ARK_API_KEY", ""),
            "responses",
            "Volcano Ark (DeepSeek)",
        ),
        "openai": ProviderConfig(
            "openai",
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            os.getenv("OPENAI_MODEL", "gpt-4o"),
            os.getenv("OPENAI_API_KEY", ""),
            "chat_completions",
            "OpenAI (GPT-4o / GPT-4.1)",
        ),
        "qwen": ProviderConfig(
            "qwen",
            os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/"),
            os.getenv("QWEN_MODEL", "qwen-max"),
            os.getenv("QWEN_API_KEY", "") or os.getenv("DASHSCOPE_API_KEY", ""),
            "chat_completions",
            "Alibaba Qwen (DashScope)",
        ),
        "gemini": ProviderConfig(
            "gemini",
            os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai").rstrip("/"),
            os.getenv("GEMINI_MODEL", "gemini-2.5-pro"),
            os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", ""),
            "chat_completions",
            "Google Gemini",
        ),
        "doubao": ProviderConfig(
            "doubao",
            os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/"),
            os.getenv("DOUBAO_MODEL", "doubao-seed-2-0-pro-260215"),
            os.getenv("ARK_API_KEY", ""),
            "chat_completions",
            "Volcano Ark (Doubao)",
        ),
        "openrouter": ProviderConfig(
            "openrouter",
            os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
            os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            os.getenv("OPENROUTER_API_KEY", ""),
            "chat_completions",
            "OpenRouter",
        ),
        "local_ollama": ProviderConfig(
            "local_ollama",
            os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/"),
            os.getenv("LOCAL_LLM_MODEL", "qwen2.5:14b"),
            os.getenv("LOCAL_LLM_API_KEY", "ollama"),
            "chat_completions",
            "Local Open-Source LLM (Ollama/vLLM)",
        ),
    }
    if name not in presets:
        raise ValueError(f"Unknown LLM provider: {name}. Supported: {', '.join(presets)}")
    return presets[name]


def resolve_provider(requested: str | None = None) -> ProviderConfig | None:
    name = (requested or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    if name != "auto":
        selected = _provider(name)
        return selected if selected.ready else None
    for candidate in ("ark_deepseek", "deepseek", "openai", "qwen", "gemini", "doubao", "openrouter", "local_ollama"):
        selected = _provider(candidate)
        if selected.ready:
            return selected
    return None


def list_provider_statuses() -> list[dict[str, Any]]:
    """Return safe, credential-free provider availability records for UI & benchmarks."""
    active = resolve_provider()
    rows = []
    for name in PROVIDER_ORDER:
        cfg = _provider(name)
        rows.append(
            {
                "name": cfg.name,
                "label": cfg.display_label or cfg.name,
                "model": cfg.model,
                "base_url": cfg.base_url,
                "api_style": cfg.api_style,
                "ready": cfg.ready,
                "is_default_active": bool(active and active.name == cfg.name),
            }
        )
    return rows


def ensure_project_dirs() -> None:
    for path in (DATA_ROOT, OUTPUT_ROOT, KNOWLEDGE_ROOT, KG_ROOT, CATALOG_ROOT, SAMPLE_ROOT):
        path.mkdir(parents=True, exist_ok=True)
