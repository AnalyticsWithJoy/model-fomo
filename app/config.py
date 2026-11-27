"""Runtime configuration, loaded from environment variables and models.yaml."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Root of the repository, used to locate models.yaml
ROOT = Path(__file__).resolve().parent.parent

# Model ids containing these are not chat models (embeddings, rerankers, image, speech, video):
# they cannot answer a prompt, so they are never offered as candidates.
NON_CHAT_PATTERNS = ("embed", "bge", "e5-", "gte-", "mini-lm", "mpnet", "rerank", "typesafe",
                     "image", "stable-diffusion", "tts", "t2v", "wan2")


@dataclass
class ModelInfo:
    """Static metadata for one model; prices are USD per 1M tokens and may be unknown."""

    id: str
    label: str
    family: str = "unknown"
    input_price: float | None = None   # USD per 1M input tokens (None = not configured)
    output_price: float | None = None  # USD per 1M output tokens (None = not configured)
    api: str = "auto"                  # "chat", "responses" or "auto" (detect on first call)
    reasoning: bool = False            # reasoning model: needs a larger token budget, no temperature
    default: bool = False              # pre-selected in the UI (the recommended lineup)


@dataclass
class Settings:
    """All settings the app needs, with safe defaults for local runs."""

    base_url: str = "https://inference.do-ai.run/v1"
    api_key: str = ""
    judge_model: str = ""
    embedding_model: str = ""
    router_model: str = "router:general"
    request_timeout_s: float = 180.0   # per model call; slow reasoning models writing ~8k tokens need 2 min+
    max_models: int = 6
    db_path: str = "fomo.db"
    check_access: bool = False         # at startup, find models this account/key cannot use (tiny calls)
    synthesis_model: str = ""          # writes the combined answer; defaults to the judge model
    quality_margin: float = 0.5        # judge points within which a cheaper model counts as "as good"
    judge_answer_chars: int = 6000     # each answer is cut to this length before judging (bounds judge cost)
    reasoning_min_tokens: int = 8192   # reasoning models spend output tokens on thinking first
    retry_delay_s: float = 1.5         # wait before the single retry of a temporary error (429, 5xx)
    models: list[ModelInfo] = field(default_factory=list)


def is_chat_model(model_id: str) -> bool:
    """True if the model can answer a prompt (it is not an embedding, image, speech or video model)."""
    return not any(p in model_id.lower() for p in NON_CHAT_PATTERNS)


def _load_models(path: Path) -> list[ModelInfo]:
    """Read the curated model catalog (labels, families, prices) from YAML."""
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text()) or {}
    return [ModelInfo(**m) for m in raw.get("models", [])]


def load_settings() -> Settings:
    """Build Settings from env vars; models.yaml supplies the curated catalog."""
    return Settings(
        base_url=os.getenv("DO_INFERENCE_BASE_URL", "https://inference.do-ai.run/v1").rstrip("/"),
        api_key=os.getenv("MODEL_ACCESS_KEY", ""),
        judge_model=os.getenv("JUDGE_MODEL", ""),
        embedding_model=os.getenv("EMBEDDING_MODEL", ""),
        router_model=os.getenv("ROUTER_MODEL", "router:general"),
        request_timeout_s=float(os.getenv("REQUEST_TIMEOUT_S", "180")),
        max_models=int(os.getenv("MAX_MODELS", "6")),
        db_path=os.getenv("DB_PATH", "fomo.db"),
        check_access=os.getenv("CHECK_ACCESS", "true").lower() in ("1", "true", "yes"),
        synthesis_model=os.getenv("SYNTHESIS_MODEL", ""),
        quality_margin=float(os.getenv("QUALITY_MARGIN", "0.5")),
        judge_answer_chars=int(os.getenv("JUDGE_ANSWER_CHARS", "6000")),
        reasoning_min_tokens=int(os.getenv("REASONING_MIN_TOKENS", "8192")),
        retry_delay_s=float(os.getenv("RETRY_DELAY_S", "1.5")),
        models=_load_models(Path(os.getenv("MODELS_FILE", str(ROOT / "models.yaml")))),
    )
