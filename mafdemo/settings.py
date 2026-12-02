"""Application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

ApprovalMode = Literal["always_require", "never_require"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _read_secret_file(path_value: str) -> str | None:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        secret = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return secret or None


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    api_key: str | None
    model: str
    base_url: str
    provider: str
    sandbox_approval: ApprovalMode
    max_rounds: int
    reasoning_effort: str = "none"

    @classmethod
    def from_env(cls) -> Settings:
        require_approval = _env_bool("SANDBOX_REQUIRE_APPROVAL", True)
        base_url = (
            os.getenv("DEEPSEEK_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_DEEPSEEK_BASE_URL
        ).rstrip("/")
        key_file = os.getenv("DEEPSEEK_API_KEY_FILE", "deepseek_api_key")
        api_key = _read_secret_file(key_file)
        if not api_key:
            api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        return cls(
            api_key=api_key,
            model=os.getenv("DEEPSEEK_MODEL") or os.getenv("OPENAI_MODEL") or "deepseek-flash",
            base_url=base_url,
            provider="deepseek" if "deepseek.com" in base_url else "openai-compatible",
            sandbox_approval="always_require" if require_approval else "never_require",
            max_rounds=max(2, int(os.getenv("GROUP_CHAT_MAX_ROUNDS", "10"))),
            reasoning_effort=os.getenv("DEEPSEEK_REASONING_EFFORT", "none"),
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

