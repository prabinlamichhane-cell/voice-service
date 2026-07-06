"""Runtime settings from env (prefix VOICE_SERVICE_) + optional .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT = Path(__file__).resolve().parents[3]  # repo root


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VOICE_SERVICE_",
        env_file=".env",
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    log_json: bool = True

    # Paths
    models_dir: Path = _ROOT / "models"
    engines_config: Path = _ROOT / "config" / "engines.yaml"

    # Engines
    use_fake_engines: bool = False  # dev/test without models

    # Limits
    max_upload_mb: int = 25

    # Security
    require_auth: bool = False
    api_keys: list[str] = Field(default_factory=list)

    def resolve_model_path(self, rel: str | Path) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.models_dir / p


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
