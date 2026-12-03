from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SAMPLE_SECRET_PREFIX = "dev-only-secret"

# Where the PyTorch training project writes its runs. It lives in this
# repository at research/, so the default is derived from the repo root rather
# than hard-coded -- it is correct wherever the repository is cloned. The
# container overrides it with P8_RUNS_DIR pointing at a mounted volume.
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUNS_DIR = REPO_ROOT / "research" / "runs"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "p8-dashboard API"
    environment: Literal["development", "production"] = "development"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "p8dashboard"
    postgres_user: str = "postgres"
    postgres_password: str = ""
    # libpq-style sslmode; Azure Database for PostgreSQL requires "require" (or stricter).
    postgres_sslmode: Literal["disable", "allow", "prefer", "require", "verify-ca", "verify-full"] = "prefer"

    jwt_secret_key: str = Field(min_length=32)
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    cookie_name: str = "access_token"
    cookie_secure: bool = False
    cookie_samesite: Literal["lax", "strict", "none"] = "lax"

    first_admin_email: str = ""
    first_admin_password: str = ""
    first_admin_name: str = "Administrator"

    # Public self-signup at POST /api/auth/register. Set false so only admins can create users.
    allow_registration: bool = True

    # --- P8 training artefacts ---------------------------------------------
    # One sub-directory per run. Read-only, on request, with a short cache;
    # overridable by the P8_RUNS_DIR env var so the container can point at a
    # mounted volume instead of the developer's local checkout.
    p8_runs_dir: Path = DEFAULT_RUNS_DIR
    p8_cache_seconds: float = Field(15.0, ge=0)

    @field_validator("p8_runs_dir", mode="before")
    @classmethod
    def _blank_runs_dir_is_default(cls, value):
        """An empty P8_RUNS_DIR means "use the default", not "the current directory"."""
        return DEFAULT_RUNS_DIR if isinstance(value, str) and not value.strip() else value

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000"

    @model_validator(mode="after")
    def _reject_sample_secret_in_production(self) -> "Settings":
        if self.environment == "production" and self.jwt_secret_key.startswith(SAMPLE_SECRET_PREFIX):
            raise ValueError("JWT_SECRET_KEY is still the sample value; generate a real one for production")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from the environment / .env
