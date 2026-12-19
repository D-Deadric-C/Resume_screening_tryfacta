"""Central settings. Every value can be overridden by an env var or the .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql+psycopg://screening:screening@localhost:5433/screening"
    vault_key: str = ""
    model_cache_dir: str = str(ROOT / ".model_cache")   # embedding model files (baked in at build)

    @field_validator("database_url")
    @classmethod
    def _psycopg_driver(cls, v: str) -> str:
        # Hosts (Render, Heroku...) give postgres:// or postgresql://; SQLAlchemy needs the driver.
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                return "postgresql+psycopg://" + v[len(prefix):]
        return v

    embedding_backend: str = "fastembed"          # "fastembed" | "hash"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    llm_enabled: bool = True
    llm_model: str = "gemini-3.5-flash-lite"
    gemini_api_key: str = ""
    llm_max_workers: int = 3
    llm_max_wait_s: float = 25    # per candidate; over budget -> rubric fallback (keeps demos fast)
    llm_top_n: int = 50          # LLM reviews the top N of the shortlist (50 = whole shortlist)

    w_llm: float = 0.4
    w_semantic: float = 0.4
    w_verification: float = 0.2

    # chunking
    max_chunk_tokens: int = 400

    # shortlist k = clamp(slots * k_multiplier, k_min, k_max)
    k_multiplier: int = 10
    k_min: int = 20
    k_max: int = 50

    verify_online: bool = False
    leie_csv_path: str = "sample_data/leie_demo.csv"
    license_expiry_warn_days: int = 60


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_vault_key() -> bytes:
    """Return the Fernet key. In dev, auto-create one in .vault_key (never commit it)."""
    s = get_settings()
    if s.vault_key:
        return s.vault_key.encode()
    key_file = ROOT / ".vault_key"
    if not key_file.exists():
        from cryptography.fernet import Fernet

        key_file.write_text(Fernet.generate_key().decode())
        key_file.chmod(0o600)
    return key_file.read_text().strip().encode()
