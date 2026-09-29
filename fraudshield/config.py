from dataclasses import dataclass, field
from os import getenv
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def setting(name: str, default: str = "") -> str:
    return getenv(f"FRAUDSHIELD_{name}", default)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: setting("DATABASE_URL", "sqlite:///fraudshield.db"))
    model_dir: Path = field(default_factory=lambda: Path(setting("MODEL_DIR", "artifacts")))
    report_dir: Path = field(default_factory=lambda: Path(setting("REPORT_DIR", "reports/dev")))
    mlflow_uri: str = field(default_factory=lambda: setting("MLFLOW_URI", "sqlite:///mlflow.db"))
    redis_url: str = field(default_factory=lambda: setting("REDIS_URL"))
    history_ttl: int = field(default_factory=lambda: int(setting("HISTORY_TTL", "1800")))
    require_auth: bool = field(default_factory=lambda: setting("REQUIRE_AUTH", "0") == "1")
    admin_key: str = field(default_factory=lambda: setting("ADMIN_KEY"))
    operator_key: str = field(default_factory=lambda: setting("OPERATOR_KEY"))
    cors_origins: str = field(
        default_factory=lambda: setting("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173")
    )
