from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv_if_present(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class AppSettings:
    ner_model_dir: Path
    schema_path: Path
    concept_index_dir: Path
    max_seq_length: int
    default_top_k: int
    api_host: str
    api_port: int


def get_settings() -> AppSettings:
    _load_dotenv_if_present()
    return AppSettings(
        ner_model_dir=Path(os.getenv("NER_MODEL_DIR", "artifacts/banglabert-ner/best_model")),
        schema_path=Path(os.getenv("LABEL_SCHEMA_PATH", "data/processed/label_schema.json")),
        concept_index_dir=Path(os.getenv("CONCEPT_INDEX_DIR", "artifacts/concept_index")),
        max_seq_length=int(os.getenv("MAX_SEQ_LENGTH", "128")),
        default_top_k=int(os.getenv("DEFAULT_TOP_K", "3")),
        api_host=os.getenv("API_HOST", "0.0.0.0"),
        api_port=int(os.getenv("API_PORT", "8000")),
    )
