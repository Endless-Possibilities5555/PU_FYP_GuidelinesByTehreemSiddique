"""Settings from environment variables or Streamlit Secrets."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def get_secret(key: str, default: str = "") -> str:
    if os.environ.get(key):
        return os.environ[key]
    try:
        import streamlit as st
        return str(st.secrets.get(key, default))
    except Exception:  # no secrets file (Colab, tests)
        return default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    groq_validator_model: str
    folder_id: str
    folder_name: str
    snapshot_file_id: str
    admin_password: str
    index_dir: Path
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    similarity_threshold: float
    request_timeout: float


def load_settings() -> Settings:
    s = Settings(
        groq_api_key=get_secret("GROQ_API_KEY"),
        groq_model=get_secret("GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_validator_model=get_secret("GROQ_VALIDATOR_MODEL", "openai/gpt-oss-20b"),
        folder_id=get_secret("DRIVE_FOLDER_ID"),
        folder_name=get_secret("DRIVE_FOLDER_NAME", "PU_FYP_guidelines"),
        snapshot_file_id=get_secret("INDEX_SNAPSHOT_FILE_ID"),
        admin_password=get_secret("ADMIN_PASSWORD"),
        index_dir=Path(get_secret("INDEX_DIR", "data/faiss_index")),
        embedding_model=get_secret("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        chunk_size=int(get_secret("CHUNK_SIZE", "800")),
        chunk_overlap=int(get_secret("CHUNK_OVERLAP", "150")),
        top_k=int(get_secret("TOP_K", "5")),
        similarity_threshold=float(get_secret("SIMILARITY_THRESHOLD", "0.30")),
        request_timeout=float(get_secret("REQUEST_TIMEOUT", "30")),
    )
    if not 0 <= s.chunk_overlap < s.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be at least 0 and smaller than CHUNK_SIZE.")
    if s.top_k < 1:
        raise ValueError("TOP_K must be at least 1.")
    return s
