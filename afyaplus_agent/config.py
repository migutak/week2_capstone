"""Central configuration. Every tunable lives here so design choices are auditable."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- Models -----------------------------------------------------------------
CHAT_MODEL: str = os.getenv("AFYA_CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL: str = os.getenv("AFYA_EMBED_MODEL", "text-embedding-3-small")
TEMPERATURE: float = 0.0  # deterministic, auditable answers

# --- Paths ------------------------------------------------------------------
KNOWLEDGE_DIR: Path = PROJECT_ROOT / "knowledge_manual"
STORAGE_DIR: Path = PROJECT_ROOT / "storage"
LOG_DIR: Path = PROJECT_ROOT / "logs"
AUDIT_LOG: Path = LOG_DIR / "audit.jsonl"

# --- RAG --------------------------------------------------------------------
SEMANTIC_BREAKPOINT_PERCENTILE: int = 90  # lower = more, smaller chunks
SEMANTIC_BUFFER_SIZE: int = 1  # sentences grouped when comparing embeddings
TOP_K: int = 4  # candidate chunks per query
SIMILARITY_CUTOFF: float = 0.35  # chunks scoring below this are discarded
MAX_CHUNK_CHARS: int = 1500  # hard cap per chunk returned to the model

# --- Token management -------------------------------------------------------
HISTORY_TOKEN_BUDGET: int = 3000  # conversation history sent to the model per call
MAX_MODEL_CALLS_PER_TURN: int = 6  # stops runaway tool loops
