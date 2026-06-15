"""
config.py — Central configuration for PolicyPulse RAG system.

All tunable hyperparameters live here so the rest of the codebase
stays clean. When deploying to production, swap these with env vars
or a Pydantic Settings model reading from a .env file.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.resolve()

DOCS_DIR = BASE_DIR / "data" / "sample_docs"
CHROMA_PERSIST_DIR = BASE_DIR / "chroma_db"
LOG_DIR = BASE_DIR / "logs"

# Ensure runtime directories exist
for _dir in [DOCS_DIR, CHROMA_PERSIST_DIR, LOG_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# LLM settings
# ---------------------------------------------------------------------------

# GPT-4o-mini gives a good balance of quality and cost for RAG workloads.
# Switch to "gpt-4o" only if answer quality needs a boost and budget allows.
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL: str = "gpt-4o-mini"

# Temperature 0.2 keeps answers grounded. Higher values make the model more
# creative but also more likely to hallucinate details not in the retrieved
# context — bad for a policy Q&A system.
LLM_TEMPERATURE: float = 0.2

LLM_MAX_TOKENS: int = 1024

# ---------------------------------------------------------------------------
# Embedding settings
# ---------------------------------------------------------------------------

EMBEDDING_MODEL: str = "text-embedding-3-small"

# ---------------------------------------------------------------------------
# Chunking settings
# ---------------------------------------------------------------------------

# 800 tokens balances enough context per chunk vs. retrieval precision.
# Policy documents tend to have dense paragraphs, so going below ~600 often
# splits a single policy point across two chunks, hurting retrieval quality.
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150  # ~18% overlap keeps cross-boundary context intact

# Number of parent characters stored for the parent-child splitter.
# Parents are stored for context expansion at answer-time (not retrieval).
PARENT_CHUNK_SIZE: int = 2000

# ---------------------------------------------------------------------------
# ChromaDB settings
# ---------------------------------------------------------------------------

CHROMA_COLLECTION_NAME: str = "policypulse_docs"

# ---------------------------------------------------------------------------
# Retrieval settings
# ---------------------------------------------------------------------------

# How many chunks to pull from the vector store before re-ranking.
# Fetching more than we need gives the reranker room to work with.
TOP_K_RETRIEVAL: int = 6

# Final number of chunks passed to the LLM. Keeping this at 3-4 limits
# prompt size and reduces the chance of irrelevant context confusing the model.
TOP_K_FINAL: int = 3

# ---------------------------------------------------------------------------
# RBAC — security clearance levels and role permissions
# ---------------------------------------------------------------------------

# Each document chunk is tagged with one of these clearance levels.
CLEARANCE_LEVELS = ["public", "internal", "hr_only"]

# Maps a user role → the set of clearance levels they're allowed to see.
# A "regular_employee" can read public and internal docs but NOT hr_only
# (which contains salary bands, PIPs, disciplinary records, etc.).
ROLE_PERMISSIONS: dict[str, list[str]] = {
    "guest":            ["public"],
    "regular_employee": ["public", "internal"],
    "hr_staff":         ["public", "internal", "hr_only"],
    "admin":            ["public", "internal", "hr_only"],
}

# ---------------------------------------------------------------------------
# Logging settings
# ---------------------------------------------------------------------------

LOG_LEVEL: str = "INFO"
LOG_FILE: Path = LOG_DIR / "policypulse.log"
