"""
ingest.py — Document ingestion pipeline for PolicyPulse.

Responsibilities:
  1. Load PDF / TXT / DOCX files from a source directory.
  2. Attach security_clearance metadata to every document.
  3. Split documents using a Parent-Child strategy:
       - Large "parent" chunks preserve surrounding context.
       - Small "child" chunks are what actually get embedded and retrieved.
     This beats naive fixed-size splitting for policy docs where a single
     regulation can span multiple paragraphs.
  4. Generate embeddings and persist chunks to ChromaDB.

Usage:
    python ingest.py --docs_dir ./data/sample_docs
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

import config
from logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

# In a real system this mapping would live in a database or a sidecar
# metadata JSON file alongside each document. For the portfolio demo we
# drive it from a simple dict keyed on filename stem.
_CLEARANCE_MAP: dict[str, str] = {
    # Public-facing policy documents
    "acceptable_use_policy":   "public",
    "remote_work_policy":      "public",
    "code_of_conduct":         "public",
    # Internal operational docs
    "it_security_guidelines":  "internal",
    "data_retention_policy":   "internal",
    "expense_reimbursement":   "internal",
    # HR-restricted documents
    "compensation_bands":      "hr_only",
    "performance_review_sop":  "hr_only",
    "disciplinary_procedures": "hr_only",
}

_DEFAULT_CLEARANCE = "internal"  # safe fallback for unclassified files


def _resolve_clearance(file_path: Path) -> str:
    """
    Derive the security clearance level from the filename stem.

    Falls back to _DEFAULT_CLEARANCE if the file isn't explicitly mapped,
    so new documents are never accidentally exposed as "public".
    """
    stem = file_path.stem.lower().replace(" ", "_").replace("-", "_")
    clearance = _CLEARANCE_MAP.get(stem, _DEFAULT_CLEARANCE)
    log.info("Resolved clearance '%s' for file: %s", clearance, file_path.name)
    return clearance


def _stable_doc_id(content: str, metadata: dict[str, Any]) -> str:
    """
    Generate a deterministic chunk ID from content + metadata.

    Using a content hash as the Chroma document ID means re-ingesting
    the same file is idempotent — Chroma will upsert, not duplicate.
    """
    raw = content + json.dumps(metadata, sort_keys=True)
    return hashlib.md5(raw.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _get_loader(file_path: Path):
    """Return the appropriate LangChain loader for a given file extension."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return PyPDFLoader(str(file_path))
    elif ext == ".txt":
        # autodetect=False avoids chardet overhead on simple policy text files
        return TextLoader(str(file_path), autodetect_encoding=True)
    elif ext in {".docx", ".doc"}:
        return UnstructuredWordDocumentLoader(str(file_path))
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def load_documents(docs_dir: Path) -> list[Document]:
    """
    Load all supported documents from docs_dir and attach security metadata.

    Returns a flat list of LangChain Document objects, one per page/section
    (pre-split by the loader itself). Chunking happens in the next stage.
    """
    supported_exts = ["**/*.pdf", "**/*.txt", "**/*.docx"]
    raw_docs: list[Document] = []

    for pattern in supported_exts:
        for file_path in docs_dir.glob(pattern):
            try:
                loader = _get_loader(file_path)
                pages = loader.load()

                clearance = _resolve_clearance(file_path)

                for page in pages:
                    page.metadata["source"] = str(file_path.name)
                    page.metadata["security_clearance"] = clearance
                    page.metadata["ingested_at"] = int(time.time())

                raw_docs.extend(pages)
                log.info("Loaded %d page(s) from '%s'", len(pages), file_path.name)

            except Exception as exc:
                # Log and skip rather than crashing the entire pipeline on
                # a single corrupt or password-protected file.
                log.error("Failed to load '%s': %s", file_path.name, exc)

    log.info("Total pages loaded: %d", len(raw_docs))
    return raw_docs


# ---------------------------------------------------------------------------
# Chunking  — Parent-Child strategy
# ---------------------------------------------------------------------------

def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Apply a two-level Parent-Child chunking strategy.

    Why Parent-Child?
    - Large parent chunks (PARENT_CHUNK_SIZE) preserve the full policy context.
    - Small child chunks (CHUNK_SIZE) are what gets embedded, keeping the
      embedding dense and semantically precise.
    - At query time, we retrieve child chunks but can optionally expand to
      the parent for the LLM prompt (see retriever.py).

    For this implementation we store child chunks in Chroma and attach
    parent_id metadata so the retriever can fetch the parent text from a
    simple in-memory dict (or a secondary Chroma collection in production).
    """
    # Parent splitter — these chunks won't be embedded, just stored for
    # context expansion. Larger separator list means fewer mid-sentence cuts.
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.PARENT_CHUNK_SIZE,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    # Child splitter — these get embedded. Smaller size = denser, more
    # semantically focused vectors → better cosine similarity scores.
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    child_chunks: list[Document] = []

    for doc in documents:
        parents = parent_splitter.split_documents([doc])

        for p_idx, parent in enumerate(parents):
            parent_id = _stable_doc_id(
                parent.page_content, {"idx": p_idx, **parent.metadata}
            )

            children = child_splitter.split_documents([parent])

            for child in children:
                # Carry forward all parent metadata (incl. security_clearance)
                # and add a pointer back to the parent chunk.
                child.metadata = {
                    **parent.metadata,
                    "parent_id": parent_id,
                    "parent_preview": parent.page_content[:200],
                }
                child_chunks.append(child)

    log.info(
        "Chunking complete: %d documents → %d child chunks",
        len(documents),
        len(child_chunks),
    )
    return child_chunks


# ---------------------------------------------------------------------------
# Embedding + persistence
# ---------------------------------------------------------------------------

def build_vectorstore(chunks: list[Document]) -> Chroma:
    """
    Embed child chunks and persist them to ChromaDB.

    text-embedding-3-small is used over ada-002 because it's cheaper,
    faster, and outperforms ada-002 on most retrieval benchmarks as of 2024.
    """
    if not config.OPENAI_API_KEY:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Export it before running ingest."
        )

    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY,
    )

    ids = [_stable_doc_id(c.page_content, c.metadata) for c in chunks]

    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            ids=ids,
            collection_name=config.CHROMA_COLLECTION_NAME,
            persist_directory=str(config.CHROMA_PERSIST_DIR),
        )
        log.info(
            "Vectorstore built with %d chunks → persisted at '%s'",
            len(chunks),
            config.CHROMA_PERSIST_DIR,
        )
        return vectorstore

    except Exception as exc:
        log.error("Failed to build vectorstore: %s", exc)
        raise


# ---------------------------------------------------------------------------
# Evaluation hook — retrieval coverage
# ---------------------------------------------------------------------------

def log_ingestion_stats(chunks: list[Document]) -> None:
    """
    Log a breakdown of chunk counts per security clearance level.

    This is an evaluation hook — in production you'd push these numbers
    to a metrics store (e.g., MLflow, Weights & Biases, or a simple
    Prometheus counter) to track dataset coverage over time.
    """
    from collections import Counter

    clearance_counts = Counter(
        c.metadata.get("security_clearance", "unknown") for c in chunks
    )
    source_counts = Counter(
        c.metadata.get("source", "unknown") for c in chunks
    )

    log.info("--- Ingestion Stats ---")
    log.info("Chunks by clearance: %s", dict(clearance_counts))
    log.info("Chunks by source:    %s", dict(source_counts))
    log.info("Total chunks:        %d", len(chunks))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def run_ingestion(docs_dir: Path) -> None:
    """Full ingestion pipeline: load → chunk → embed → persist."""
    log.info("Starting ingestion pipeline for directory: %s", docs_dir)

    documents = load_documents(docs_dir)
    if not documents:
        log.warning("No documents found in '%s'. Aborting.", docs_dir)
        return

    chunks = chunk_documents(documents)
    log_ingestion_stats(chunks)
    build_vectorstore(chunks)

    log.info("Ingestion pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PolicyPulse document ingestion")
    parser.add_argument(
        "--docs_dir",
        type=Path,
        default=config.DOCS_DIR,
        help="Directory containing policy documents to ingest.",
    )
    args = parser.parse_args()
    run_ingestion(args.docs_dir)
