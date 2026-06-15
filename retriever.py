"""
retriever.py — RBAC-aware retrieval layer for PolicyPulse.

Responsibilities:
  1. Load the persisted ChromaDB vectorstore.
  2. Enforce Role-Based Access Control by translating a user_role into
     a set of allowed security_clearance values and injecting them as a
     ChromaDB metadata filter ($in operator).
  3. Perform vector similarity search against only the permitted chunks.
  4. Optionally expand retrieved child chunks to their parent context.
  5. Log retrieval evaluation metrics (hit rate, k-coverage).

Design decision: RBAC is enforced at the *retriever* level, not the
LLM level. Never rely on the LLM to "decide" what a user should see —
that's trivially bypassable via prompt injection. The metadata filter
is applied before any vector math happens, so unauthorized chunks are
never even scored.
"""

from __future__ import annotations

from typing import Optional

from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

import config
from logger import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Vectorstore loader  (cached at module level to avoid re-loading on every query)
# ---------------------------------------------------------------------------

_vectorstore_cache: Optional[Chroma] = None


def _load_vectorstore() -> Chroma:
    """
    Load (or return cached) ChromaDB vectorstore.

    We cache the Chroma client in a module-level variable because
    initializing the client on every query adds ~200-400 ms of overhead
    from disk I/O and collection metadata reads — noticeable at query time.
    """
    global _vectorstore_cache

    if _vectorstore_cache is not None:
        return _vectorstore_cache

    if not config.OPENAI_API_KEY:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY,
    )

    try:
        _vectorstore_cache = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(config.CHROMA_PERSIST_DIR),
        )
        log.info(
            "Vectorstore loaded from '%s' (collection: %s)",
            config.CHROMA_PERSIST_DIR,
            config.CHROMA_COLLECTION_NAME,
        )
    except Exception as exc:
        log.error("Could not load vectorstore: %s", exc)
        raise

    return _vectorstore_cache


# ---------------------------------------------------------------------------
# RBAC helpers
# ---------------------------------------------------------------------------

def _get_allowed_clearances(user_role: str) -> list[str]:
    """
    Translate a user role into its permitted clearance levels.

    Raises ValueError for unknown roles so callers can surface a clean
    error rather than silently returning zero results.
    """
    if user_role not in config.ROLE_PERMISSIONS:
        raise ValueError(
            f"Unknown user role: '{user_role}'. "
            f"Valid roles: {list(config.ROLE_PERMISSIONS.keys())}"
        )
    allowed = config.ROLE_PERMISSIONS[user_role]
    log.info("Role '%s' granted access to clearances: %s", user_role, allowed)
    return allowed


def _build_chroma_filter(allowed_clearances: list[str]) -> dict:
    """
    Build a ChromaDB where-filter dict for the allowed clearance levels.

    ChromaDB uses MongoDB-style operators. The $in operator checks that
    the metadata field value is within our allowed set. This filter runs
    *before* vector scoring, meaning unauthorized chunks are fully excluded
    from the ANN index scan — not just filtered out post-retrieval.

    Single-value optimisation: Chroma requires plain equality (not $in)
    when there's only one allowed value, otherwise it throws a validation
    error. We handle that edge case here.
    """
    if len(allowed_clearances) == 1:
        return {"security_clearance": {"$eq": allowed_clearances[0]}}
    return {"security_clearance": {"$in": allowed_clearances}}


# ---------------------------------------------------------------------------
# Parent-context expansion
# ---------------------------------------------------------------------------

def _expand_to_parent(chunks: list[Document]) -> list[Document]:
    """
    Replace child chunk content with its parent_preview where available.

    The parent preview gives the LLM a wider context window around the
    retrieved passage without re-querying the vector store. In production
    you'd fetch the full parent chunk from a secondary store; for this
    demo the 200-char preview stored in metadata is sufficient to show
    the pattern.
    """
    expanded: list[Document] = []
    for chunk in chunks:
        preview = chunk.metadata.get("parent_preview")
        if preview and len(preview) > len(chunk.page_content):
            expanded_doc = Document(
                page_content=preview,
                metadata=chunk.metadata,
            )
            expanded.append(expanded_doc)
        else:
            expanded.append(chunk)
    return expanded


# ---------------------------------------------------------------------------
# Core retrieval function
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    user_role: str,
    top_k: int = config.TOP_K_RETRIEVAL,
    expand_context: bool = True,
) -> list[Document]:
    """
    Retrieve the most relevant document chunks for *query* that the
    given *user_role* is authorised to see.

    Args:
        query:          Natural language user question.
        user_role:      One of the keys in config.ROLE_PERMISSIONS.
        top_k:          Number of chunks to retrieve from ChromaDB.
        expand_context: If True, swap child content with parent_preview
                        to give the LLM broader context.

    Returns:
        List of authorised, relevant Document chunks (≤ top_k).

    Raises:
        ValueError:       If user_role is not recognised.
        EnvironmentError: If the vectorstore can't be loaded.
    """
    log.info(
        "Retrieval request | role='%s' | top_k=%d | query='%.80s...'",
        user_role,
        top_k,
        query,
    )

    allowed_clearances = _get_allowed_clearances(user_role)
    where_filter = _build_chroma_filter(allowed_clearances)

    vectorstore = _load_vectorstore()

    try:
        results: list[tuple[Document, float]] = (
            vectorstore.similarity_search_with_relevance_scores(
                query=query,
                k=top_k,
                filter=where_filter,
            )
        )
    except Exception as exc:
        log.error("Vector search failed: %s", exc)
        raise

    # Unpack (doc, score) tuples and attach the score for eval logging
    retrieved_docs: list[Document] = []
    for doc, score in results:
        doc.metadata["retrieval_score"] = round(score, 4)
        retrieved_docs.append(doc)

    _log_retrieval_metrics(query, retrieved_docs, top_k)

    if expand_context:
        retrieved_docs = _expand_to_parent(retrieved_docs)

    return retrieved_docs


# ---------------------------------------------------------------------------
# Evaluation hooks
# ---------------------------------------------------------------------------

def _log_retrieval_metrics(
    query: str,
    docs: list[Document],
    k_requested: int,
) -> None:
    """
    Log retrieval evaluation metrics.

    In a production system these would be emitted to an observability
    platform (MLflow, LangSmith, Datadog). Here we log to file so the
    portfolio demo shows awareness of evaluation methodology.

    Metrics logged:
      - hit_rate:      fraction of requested k that was actually returned
                       (< 1.0 if the collection has fewer matching chunks)
      - avg_score:     mean cosine similarity score of returned chunks
      - score_spread:  max - min score (low spread = consistent relevance)
    """
    n_returned = len(docs)
    hit_rate = n_returned / k_requested if k_requested > 0 else 0.0

    scores = [d.metadata.get("retrieval_score", 0.0) for d in docs]
    avg_score = sum(scores) / len(scores) if scores else 0.0
    score_spread = (max(scores) - min(scores)) if len(scores) > 1 else 0.0

    log.info(
        "Retrieval metrics | hit_rate=%.2f | avg_score=%.4f | "
        "score_spread=%.4f | n_returned=%d | query='%.60s'",
        hit_rate,
        avg_score,
        score_spread,
        n_returned,
        query,
    )

    # Flag potentially poor retrievals for human review
    if avg_score < 0.3:
        log.warning(
            "Low average retrieval score (%.4f) for query: '%s'. "
            "Consider re-ingestion or query reformulation.",
            avg_score,
            query,
        )


def get_retriever_for_chain(user_role: str):
    """
    Return a LangChain-compatible retriever object that can be plugged
    directly into an LCEL chain or ConversationalRetrievalChain.

    We wrap the raw Chroma retriever with an RBAC filter so the chain
    in chain.py doesn't need to know anything about access control —
    separation of concerns.
    """
    allowed_clearances = _get_allowed_clearances(user_role)
    where_filter = _build_chroma_filter(allowed_clearances)

    vectorstore = _load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": config.TOP_K_RETRIEVAL,
            "filter": where_filter,
        },
    )

    log.info(
        "LangChain retriever created | role='%s' | filter=%s",
        user_role,
        where_filter,
    )
    return retriever
