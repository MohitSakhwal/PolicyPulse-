"""
chain.py — LangChain QA chain for PolicyPulse.

Responsibilities:
  1. Define custom prompt templates that ground the LLM strictly in
     retrieved context (reduces hallucination for policy Q&A).
  2. Build a Retrieval-Augmented Generation chain using LangChain's
     LCEL (LangChain Expression Language) — the modern, composable
     alternative to the legacy RetrievalQA class.
  3. Expose a clean `ask()` function that the Streamlit app and
     evaluation scripts can call without knowing chain internals.
  4. Log context relevance signals for evaluation.
"""

from __future__ import annotations

from typing import Any

from langchain.schema import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

import config
from logger import get_logger
from retriever import get_retriever_for_chain

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

# System prompt is deliberately strict about staying in-context. Policy Q&A
# is a high-stakes domain — a hallucinated policy clause is worse than
# "I don't know". We use a refusal instruction so the model acknowledges
# when the retrieved context doesn't cover the question.
_SYSTEM_PROMPT = """You are PolicyPulse, an expert assistant for internal company policy documents.

Your job is to answer employee questions accurately using ONLY the context provided below.

Rules you must always follow:
1. Base your answer exclusively on the provided context. Do not use outside knowledge.
2. If the context does not contain enough information to answer the question, say:
   "I don't have enough information in the policy documents to answer this accurately.
   Please contact HR or your manager for clarification."
3. Always cite the source document and section when possible (e.g., "According to the
   Remote Work Policy, section 3.2...").
4. Keep answers concise and in plain English. Avoid legal jargon.
5. Never speculate about compensation, disciplinary outcomes, or legal implications.

--- CONTEXT START ---
{context}
--- CONTEXT END ---
"""

_HUMAN_PROMPT = "Question: {question}"

_CHAT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    ("human", _HUMAN_PROMPT),
])


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------

def _format_context(docs: list[Document]) -> str:
    """
    Serialise retrieved documents into a clean context string for the prompt.

    Each chunk is prefixed with its source filename and clearance level
    so the LLM can produce grounded citations. We deliberately exclude
    the retrieval_score from the prompt — passing numeric scores to the
    LLM doesn't improve citation quality and wastes tokens.
    """
    sections: list[str] = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown")
        clearance = doc.metadata.get("security_clearance", "unknown")
        section = (
            f"[Source {i}: {source} | Clearance: {clearance}]\n"
            f"{doc.page_content.strip()}"
        )
        sections.append(section)

    return "\n\n---\n\n".join(sections)


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _build_llm() -> ChatOpenAI:
    """
    Instantiate the ChatOpenAI LLM with PolicyPulse's defaults.

    Temperature 0.2 is low enough to keep answers factual and consistent
    across repeated queries on the same document set, while still producing
    fluent, natural-sounding sentences (temperature 0.0 can feel robotic).
    """
    if not config.OPENAI_API_KEY:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    return ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_TOKENS,
        openai_api_key=config.OPENAI_API_KEY,
        # request_timeout gives the model up to 30s before we bail; prevents
        # Streamlit from hanging indefinitely on slow API responses.
        request_timeout=30,
    )


# ---------------------------------------------------------------------------
# Chain builder (LCEL)
# ---------------------------------------------------------------------------

def build_chain(user_role: str):
    """
    Build and return an LCEL RAG chain scoped to the given user_role.

    Chain structure (LCEL pipe syntax):
        {"context": retriever | format_fn, "question": passthrough}
        | prompt
        | llm
        | str_parser

    The retriever already has RBAC filters baked in (see retriever.py),
    so this chain layer is policy-agnostic — it just wires together
    retrieval → prompting → generation.

    Args:
        user_role: Controls which document clearance levels are accessible.

    Returns:
        A runnable LCEL chain that accepts {"question": str} and returns str.
    """
    retriever = get_retriever_for_chain(user_role)
    llm = _build_llm()
    output_parser = StrOutputParser()

    # LCEL chain — reads left to right:
    # 1. Run the retriever on the input question.
    # 2. Format retrieved docs into a context string.
    # 3. Inject context + question into the chat prompt.
    # 4. Send to LLM.
    # 5. Parse the response to a plain string.
    chain = (
        {
            "context": retriever | _format_context,
            "question": RunnablePassthrough(),
        }
        | _CHAT_PROMPT
        | llm
        | output_parser
    )

    log.info("LCEL chain built for role='%s'", user_role)
    return chain


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ask(
    question: str,
    user_role: str,
    return_sources: bool = True,
) -> dict[str, Any]:
    """
    Ask a question and return the answer plus source metadata.

    This is the single entry point that app.py and evaluation scripts use.
    Keeping retrieval and generation in the same call simplifies logging —
    we can tie retrieval metrics to final answers in one log record.

    Args:
        question:       The user's natural language question.
        user_role:      RBAC role (must exist in config.ROLE_PERMISSIONS).
        return_sources: Whether to include source chunk metadata in the result.

    Returns:
        {
            "answer":  str,                    # LLM-generated answer
            "sources": list[dict] | None,      # chunk metadata list
            "role":    str,                    # echo back for audit trail
        }
    """
    log.info("ask() called | role='%s' | question='%.80s'", user_role, question)

    # We retrieve docs separately here (instead of relying solely on the
    # LCEL chain) so we can log source metadata for the eval hook below.
    from retriever import retrieve  # local import avoids circular at module load

    retrieved_docs = retrieve(query=question, user_role=user_role)

    if not retrieved_docs:
        log.warning("No documents retrieved for role='%s'. Returning fallback.", user_role)
        return {
            "answer": (
                "I couldn't find any relevant policy information for your question. "
                "This may be because the topic isn't covered in the documents you "
                "have access to, or the question needs to be rephrased."
            ),
            "sources": [],
            "role": user_role,
        }

    _log_context_relevance(question, retrieved_docs)

    # Build a fresh chain for this role (chain is lightweight — retriever
    # is already cached so this is fast). Alternatively, cache chains by
    # role in a dict if you want to micro-optimise cold-start latency.
    chain = build_chain(user_role)

    try:
        answer: str = chain.invoke(question)
    except Exception as exc:
        log.error("LLM chain invocation failed: %s", exc)
        raise

    sources = None
    if return_sources:
        sources = [
            {
                "source": d.metadata.get("source", "unknown"),
                "clearance": d.metadata.get("security_clearance", "unknown"),
                "score": d.metadata.get("retrieval_score", 0.0),
                "preview": d.page_content[:300],
            }
            for d in retrieved_docs
        ]

    log.info("Answer generated | role='%s' | answer_len=%d", user_role, len(answer))

    return {
        "answer": answer,
        "sources": sources,
        "role": user_role,
    }


# ---------------------------------------------------------------------------
# Evaluation hook — context relevance
# ---------------------------------------------------------------------------

def _log_context_relevance(query: str, docs: list[Document]) -> None:
    """
    Log a proxy for context relevance: keyword overlap between query tokens
    and retrieved chunk content.

    This is a lightweight heuristic (not RAGAS-level faithfulness scoring),
    but it catches catastrophically irrelevant retrievals during development
    without requiring an additional LLM call. In production, replace this
    with a RAGAS `context_relevance` scorer or LangSmith evaluator.
    """
    query_tokens = set(query.lower().split())
    # Remove common stop words so "what is the policy on X" doesn't score
    # high just because every chunk contains "the" and "is".
    stopwords = {"what", "is", "the", "a", "an", "of", "for", "in", "on",
                 "to", "how", "does", "do", "are", "can", "i", "my", "our"}
    query_tokens -= stopwords

    if not query_tokens:
        return

    overlap_scores: list[float] = []
    for doc in docs:
        chunk_tokens = set(doc.page_content.lower().split())
        overlap = len(query_tokens & chunk_tokens) / len(query_tokens)
        overlap_scores.append(overlap)

    avg_overlap = sum(overlap_scores) / len(overlap_scores)
    log.info(
        "Context relevance proxy | avg_token_overlap=%.2f | n_chunks=%d | query='%.60s'",
        avg_overlap,
        len(docs),
        query,
    )

    if avg_overlap < 0.15:
        log.warning(
            "Low context relevance (%.2f) detected. "
            "Retrieved chunks may not match the query well.",
            avg_overlap,
        )
