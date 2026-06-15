# PolicyPulse — RAG-Powered Policy Q&A System

A production-grade Retrieval-Augmented Generation system for querying internal company
policy documents with **Role-Based Access Control** (RBAC) and **source attribution**.

Built with LangChain, ChromaDB, OpenAI, and Streamlit.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit UI (app.py)                   │
│           Role Selector → Chat Input → Source Panel         │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   QA Chain (chain.py)                       │
│        Custom Prompt → GPT-4o-mini → Answer + Sources       │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│               RBAC Retriever (retriever.py)                 │
│     user_role → clearance filter → ChromaDB vector search  │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│              ChromaDB (local persistence)                   │
│       text-embedding-3-small vectors + metadata             │
└────────────────────────┬────────────────────────────────────┘
                         │
              (built by ingest.py)
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│              Document Ingestion (ingest.py)                 │
│    PDF/TXT/DOCX → Parent-Child Chunking → Embed → Persist   │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
policypulse/
├── app.py                  # Streamlit UI
├── chain.py                # LangChain LCEL QA chain + custom prompts
├── retriever.py            # RBAC enforcement + ChromaDB retrieval
├── ingest.py               # Document loading, chunking, embedding
├── config.py               # Central hyperparameter configuration
├── logger.py               # Shared structured logging setup
├── requirements.txt
├── .env.example
├── data/
│   └── sample_docs/        # Drop your .pdf / .txt / .docx files here
│       ├── acceptable_use_policy.txt       [public]
│       ├── remote_work_policy.txt          [public]
│       ├── it_security_guidelines.txt      [internal]
│       └── disciplinary_procedures.txt     [hr_only]
├── chroma_db/              # Auto-created; ChromaDB persistence
└── logs/
    └── policypulse.log     # Auto-created; rotating log file
```

---

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/your-username/policypulse.git
cd policypulse
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Add your documents

Drop `.pdf`, `.txt`, or `.docx` files into `data/sample_docs/`.

To set the **security clearance** for a document, add its filename stem
to the `_CLEARANCE_MAP` dict in `ingest.py`:

```python
_CLEARANCE_MAP = {
    "remote_work_policy":   "public",
    "compensation_bands":   "hr_only",
    "your_new_document":    "internal",   # ← add your file here
}
```

Files not in the map default to `"internal"` (safe default).

### 4. Run ingestion

```bash
python ingest.py --docs_dir ./data/sample_docs
```

### 5. Launch the app

```bash
streamlit run app.py
```

---

## RBAC Model

| User Role          | public | internal | hr_only |
|--------------------|--------|----------|---------|
| `guest`            | ✅     | 🔒       | 🔒      |
| `regular_employee` | ✅     | ✅       | 🔒      |
| `hr_staff`         | ✅     | ✅       | ✅      |
| `admin`            | ✅     | ✅       | ✅      |

RBAC is enforced at the **ChromaDB metadata filter** level, not the LLM level.
Unauthorized chunks are excluded from the vector search entirely — they never
reach the model.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Parent-Child chunking** | Policy docs have dense paragraphs. Child chunks (800 tok) give precise embeddings; parent chunks (2000 tok) give broader LLM context. |
| **Temperature 0.2** | Low enough for factual policy answers; avoids robotic 0.0 output. |
| **text-embedding-3-small** | Outperforms ada-002 on retrieval benchmarks, 5× cheaper. |
| **RBAC at retriever layer** | Metadata filter applied before ANN scoring — unauthorized chunks are never scored or returned. |
| **LCEL over RetrievalQA** | LCEL chains are composable, debuggable, and streaming-compatible. RetrievalQA is deprecated. |
| **Content hash as doc ID** | Makes re-ingestion idempotent — same chunk always gets the same ID, preventing duplicates. |

---

## Evaluation Hooks

The following metrics are logged to `logs/policypulse.log` on every query:

- **Retrieval hit rate** — fraction of requested k that matched the filter
- **Average retrieval score** — mean cosine similarity of returned chunks
- **Score spread** — max − min score across chunks (low = consistent)
- **Context relevance proxy** — keyword overlap between query and chunks

In production, replace the context relevance proxy with a [RAGAS](https://github.com/explodinggradients/ragas) evaluator.

---

## Resume Bullet Points (copy-paste ready)

```
• Built PolicyPulse, a production-grade RAG system using LangChain LCEL,
  ChromaDB, and GPT-4o-mini, with a Parent-Child chunking strategy and
  Role-Based Access Control enforced at the vector store metadata filter level.

• Implemented RBAC by tagging every document chunk with a security_clearance
  attribute and injecting ChromaDB $in filters per user role, ensuring
  unauthorized chunks are excluded before vector scoring.

• Added evaluation logging hooks (retrieval hit rate, avg cosine score,
  context relevance proxy) and deployed a Streamlit UI with source attribution
  and page-level citations.
```

---

## Tech Stack

- **LangChain** (LCEL, loaders, text splitters)
- **ChromaDB** (local vector store with metadata filtering)
- **OpenAI** (GPT-4o-mini for generation, text-embedding-3-small for embeddings)
- **Streamlit** (frontend UI)
- **Python** 3.11+

---

*Built as a portfolio project demonstrating production RAG engineering patterns.*
