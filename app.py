"""
app.py — Streamlit frontend for PolicyPulse.

Provides:
  - Role selector (drives RBAC filtering behind the scenes)
  - Chat-style Q&A interface
  - Source attribution panel (shows which document chunks were used)
  - Session-level query history
  - One-click ingestion trigger for demo purposes

Run with:
    streamlit run app.py
"""

import time
from pathlib import Path

import streamlit as st

import config
from chain import ask
from logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PolicyPulse",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS — minimal custom styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .source-card {
        background: #f8f9fa;
        border-left: 3px solid #4A90D9;
        padding: 0.6rem 0.9rem;
        margin-bottom: 0.5rem;
        border-radius: 4px;
        font-size: 0.85rem;
    }
    .clearance-public   { color: #2d8a4e; font-weight: 600; }
    .clearance-internal { color: #b06a00; font-weight: 600; }
    .clearance-hr_only  { color: #c0392b; font-weight: 600; }
    .score-badge {
        background: #e9ecef;
        border-radius: 3px;
        padding: 1px 6px;
        font-size: 0.78rem;
        color: #495057;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history: list[dict] = []

if "user_role" not in st.session_state:
    st.session_state.user_role: str = "regular_employee"

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.image(
        "https://img.icons8.com/color/96/document--v1.png",
        width=64,
    )
    st.title("PolicyPulse")
    st.caption("AI-powered policy Q&A with access control")

    st.divider()

    # Role selector — this is the RBAC entry point for the demo.
    # In production this would be derived from the authenticated SSO session.
    role_labels = {
        "guest":            "👤 Guest (public only)",
        "regular_employee": "🧑‍💼 Regular Employee",
        "hr_staff":         "👩‍💼 HR Staff (full access)",
        "admin":            "🔐 Admin (full access)",
    }

    selected_label = st.selectbox(
        "Simulate user role",
        options=list(role_labels.values()),
        index=1,  # default to regular_employee
        help="This controls which document clearance levels you can query.",
    )

    # Map display label back to role key
    label_to_role = {v: k for k, v in role_labels.items()}
    st.session_state.user_role = label_to_role[selected_label]

    # Show which clearance levels the current role can access
    allowed = config.ROLE_PERMISSIONS.get(st.session_state.user_role, [])
    st.markdown("**Accessible clearances:**")
    for lvl in config.CLEARANCE_LEVELS:
        icon = "✅" if lvl in allowed else "🔒"
        st.markdown(f"{icon} `{lvl}`")

    st.divider()

    # Ingestion panel (demo convenience — not for production use)
    with st.expander("⚙️ Document Ingestion", expanded=False):
        st.caption(
            "Run the ingestion pipeline to load documents from "
            f"`{config.DOCS_DIR.relative_to(config.BASE_DIR)}/`"
        )
        if st.button("Run Ingestion", use_container_width=True):
            with st.spinner("Ingesting documents…"):
                try:
                    from ingest import run_ingestion
                    run_ingestion(config.DOCS_DIR)
                    st.success("Ingestion complete!")
                    log.info("Ingestion triggered from Streamlit UI.")
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")
                    log.error("Ingestion from UI failed: %s", exc)

    st.divider()

    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.history = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main content area
# ---------------------------------------------------------------------------

st.header("📋 PolicyPulse — Policy Q&A Assistant")
st.markdown(
    f"Ask any question about company policies. "
    f"Answering as **{selected_label}**."
)

# ---------------------------------------------------------------------------
# Chat history display
# ---------------------------------------------------------------------------

for entry in st.session_state.history:
    with st.chat_message("user"):
        st.write(entry["question"])

    with st.chat_message("assistant"):
        st.write(entry["answer"])

        # Source attribution expander
        if entry.get("sources"):
            with st.expander(f"📎 Sources used ({len(entry['sources'])} chunks)"):
                for src in entry["sources"]:
                    clearance = src.get("clearance", "unknown")
                    score = src.get("score", 0.0)
                    source_name = src.get("source", "unknown")
                    preview = src.get("preview", "")

                    clearance_class = f"clearance-{clearance.replace(' ', '_')}"
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <strong>{source_name}</strong>
                            &nbsp;
                            <span class="{clearance_class}">[{clearance}]</span>
                            &nbsp;
                            <span class="score-badge">score: {score:.3f}</span>
                            <br/>
                            <span style="color:#6c757d;">{preview[:250]}…</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# ---------------------------------------------------------------------------
# Input box
# ---------------------------------------------------------------------------

placeholder_questions = [
    "What is the company's remote work policy?",
    "How do I submit an expense reimbursement?",
    "What are the data retention requirements for customer records?",
    "What is the disciplinary process for policy violations?",
]

question = st.chat_input(
    placeholder=placeholder_questions[
        len(st.session_state.history) % len(placeholder_questions)
    ]
)

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching policy documents…"):
            start_time = time.perf_counter()
            try:
                result = ask(
                    question=question,
                    user_role=st.session_state.user_role,
                    return_sources=True,
                )
                elapsed = time.perf_counter() - start_time
                log.info(
                    "UI query completed in %.2fs | role='%s'",
                    elapsed,
                    st.session_state.user_role,
                )
            except EnvironmentError as exc:
                # Most likely a missing API key — give a clear message
                result = {
                    "answer": (
                        f"⚠️ Configuration error: {exc}\n\n"
                        "Please set your `OPENAI_API_KEY` environment variable and restart."
                    ),
                    "sources": [],
                    "role": st.session_state.user_role,
                }
            except Exception as exc:
                log.error("Unexpected error during ask(): %s", exc)
                result = {
                    "answer": (
                        "An unexpected error occurred while processing your question. "
                        "Please check the application logs for details."
                    ),
                    "sources": [],
                    "role": st.session_state.user_role,
                }

        st.write(result["answer"])

        if result.get("sources"):
            with st.expander(f"📎 Sources used ({len(result['sources'])} chunks)"):
                for src in result["sources"]:
                    clearance = src.get("clearance", "unknown")
                    score = src.get("score", 0.0)
                    source_name = src.get("source", "unknown")
                    preview = src.get("preview", "")
                    clearance_class = f"clearance-{clearance.replace(' ', '_')}"
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <strong>{source_name}</strong>
                            &nbsp;
                            <span class="{clearance_class}">[{clearance}]</span>
                            &nbsp;
                            <span class="score-badge">score: {score:.3f}</span>
                            <br/>
                            <span style="color:#6c757d;">{preview[:250]}…</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Persist to session history
    st.session_state.history.append(
        {
            "question": question,
            "answer": result["answer"],
            "sources": result.get("sources", []),
        }
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.caption(
    "PolicyPulse v1.0 · Responses grounded in retrieved policy documents only. "
    "Always verify critical policy details with HR or your manager."
)
