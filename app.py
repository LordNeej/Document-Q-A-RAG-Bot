"""
app.py — Streamlit UI for the Document Q&A RAG bot.

Flow:
  1. User uploads a PDF in the sidebar.
  2. The app parses, chunks, and embeds it (cached per file hash).
  3. User asks questions in the chat box.
  4. Each question retrieves top-3 chunks, generates a cited answer,
     and displays the source passages below the answer.
"""

import hashlib
import streamlit as st
from embedder import process_pdf
from retriever import build_index, search
from generator import generate_answer

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Document Q&A RAG Bot")
st.caption("Upload a PDF, then ask questions about its contents.")


# ── Session state defaults ─────────────────────────────────────────────────────
def _init_session():
    """Initialise persistent session keys so the rest of the app can assume they exist."""
    defaults = {
        "messages": [],          # list of {role, content} dicts shown in chat
        "chunks": [],            # text chunks from the last processed PDF
        "index": None,           # FAISS index for the current PDF
        "last_file_hash": None,  # hash of the uploaded file to avoid reprocessing
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

_init_session()


# ── Sidebar: PDF upload ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None:
        # Hash the file bytes to detect when a new file is uploaded
        file_bytes = uploaded_file.read()
        file_hash = hashlib.md5(file_bytes).hexdigest()
        uploaded_file.seek(0)  # reset pointer for downstream readers

        if file_hash != st.session_state.last_file_hash:
            # New file detected — process it and rebuild the index
            with st.spinner("Parsing and embedding PDF… this may take a moment."):
                try:
                    chunks, embeddings = process_pdf(uploaded_file)
                    index = build_index(embeddings)

                    # Persist results and clear any previous conversation
                    st.session_state.chunks = chunks
                    st.session_state.index = index
                    st.session_state.last_file_hash = file_hash
                    st.session_state.messages = []

                    st.success(f"Ready! Indexed {len(chunks)} chunks.")
                except ValueError as e:
                    st.error(f"PDF error: {e}")
                except Exception as e:
                    st.error(f"Unexpected error during processing: {e}")
        else:
            st.info("Document already loaded.")

    st.markdown("---")
    st.markdown("Built by **Neeraj R**")


# ── Chat interface ─────────────────────────────────────────────────────────────
def display_chat_history():
    """Render all messages stored in session state using Streamlit's chat elements."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Assistant messages carry optional source chunks for display
            if msg["role"] == "assistant" and msg.get("sources"):
                display_sources(msg["sources"])


def display_sources(sources: list[dict]):
    """
    Show retrieved source chunks in a collapsible expander below the answer.

    Args:
        sources: List of dicts with keys ``text`` and ``score``.
    """
    with st.expander(f"📚 Source chunks used ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            relevance_pct = f"{src['score'] * 100:.1f}%"
            st.markdown(f"**[Source {i}]** — relevance: `{relevance_pct}`")
            st.markdown(
                f"<div style='background:#f0f2f6;padding:10px;border-radius:6px;"
                f"font-size:0.87em;white-space:pre-wrap'>{src['text'].strip()}</div>",
                unsafe_allow_html=True,
            )
            if i < len(sources):
                st.markdown("---")


def handle_user_question(question: str):
    """
    Process a user question end-to-end and append results to session state.

    Steps:
      1. Append the user message to history.
      2. Retrieve top-3 relevant chunks from the FAISS index.
      3. Generate a cited answer with GPT-4o.
      4. Append the assistant message (with sources) to history.

    Args:
        question: Raw question string from the chat input.
    """
    # 1. Record user message
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    # 2. Retrieve + generate
    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating answer…"):
            try:
                sources = search(
                    st.session_state.index,
                    st.session_state.chunks,
                    question,
                )
                answer = generate_answer(question, sources)
            except Exception as e:
                answer = f"Error generating answer: {e}"
                sources = []

        st.markdown(answer)
        if sources:
            display_sources(sources)

    # 3. Persist to history (sources stored so they survive re-renders)
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })


# ── Main render ────────────────────────────────────────────────────────────────
display_chat_history()

if st.session_state.index is None:
    st.info("Upload a PDF in the sidebar to get started.")
else:
    user_input = st.chat_input("Ask a question about your document…")
    if user_input and user_input.strip():
        handle_user_question(user_input.strip())
