"""Streamlit entry point. Students get the chat; administrators use the /admin address."""
from __future__ import annotations

import streamlit as st

import admin
import chatbot
import ingestion
from config import Settings, load_settings
from embeddings import Embedder, get_embedder
from utils import AssistantError, IndexCorruptError, IndexMissingError
from vector_store import VectorStore

SUGGESTIONS = ["What are the FYP documentation requirements?",
               "What is the project evaluation procedure?",
               "What are the FYP defense requirements?",
               "What are the submission guidelines?",
               "What are the university's FYP policies?"]


@st.cache_resource(show_spinner="Loading the embedding model")
def cached_embedder(name: str) -> Embedder:
    return get_embedder(name)


@st.cache_resource(show_spinner="Preparing the knowledge base")
def initialised(_settings: Settings) -> str:
    """Runs once per process. A failure is not cached, so it is retried."""
    return ingestion.initialise(cached_embedder(_settings.embedding_model), _settings)


@st.cache_resource(show_spinner=False, max_entries=1)
def cached_store(directory: str, model: str, version: int) -> VectorStore:
    """`version` changes whenever the manifest is rewritten, which refreshes the cache."""
    from pathlib import Path
    return VectorStore.load(Path(directory), model)


def current_store(settings: Settings) -> VectorStore:
    manifest = settings.index_dir / "manifest.json"
    if not manifest.exists():
        raise IndexMissingError("The knowledge base is not initialized.")
    return cached_store(str(settings.index_dir), settings.embedding_model, manifest.stat().st_mtime_ns)


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=True):
        for number, source in enumerate(sources, start=1):
            st.text(f"[{number}] {source['document']}  |  {source['location']}")
            st.text(f"\u201c{source['excerpt']}\u201d")   # st.text never renders markup


def student_page() -> None:
    settings = load_settings()
    st.title("PU FYP Regulations Assistant")
    st.caption("Your AI-powered assistant for Final Year Project regulations and guidelines.")
    st.info("Answers are generated exclusively from the uploaded PU FYP guideline documents. "
            "Please verify important academic decisions with your FYP supervisor.")
    messages = st.session_state.setdefault("messages", [])
    try:
        initialised(settings)
        store = current_store(settings)
    except (IndexMissingError, IndexCorruptError, AssistantError) as exc:
        st.warning(f"Knowledge base not initialized. {exc}")
        return
    if not store.chunks:
        st.warning("Knowledge base not initialized. No guideline documents are indexed yet.")
        return

    picked = None
    with st.sidebar:
        st.subheader("Example questions")
        for suggestion in SUGGESTIONS:
            if st.button(suggestion, use_container_width=True):
                picked = suggestion
        if st.button("Clear chat", type="primary"):
            messages.clear()

    for message in messages:
        with st.chat_message(message["role"], avatar="🎓" if message["role"] == "user" else "📘"):
            st.markdown(message["text"])
            show_sources(message.get("sources", []))

    question = st.chat_input("Ask about FYP regulations", max_chars=chatbot.MAX_QUESTION) or picked
    if not question:
        return
    with st.chat_message("user", avatar="🎓"):
        st.text(question)
    with st.chat_message("assistant", avatar="📘"):
        try:
            with st.spinner("Checking the guidelines"):
                answer = chatbot.answer_question(
                    question, store, cached_embedder(settings.embedding_model),
                    lambda: chatbot.make_groq_llm(settings), settings)
        except AssistantError as exc:
            st.error(str(exc))
            return
        st.markdown(answer.text)
        show_sources(answer.sources)
    safe = question.replace("\\", "\\\\").replace("<", "&lt;").replace("[", "\\[")
    messages.append({"role": "user", "text": safe})
    messages.append({"role": "assistant", "text": answer.text, "sources": answer.sources})


def admin_page() -> None:
    admin.render(load_settings(), cached_embedder, cached_store.clear, initialised.clear)


st.set_page_config(page_title="PU FYP Regulations Assistant", page_icon="📘")
st.navigation([st.Page(student_page, title="Chat", default=True),
               st.Page(admin_page, title="Administration", url_path="admin")],
              position="hidden").run()
