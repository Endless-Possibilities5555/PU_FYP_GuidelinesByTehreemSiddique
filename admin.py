"""Password-protected administration page."""
from __future__ import annotations

import hmac
import time
from typing import Any, Callable

import streamlit as st

import ingestion
from config import Settings
from google_drive import DriveClient
from utils import AssistantError
from vector_store import VectorStore


def _login(settings: Settings) -> bool:
    if len(settings.admin_password) < 12:
        st.error("Set ADMIN_PASSWORD (at least 12 characters) in Secrets to enable this page.")
        return False
    if st.session_state.get("is_admin"):
        return True
    password = st.text_input("Administrator password", type="password")
    if st.button("Sign in"):
        if hmac.compare_digest(password.encode(), settings.admin_password.encode()):
            st.session_state.is_admin = True
            st.rerun()
        time.sleep(2)  # slows down guessing
        st.error("Incorrect password.")
    return False


def render(settings: Settings, get_model: Callable[[str], Any], *clear_caches: Callable) -> None:
    st.title("Administration")
    if not _login(settings):
        return
    if st.button("Sign out"):
        st.session_state.is_admin = False
        st.rerun()

    st.subheader("Google Drive")
    try:
        drive = DriveClient(settings)
        folder = drive.find_folder()
        count = len(drive.list_files(folder["id"]))
        (st.success if count else st.warning)(f"Connected to {folder['name']}: {count} file(s).")
    except AssistantError as exc:
        st.error(str(exc))

    sync_now = st.button("Synchronize", type="primary")
    confirm = st.checkbox("I want to rebuild the whole index")
    rebuild = st.button("Rebuild index", disabled=not confirm)
    if sync_now or rebuild:
        try:
            with st.spinner("Synchronizing"):
                report = ingestion.sync(get_model(settings.embedding_model), settings, rebuild=rebuild)
            for clear in clear_caches:
                clear()
            st.success("Synchronization finished.")
            st.json(report.__dict__)
        except AssistantError as exc:
            st.error(str(exc))

    st.subheader("Knowledge base")
    st.text(f"Embedding model: {settings.embedding_model} (384 dimensions, normalized, cosine)")
    try:
        store = VectorStore.load(settings.index_dir, settings.embedding_model)
    except AssistantError as exc:
        st.warning(str(exc))
        return
    st.text(f"Indexed chunks: {len(store.chunks)}\nLast synchronization (UTC): {store.last_sync}")
    records = list(store.documents.values())
    if records:
        st.dataframe([{k: r[k] for k in ("name", "status", "pages", "chunks", "modified_time", "error")}
                      for r in records], use_container_width=True)
    errors = [f"{r['name']}: {r['error']}" for r in records if r["error"]]
    st.subheader("Ingestion errors")
    st.text("\n".join(errors) or "None")
