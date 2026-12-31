"""Synchronise the Drive folder with the local FAISS index."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import vector_store
from config import Settings, load_settings
from document_loader import load_document
from google_drive import DriveClient, DriveFile
from text_processor import chunk_document
from utils import AssistantError, IndexCorruptError, IndexMissingError, sha256_bytes, utc_now
from vector_store import VectorStore

log = logging.getLogger(__name__)
_SYNC_LOCK = threading.Lock()


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    total_chunks: int = 0


def make_record(f: DriveFile, checksum: str, status: str, pages: int = 0,
                chunks: int = 0, error: str = "") -> dict[str, Any]:
    return {"file_id": f.id, "name": f.name, "modified_time": f.modified_time, "md5": f.md5,
            "checksum": checksum, "status": status, "pages": pages, "chunks": chunks, "error": error}


def _is_unchanged(record: dict[str, Any], f: DriveFile) -> bool:
    # Failed and duplicate files are always looked at again.
    if record["status"] not in ("indexed", "needs_ocr"):
        return False
    if f.md5:
        return record["md5"] == f.md5
    return record["modified_time"] == f.modified_time


def _process(f: DriveFile, drive: DriveClient, store: VectorStore, embedder: Any,
             settings: Settings) -> dict[str, Any]:
    data = drive.download(f.id)
    checksum = sha256_bytes(data)
    for other_id, other in store.documents.items():
        if other_id != f.id and other["checksum"] == checksum and other["status"] == "indexed":
            return make_record(f, checksum, "duplicate", error=f"Same content as {other['name']}")
    doc = load_document(f.name, data)
    chunks = chunk_document(doc, f.name, f.id, checksum, settings.chunk_size, settings.chunk_overlap)
    ocr = f"OCR required for page(s) {doc.ocr_pages}" if doc.ocr_pages else ""
    if not chunks:
        return make_record(f, checksum, "needs_ocr" if doc.ocr_pages else "failed",
                           doc.total_pages, 0, ocr or "No extractable text")
    store.add(chunks, embedder.encode([c["text"] for c in chunks]))
    return make_record(f, checksum, "indexed", doc.total_pages, len(chunks), ocr)


def sync(embedder: Any, settings: Settings | None = None, drive: DriveClient | None = None,
         rebuild: bool = False) -> SyncReport:
    settings = settings or load_settings()
    if not _SYNC_LOCK.acquire(blocking=False):
        raise AssistantError("A synchronization is already running.")
    try:
        drive = drive or DriveClient(settings)
        folder = drive.find_folder()                 # fails before anything is changed
        remote = drive.list_files(folder["id"])
        config = {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap}
        report = SyncReport()
        store = VectorStore(settings.embedding_model)
        if not rebuild:
            try:
                store = VectorStore.load(settings.index_dir, settings.embedding_model)
            except IndexMissingError:
                pass
            except IndexCorruptError as exc:
                report.errors.append(f"{exc} Rebuilding from Drive.")
                store = VectorStore(settings.embedding_model)
        if store.chunk_config and store.chunk_config != config:
            report.errors.append("Chunk settings changed, so everything was rebuilt.")
            store = VectorStore(settings.embedding_model)
        store.chunk_config = config

        supported = {f.id: f for f in remote if f.supported}
        report.ignored = sorted(f.name for f in remote if not f.supported)
        for file_id in [i for i in store.documents if i not in supported]:
            report.removed.append(store.documents.pop(file_id)["name"])
            store.remove_document(file_id)

        for f in sorted(supported.values(), key=lambda x: (x.name.lower(), x.id)):
            record = store.documents.get(f.id)
            if record and _is_unchanged(record, f):
                record.update(name=f.name, modified_time=f.modified_time)
                for chunk in store.chunks.values():    # renames need no new embeddings
                    if chunk["drive_file_id"] == f.id:
                        chunk["source_document"] = f.name
                report.unchanged.append(f.name)
                continue
            store.remove_document(f.id)              # never keep a stale version
            try:
                new = _process(f, drive, store, embedder, settings)
            except Exception as exc:
                log.warning("Could not ingest %s: %s", f.name, type(exc).__name__)
                new = make_record(f, "", "failed", error=str(exc))
            store.documents[f.id] = new
            if new["status"] == "indexed":
                (report.updated if record else report.added).append(f.name)

        report.errors += [f"{d['name']}: {d['error']}" for d in store.documents.values() if d["error"]]
        if not remote:
            report.errors.append(f"The folder {folder['name']} is empty.")
        elif not supported:
            report.errors.append("The folder has no PDF, DOCX or TXT files.")
        store.last_sync = utc_now()
        store.save(settings.index_dir)
        report.total_chunks = len(store.chunks)
        if settings.snapshot_file_id:
            try:
                drive.upload(settings.snapshot_file_id, vector_store.pack(settings.index_dir))
            except AssistantError as exc:
                report.errors.append(str(exc))
        return report
    finally:
        _SYNC_LOCK.release()


def initialise(embedder: Any, settings: Settings) -> str:
    """Run at app start: use the local index, else restore the snapshot, else rebuild."""
    try:
        VectorStore.load(settings.index_dir, settings.embedding_model)
        return "loaded"
    except (IndexMissingError, IndexCorruptError) as exc:
        log.info("Initialising knowledge base: %s", exc)
    drive = DriveClient(settings)
    if settings.snapshot_file_id:
        try:
            vector_store.unpack(drive.download(settings.snapshot_file_id), settings.index_dir)
            VectorStore.load(settings.index_dir, settings.embedding_model)
            sync(embedder, settings, drive)  # pick up changes made since the snapshot
            return "restored"
        except Exception as exc:
            log.warning("Snapshot unusable: %s", type(exc).__name__)
    sync(embedder, settings, drive)
    return "rebuilt"


if __name__ == "__main__":
    from embeddings import get_embedder

    cfg = load_settings()
    print(sync(get_embedder(cfg.embedding_model), cfg))
