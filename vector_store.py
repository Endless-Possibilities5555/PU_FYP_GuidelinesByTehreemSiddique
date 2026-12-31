"""Persistent FAISS index with JSON metadata (JSON cannot execute code, unlike pickle)."""
from __future__ import annotations

import io
import json
import shutil
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from utils import IndexCorruptError, IndexMissingError, sha256_bytes, utc_now

FILES = ("index.faiss", "metadata.json", "manifest.json")
DISK_LOCK = threading.RLock()


class VectorStore:
    def __init__(self, model_name: str, dim: int = 384) -> None:
        self.model_name = model_name
        self.dim = dim
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self.chunks: dict[int, dict[str, Any]] = {}
        self.documents: dict[str, dict[str, Any]] = {}
        self.next_id = 0
        self.last_sync = ""
        self.build_id = ""
        self.chunk_config: dict[str, int] = {}

    def add(self, chunks: list[dict[str, Any]], vectors: np.ndarray) -> None:
        if not chunks:
            return
        if vectors.shape != (len(chunks), self.dim):
            raise ValueError(f"Expected vectors of shape {(len(chunks), self.dim)}, got {vectors.shape}.")
        ids = np.arange(self.next_id, self.next_id + len(chunks), dtype="int64")
        self.index.add_with_ids(np.ascontiguousarray(vectors, dtype="float32"), ids)
        self.chunks.update({int(i): c for i, c in zip(ids, chunks)})
        self.next_id += len(chunks)

    def remove_document(self, file_id: str) -> int:
        ids = [i for i, c in self.chunks.items() if c["drive_file_id"] == file_id]
        if ids:
            self.index.remove_ids(np.asarray(ids, dtype="int64"))
            for i in ids:
                del self.chunks[i]
        return len(ids)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[dict[str, Any], float]]:
        if self.index.ntotal == 0:
            return []
        scores, ids = self.index.search(vector.reshape(1, -1).astype("float32"), min(k, self.index.ntotal))
        return [(self.chunks[int(i)], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    def save(self, directory: Path) -> None:
        """Write to a temporary folder first so a crash cannot leave a half-written index."""
        if self.index.ntotal != len(self.chunks):
            raise IndexCorruptError("Index and metadata counts differ; nothing was saved.")
        self.build_id = uuid.uuid4().hex
        tmp, old = directory.with_name(directory.name + ".tmp"), directory.with_name(directory.name + ".old")
        with DISK_LOCK:
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            index_bytes = faiss.serialize_index(self.index).tobytes()
            meta_bytes = json.dumps({str(i): c for i, c in self.chunks.items()}, ensure_ascii=False).encode()
            (tmp / "index.faiss").write_bytes(index_bytes)
            (tmp / "metadata.json").write_bytes(meta_bytes)
            manifest = {"embedding_model": self.model_name, "dimension": self.dim,
                        "index_type": "IndexIDMap2(IndexFlatIP)", "normalised": True,
                        "chunk_config": self.chunk_config, "next_id": self.next_id,
                        "last_sync": self.last_sync or utc_now(), "build_id": self.build_id,
                        "index_sha256": sha256_bytes(index_bytes),
                        "metadata_sha256": sha256_bytes(meta_bytes), "documents": self.documents}
            (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            shutil.rmtree(old, ignore_errors=True)
            if directory.exists():
                directory.rename(old)
            tmp.rename(directory)
            shutil.rmtree(old, ignore_errors=True)

    @classmethod
    def load(cls, directory: Path, model_name: str) -> "VectorStore":
        with DISK_LOCK:
            if not all((directory / f).is_file() for f in FILES):
                raise IndexMissingError("The knowledge base is not initialized.")
            try:
                manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
                index_bytes = (directory / "index.faiss").read_bytes()
                meta_bytes = (directory / "metadata.json").read_bytes()
                if (sha256_bytes(index_bytes) != manifest["index_sha256"]
                        or sha256_bytes(meta_bytes) != manifest["metadata_sha256"]):
                    raise ValueError("checksum mismatch")
                if manifest["embedding_model"] != model_name:
                    raise ValueError("built with a different embedding model")
                store = cls(model_name, manifest["dimension"])
                store.index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype="uint8"))
                store.chunks = {int(i): c for i, c in json.loads(meta_bytes).items()}
                ids = set(faiss.vector_to_array(store.index.id_map).tolist())
                if store.index.d != store.dim or ids != set(store.chunks):
                    raise ValueError("index and metadata entries do not match")
                store.documents = manifest["documents"]
                store.next_id = manifest["next_id"]
                store.last_sync = manifest["last_sync"]
                store.build_id = manifest["build_id"]
                store.chunk_config = manifest["chunk_config"]
                return store
            except Exception as exc:
                raise IndexCorruptError(f"The knowledge base is damaged ({exc}). "
                                        "An administrator must rebuild it.") from exc


def pack(directory: Path) -> bytes:
    buffer = io.BytesIO()
    with DISK_LOCK, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(directory / name, name)
    return buffer.getvalue()


def unpack(data: bytes, directory: Path) -> None:
    """Extract only the three expected names; VectorStore.load then verifies them."""
    with DISK_LOCK, zipfile.ZipFile(io.BytesIO(data)) as archive:
        directory.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            (directory / name).write_bytes(archive.read(name))
