"""Offline fakes: no network, model download or API key needed."""
import dataclasses
import hashlib
import io
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import load_settings          # noqa: E402
from google_drive import DriveFile        # noqa: E402


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        out = np.zeros((len(texts), 384), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class FakeDrive:
    def __init__(self):
        self.files, self.downloads = {}, []

    def put(self, file_id, name, data):
        self.files[file_id] = (name, data)

    def find_folder(self):
        return {"id": "F", "name": "PU_FYP_guidelines"}

    def list_files(self, _):
        return [DriveFile(i, n, str(len(d)), hashlib.md5(d).hexdigest(), "application/octet-stream")
                for i, (n, d) in self.files.items()]

    def download(self, file_id):
        self.downloads.append(file_id)
        return self.files[file_id][1]


@pytest.fixture
def cfg(tmp_path):
    return dataclasses.replace(load_settings(), index_dir=tmp_path / "idx", snapshot_file_id="",
                               groq_api_key="", similarity_threshold=0.3)


@pytest.fixture
def drive():
    return FakeDrive()


@pytest.fixture
def embedder():
    return FakeEmbedder()
