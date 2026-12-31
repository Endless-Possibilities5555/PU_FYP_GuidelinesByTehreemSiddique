import pymupdf
import pytest

import ingestion
from config import load_settings
from google_drive import DriveClient
from utils import DriveError, IndexCorruptError, IndexMissingError
from vector_store import VectorStore

RULE = b"Students must submit three hard bound copies of the final report to the FYP office."


def load(cfg):
    return VectorStore.load(cfg.index_dir, cfg.embedding_model)


def test_add_skip_update_delete_and_restart(cfg, drive, embedder):
    drive.put("a", "rules.txt", RULE)
    drive.put("x", "photo.png", b"x")
    report = ingestion.sync(embedder, cfg, drive)
    assert report.added == ["rules.txt"] and report.ignored == ["photo.png"]
    drive.downloads.clear(); embedder.calls.clear()
    assert ingestion.sync(embedder, cfg, drive).unchanged == ["rules.txt"]
    assert not drive.downloads and not embedder.calls
    drive.put("a", "rules.txt", RULE + b" Submission is online.")
    assert ingestion.sync(embedder, cfg, drive).updated == ["rules.txt"]
    assert len(load(cfg).chunks) == 1
    del drive.files["a"]
    assert ingestion.sync(embedder, cfg, drive).removed == ["rules.txt"]
    assert load(cfg).index.ntotal == 0


def test_duplicates_are_indexed_once_and_promoted(cfg, drive, embedder):
    drive.put("a", "a.txt", RULE); drive.put("b", "b.txt", RULE)
    ingestion.sync(embedder, cfg, drive)
    assert len(load(cfg).chunks) == 1
    del drive.files["a"]
    ingestion.sync(embedder, cfg, drive)
    assert [c["source_document"] for c in load(cfg).chunks.values()] == ["b.txt"]


def test_empty_folder_scanned_pdf_and_bad_file(cfg, drive, embedder):
    assert "empty" in ingestion.sync(embedder, cfg, drive).errors[0]
    pdf = pymupdf.open(); pdf.new_page()
    drive.put("s", "scan.pdf", pdf.tobytes()); drive.put("d", "broken.docx", b"not a docx")
    ingestion.sync(embedder, cfg, drive)
    documents = load(cfg).documents
    assert documents["s"]["status"] == "needs_ocr" and documents["d"]["status"] == "failed"


def test_missing_and_corrupt_index(cfg, drive, embedder):
    with pytest.raises(IndexMissingError):
        load(cfg)
    drive.put("a", "rules.txt", RULE)
    ingestion.sync(embedder, cfg, drive)
    (cfg.index_dir / "index.faiss").write_bytes(b"junk")
    with pytest.raises(IndexCorruptError):
        load(cfg)
    ingestion.sync(embedder, cfg, drive)      # repairs itself
    assert len(load(cfg).chunks) == 1


def test_invalid_credentials(monkeypatch):
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", '{"type": "service_account"}')
    with pytest.raises(DriveError):
        DriveClient(load_settings())
