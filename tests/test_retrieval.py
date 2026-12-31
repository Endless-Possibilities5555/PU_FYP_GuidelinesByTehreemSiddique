import ingestion
from retriever import retrieve
from vector_store import VectorStore


def test_threshold_and_page_metadata(cfg, drive, embedder):
    drive.put("a", "rules.txt", b"The defense panel evaluates the final year project presentation.")
    ingestion.sync(embedder, cfg, drive)
    store = VectorStore.load(cfg.index_dir, cfg.embedding_model)
    hits = retrieve("Who evaluates the project defense presentation?", store, embedder, 5, 0.3)
    assert hits and hits[0].chunk["page_number"] is None
    assert not retrieve("banana smoothie recipe", store, embedder, 5, 0.3)
