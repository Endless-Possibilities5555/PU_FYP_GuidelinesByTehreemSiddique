import httpx
import groq
import pytest

import chatbot
import ingestion
import prompts
from utils import LLMError
from vector_store import VectorStore

TEXT = "Students must submit three hard bound copies of the final report to the FYP office."
QUESTION = "How many copies of the final report must students submit?"


@pytest.fixture
def store(cfg, drive, embedder):
    drive.put("a", "rules.txt", TEXT.encode())
    ingestion.sync(embedder, cfg, drive)
    return VectorStore.load(cfg.index_dir, cfg.embedding_model)


def ask(question, store, embedder, cfg, claim=TEXT, quote=TEXT, status="answered", verdict=True):
    def llm(model, system, user, schema):
        if schema == prompts.VERIFY_SCHEMA:
            return {"verdicts": [{"index": 0, "supported": verdict}]}
        return {"status": status, "options": [],
                "claims": [{"text": claim, "source_id": "S1", "quote": quote}]}
    return chatbot.answer_question(question, store, embedder, lambda: llm, cfg)


def test_grounded_answer_has_citation(store, embedder, cfg):
    answer = ask(QUESTION, store, embedder, cfg)
    assert answer.status == "answered" and answer.sources[0]["document"] == "rules.txt"


@pytest.mark.parametrize("changes", [
    {"quote": "Students must submit five copies."},          # invented quote
    {"claim": "Students must submit 5 copies."},             # invented number
    {"verdict": False},                                      # validator rejects
    {"status": "not_found"}])
def test_ungrounded_replies_fall_back(store, embedder, cfg, changes):
    assert ask(QUESTION, store, embedder, cfg, **changes).text == prompts.FALLBACK


def test_partial_says_what_is_missing(store, embedder, cfg):
    assert "do not contain" in ask(QUESTION, store, embedder, cfg, status="partial").text


def test_no_evidence_means_no_llm_call(store, embedder, cfg):
    answer = chatbot.answer_question("banana smoothie", store, embedder,
                                     lambda: pytest.fail("LLM was called"), cfg)
    assert answer.text == prompts.FALLBACK


def test_missing_key(cfg):
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        chatbot.make_groq_llm(cfg)


def test_timeout_is_friendly(cfg, monkeypatch):
    import dataclasses
    def boom(*a, **k):
        raise groq.APITimeoutError(request=httpx.Request("POST", "https://x"))
    monkeypatch.setattr("groq.resources.chat.completions.Completions.create", boom)
    llm = chatbot.make_groq_llm(dataclasses.replace(cfg, groq_api_key="test"))
    with pytest.raises(LLMError, match="timed out"):
        llm("m", "s", "u", {})
