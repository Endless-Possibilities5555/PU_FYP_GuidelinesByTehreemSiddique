"""Retrieval, grounded generation, validation and citations."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import groq

import prompts
from config import Settings
from retriever import Hit, retrieve
from utils import LLMError, normalise
from vector_store import VectorStore

log = logging.getLogger(__name__)
MAX_QUESTION = 500
LLM = Callable[[str, str, str, dict], dict]  # (model, system, user, schema) -> JSON


@dataclass
class Answer:
    text: str
    status: str = "not_found"
    sources: list[dict[str, Any]] = field(default_factory=list)


def make_groq_llm(settings: Settings) -> LLM:
    if not settings.groq_api_key:
        raise LLMError("The answering service is not configured (GROQ_API_KEY is missing).")
    client = groq.Groq(api_key=settings.groq_api_key, timeout=settings.request_timeout, max_retries=2)

    def call(model: str, system: str, user: str, schema: dict) -> dict:
        try:
            response = client.chat.completions.create(
                model=model, temperature=0, max_completion_tokens=2048,
                reasoning_effort="low", include_reasoning=False,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_schema", "json_schema": {
                    "name": "reply", "strict": True, "schema": schema}})
            return json.loads(response.choices[0].message.content)
        except groq.RateLimitError as exc:
            raise LLMError("The service is busy (rate limit). Please try again in a minute.") from exc
        except groq.APITimeoutError as exc:
            raise LLMError("The request timed out. Please try again.") from exc
        except groq.APIConnectionError as exc:
            raise LLMError("Could not reach the answering service. Check the connection.") from exc
        except groq.APIError as exc:
            log.error("Groq error: %s", type(exc).__name__)
            raise LLMError("The answering service is unavailable right now.") from exc
        except (json.JSONDecodeError, TypeError) as exc:
            raise LLMError("The answering service returned an unreadable reply.") from exc

    return call


_WORDS = {w: str(n) for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split()) if n >= 2}


def _numbers(text: str) -> set[str]:
    text = normalise(text)
    for word, digit in _WORDS.items():
        text = re.sub(rf"\b{word}\b", digit, text)
    return set(re.findall(r"\d+(?:[.,]\d+)*", text))


def check_claims(claims: list[dict], hits: list[Hit]) -> bool:
    """Deterministic grounding: real source, verbatim quote, no new numbers."""
    by_id = {h.source_id: h for h in hits}
    for claim in claims:
        hit = by_id.get(claim.get("source_id", ""))
        quote = normalise(claim.get("quote", ""))
        if not hit or len(quote) < 12 or quote not in normalise(hit.chunk["text"]):
            return False
        if not claim.get("text", "").strip() or _numbers(claim["text"]) - _numbers(quote):
            return False
    return bool(claims)


def _location(chunk: dict) -> str:
    if chunk["page_number"] is not None:
        return f"Page {chunk['page_number']}"
    return f"Chunk {chunk['chunk_id'].rsplit(':', 1)[1]}"


def answer_question(question: str, store: VectorStore | None, embedder: Any,
                    llm_factory: Callable[[], LLM], settings: Settings) -> Answer:
    question = question.strip()
    if not question:
        return Answer("Please type a question.", "invalid")
    if len(question) > MAX_QUESTION:
        return Answer(f"Please keep your question under {MAX_QUESTION} characters.", "invalid")
    fallback = Answer(prompts.FALLBACK)
    if store is None or not store.chunks:
        return fallback
    hits = retrieve(question, store, embedder, settings.top_k, settings.similarity_threshold)
    if not hits:
        return fallback                                  # no LLM call without evidence

    llm = llm_factory()
    context = [{"source_id": h.source_id, "text": h.chunk["text"]} for h in hits]
    reply = llm(settings.groq_model, prompts.ANSWER_SYSTEM,       # Safeguard B
                json.dumps({"CONTEXT": context, "QUESTION": question}, ensure_ascii=False),
                prompts.ANSWER_SCHEMA)
    status = reply.get("status")

    if status == "clarify":
        everything = normalise(" ".join(h.chunk["text"] for h in hits))
        options = [o for o in reply.get("options", []) if o.strip() and normalise(o) in everything]
        if len(options) < 2:
            return fallback
        listed = "\n".join(f"- {o}" for o in options[:4])
        return Answer(f"Which of these do you mean?\n\n{listed}", "clarify")

    claims = reply.get("claims", [])
    if status not in ("answered", "partial") or not check_claims(claims, hits):
        return fallback                                  # Safeguard C, part 1

    by_id = {h.source_id: h for h in hits}
    evidence = [{"index": i, "claim": c["text"], "quote": c["quote"],
                 "source_text": by_id[c["source_id"]].chunk["text"]} for i, c in enumerate(claims)]
    verdicts = llm(settings.groq_validator_model, prompts.VERIFY_SYSTEM,   # Safeguard C, part 2
                   json.dumps({"question": question, "claims": evidence}, ensure_ascii=False),
                   prompts.VERIFY_SCHEMA).get("verdicts", [])
    if ({v["index"] for v in verdicts if v["supported"]} != set(range(len(claims)))
            or not all(v["supported"] for v in verdicts)):
        return fallback

    sources: list[dict[str, Any]] = []
    lines: list[str] = []
    for claim in claims:
        chunk = by_id[claim["source_id"]].chunk
        source = {"document": chunk["source_document"], "location": _location(chunk),
                  "excerpt": claim["quote"].strip()}
        if source not in sources:
            sources.append(source)
        lines.append(f"- {claim['text'].strip()} [{sources.index(source) + 1}]")
    text = "\n".join(lines)
    if status == "partial":
        text += ("\n\nThe uploaded guidelines do not contain information for the rest of your "
                 "question. Please consult your FYP supervisor.")
    return Answer(text, status, sources)
