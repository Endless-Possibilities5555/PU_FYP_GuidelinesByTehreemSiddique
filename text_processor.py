"""Clean text and split it into chunks that keep their source metadata."""
from __future__ import annotations

import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_loader import Document


def clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\u00ad", "").replace("\r\n", "\n")
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)   # re-join hyphenated words
    text = re.sub(r"[ \t\xa0]+", " ", text)
    paragraphs = (re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text))
    return "\n\n".join(p for p in paragraphs if p)


def chunk_document(doc: Document, name: str, file_id: str, checksum: str,
                   size: int, overlap: int) -> list[dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end")
    chunks: list[dict[str, Any]] = []
    for page in doc.pages:  # one page at a time, so page numbers stay exact
        for text in splitter.split_text(clean_text(page.text)):
            chunks.append({"text": text, "source_document": name, "drive_file_id": file_id,
                           "page_number": page.number, "document_checksum": checksum,
                           "chunk_id": f"{file_id}:{len(chunks) + 1}"})
    return chunks
