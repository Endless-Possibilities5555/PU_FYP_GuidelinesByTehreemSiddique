"""Extract text from PDF, DOCX and TXT bytes."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Page:
    number: int | None
    text: str


@dataclass
class Document:
    pages: list[Page] = field(default_factory=list)
    ocr_pages: list[int] = field(default_factory=list)
    total_pages: int = 0


def _load_pdf(data: bytes) -> Document:
    import pymupdf

    result = Document()
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("The PDF is password protected.")
        result.total_pages = pdf.page_count
        for number, page in enumerate(pdf, start=1):
            blocks = page.get_text("blocks", sort=True)
            text = "\n\n".join(b[4] for b in blocks if b[6] == 0).strip()
            if text:
                result.pages.append(Page(number, text))
            else:
                result.ocr_pages.append(number)
    return result


def _load_docx(data: bytes) -> Document:
    from docx import Document as Docx
    from docx.table import Table

    parts: list[str] = []
    for item in Docx(io.BytesIO(data)).iter_inner_content():  # keeps paragraph/table order
        if isinstance(item, Table):
            parts.append("\n".join(" | ".join(c.text.strip() for c in row.cells) for row in item.rows))
        else:
            parts.append(item.text)
    text = "\n\n".join(p for p in parts if p.strip())
    return Document([Page(None, text)] if text else [], [], 1)


def _load_txt(data: bytes) -> Document:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")
    return Document([Page(None, text)] if text.strip() else [], [], 1)


def load_document(name: str, data: bytes) -> Document:
    loaders = {".pdf": _load_pdf, ".docx": _load_docx, ".txt": _load_txt}
    suffix = Path(name).suffix.lower()
    if suffix not in loaders:
        raise ValueError(f"Unsupported file type: {suffix}")
    return loaders[suffix](data)
