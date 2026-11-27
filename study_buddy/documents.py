from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf as fitz


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None = None


def extract_document(path: Path | bytes, source: str | None = None) -> list[Chunk]:
    if isinstance(path, bytes):
        source_name = source or "uploaded.pdf"
        suffix = Path(source_name).suffix.lower()
    else:
        source_name = path.name
        suffix = path.suffix.lower()
    if suffix == ".txt":
        if isinstance(path, bytes):
            return [Chunk(path.decode("utf-8", errors="replace"), source_name)]
        return [Chunk(path.read_text(encoding="utf-8", errors="replace"), path.name)]
    if suffix != ".pdf":
        raise ValueError("Only PDF and TXT documents are supported")
    pages = []
    try:
        pdf_document = (
            fitz.open(stream=path, filetype="pdf")
            if isinstance(path, bytes)
            else fitz.open(path)
        )
        with pdf_document as pdf:
            for number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append(Chunk(text, source_name, number))
    except (fitz.FileDataError, RuntimeError) as exc:
        raise ValueError(f"Could not read PDF '{source_name}'. The file may be invalid or corrupted.") from exc
    if not pages:
        raise ValueError("No selectable text found in this PDF. Scanned PDFs need OCR before upload.")
    return pages


def chunk_pages(pages: list[Chunk], size: int = 900, overlap: int = 150) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0")
    chunks = []
    for page in pages:
        normalized = re.sub(r"\s+", " ", page.text).strip()
        start = 0
        while start < len(normalized):
            end = min(start + size, len(normalized))
            if end < len(normalized):
                boundary = normalized.rfind(" ", start, end)
                if boundary > start + size // 2:
                    end = boundary
            piece = normalized[start:end].strip()
            if piece:
                chunks.append(Chunk(piece, page.source, page.page))
            if end >= len(normalized):
                break
            start = max(start + 1, end - overlap)
    return chunks

