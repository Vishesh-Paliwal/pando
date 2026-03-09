import os
import re
from pathlib import Path
import fitz  # PyMuPDF

# Cache: filename -> list of normalized page texts
_pdf_cache: dict[str, list[str]] = {}

PDF_DIR = Path(os.environ.get("PDF_DIR", Path(__file__).parent / "books"))

_NON_ASCII_RE = re.compile(r'[^\x20-\x7E]')
_HYPHEN_BREAK_RE = re.compile(r'-\s+')


def _normalize(text: str) -> str:
    """Normalize text: rejoin hyphenated line breaks, strip non-ASCII, collapse whitespace."""
    # Rejoin "develop-\nment" -> "development"
    text = _HYPHEN_BREAK_RE.sub('', text)
    # Strip non-ASCII: "develop\ufffdment" -> "development"
    text = _NON_ASCII_RE.sub('', text)
    return " ".join(text.split())


def _load_pdf(pdf_path: str) -> list[str]:
    """Extract and cache normalized text per page from a PDF."""
    if pdf_path in _pdf_cache:
        return _pdf_cache[pdf_path]

    doc = fitz.open(pdf_path)
    pages = [_normalize(page.get_text()) for page in doc]
    doc.close()
    _pdf_cache[pdf_path] = pages
    return pages


_PAGE_MARKER_RE = re.compile(r'PAGE\s+(\d+)')


def _resolve_pdf_path(title: str) -> str | None:
    """Find a local PDF matching the grounding chunk title."""
    if not title:
        return None
    # Title from Google is like "Bioreactors - design, operation and novel applications.pdf"
    # or "Bioreactors - design, operation and novel applications_enriched.txt"
    candidate = PDF_DIR / title
    if candidate.exists() and title.endswith(".pdf"):
        return str(candidate)
    # Strip _enriched.txt suffix to find the original PDF
    base = title.replace("_enriched.txt", ".pdf")
    candidate = PDF_DIR / base
    if candidate.exists():
        return str(candidate)
    # Fuzzy match
    for f in PDF_DIR.iterdir():
        if f.suffix.lower() == ".pdf" and f.stem.lower() in title.lower():
            return str(f)
    return None


def find_page(chunk_text: str, pdf_path: str) -> int | None:
    """Find the page number where chunk_text appears in the PDF. Returns 1-indexed page or None."""
    if not chunk_text or not pdf_path:
        return None

    pages = _load_pdf(pdf_path)
    full = _normalize(chunk_text)

    # Try progressively shorter snippets (120, 60, 40 chars) for robustness
    for length in (120, 60, 40):
        snippet = full[:length]
        if len(snippet) < 20:
            continue
        for page_num, page_text in enumerate(pages, 1):
            if snippet in page_text:
                return page_num

    # Fallback: check for PAGE N marker in enriched text chunks
    match = _PAGE_MARKER_RE.search(chunk_text)
    if match:
        return int(match.group(1))

    return None


def find_pages_for_chunks(chunks) -> list[int | None]:
    """Given grounding_chunks from Google's response, return page numbers for each."""
    results = []
    for chunk in chunks:
        ctx = getattr(chunk, "retrieved_context", None)
        if not ctx:
            results.append(None)
            continue
        title = ctx.title if ctx.title else ""
        text = ctx.text if hasattr(ctx, "text") else ""
        pdf_path = _resolve_pdf_path(title)
        if pdf_path:
            results.append(find_page(text, pdf_path))
        else:
            results.append(None)
    return results
