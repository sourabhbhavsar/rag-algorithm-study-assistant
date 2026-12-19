"""Extractors: three ways to get the text out of the PDF, behind one interface.

Every extractor is a function that takes the PDF path and returns a list with ONE STRING PER PAGE
(index 0 is page 1). Keeping the interface identical is what lets `rag.compare` score them side by side,
and lets the rest of the pipeline swap the winner in without changing anything else.

  pypdf            pure Python, no system tools. The one we probed in R0.
  poppler          the `pdftotext` command-line tool (install with `brew install poppler`), reading order mode.
  poppler-layout   the same tool with -layout, which keeps the page's visual columns and indentation.
  pymupdf          the MuPDF library via the `pymupdf` package (optional install).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable

Extractor = Callable[[Path], list[str]]


def pypdf_pages(path: str | Path) -> list[str]:
    from pypdf import PdfReader

    return [(page.extract_text() or "") for page in PdfReader(str(path)).pages]


def _pdftotext(path: str | Path, layout: bool) -> list[str]:
    """Run poppler's pdftotext once for the whole book and split the output into pages.

    pdftotext separates pages with a form-feed character (\\f), so one process call is much faster than one per page.
    """
    if shutil.which("pdftotext") is None:
        raise RuntimeError("pdftotext not found. Install poppler: `brew install poppler`")
    cmd = ["pdftotext", "-enc", "UTF-8"] + (["-layout"] if layout else []) + [str(path), "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout.decode("utf-8", errors="replace")
    pages = out.split("\f")
    if pages and pages[-1].strip() == "":      # the output ends with a form feed, which leaves one empty "page"
        pages = pages[:-1]
    return pages


def poppler_pages(path: str | Path) -> list[str]:
    return _pdftotext(path, layout=False)


def poppler_layout_pages(path: str | Path) -> list[str]:
    return _pdftotext(path, layout=True)


def pymupdf_pages(path: str | Path) -> list[str]:
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError("pymupdf not installed. Run: pip install pymupdf") from exc
    with pymupdf.open(str(path)) as doc:
        return [page.get_text("text") for page in doc]


EXTRACTORS: dict[str, Extractor] = {
    "pypdf": pypdf_pages,
    "poppler": poppler_pages,
    "poppler-layout": poppler_layout_pages,
    "pymupdf": pymupdf_pages,
}
