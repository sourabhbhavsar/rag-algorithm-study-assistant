"""The corpus: which book we use, where it came from, and proof it has not changed.

Every number we report later (recall@k, citation accuracy) is only meaningful for ONE exact version of the text.
So we record the source, the licence, and a SHA-256 fingerprint of the file in `data/SOURCE.json`. The manifest is
small and goes into Git; the book itself (data/raw/) does not.

Usage:
    python -m rag.corpus register data/raw/algorithms.pdf --url <where you downloaded it> --licence "CC BY 4.0"
    python -m rag.corpus verify
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

DEFAULT_MANIFEST = Path("data/SOURCE.json")


def sha256_file(path: str | Path) -> str:
    """Fingerprint of the file's bytes. Any change to the file (even one byte) gives a different value."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        # Read in 1 MB pieces so a large PDF never has to fit in memory at once.
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def register(pdf: str | Path, *, url: str, licence: str, title: str = "", manifest: str | Path = DEFAULT_MANIFEST) -> dict:
    """Write the manifest for a downloaded book. Page count comes from the PDF itself."""
    from pypdf import PdfReader  # imported here so `verify` works even if pypdf were missing

    pdf = Path(pdf)
    if not pdf.exists():
        raise FileNotFoundError(f"{pdf} not found: download the book into data/raw/ first")
    entry = {
        "title": title or pdf.stem,
        "file": str(pdf),
        "url": url,
        "licence": licence,
        "downloaded_on": dt.date.today().isoformat(),
        "sha256": sha256_file(pdf),
        "bytes": pdf.stat().st_size,
        "pages": len(PdfReader(str(pdf)).pages),
    }
    manifest = Path(manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(entry, indent=2) + "\n")
    return entry


def load_manifest(manifest: str | Path = DEFAULT_MANIFEST) -> dict:
    manifest = Path(manifest)
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found: run `python -m rag.corpus register ...` first")
    return json.loads(manifest.read_text())


def verify(manifest: str | Path = DEFAULT_MANIFEST) -> tuple[bool, str]:
    """True if the file on disk is exactly the one recorded in the manifest."""
    entry = load_manifest(manifest)
    path = Path(entry["file"])
    if not path.exists():
        return False, f"{path} is missing"
    actual = sha256_file(path)
    if actual != entry["sha256"]:
        return False, f"{path} has changed (expected {entry['sha256'][:12]}..., found {actual[:12]}...)"
    return True, f"{path} matches the manifest ({entry['pages']} pages, {entry['licence']})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record and verify the corpus file.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="record a downloaded book in data/SOURCE.json")
    r.add_argument("pdf")
    r.add_argument("--url", required=True, help="where you downloaded it from")
    r.add_argument("--licence", required=True, help="licence stated on the author's page, e.g. 'CC BY 4.0'")
    r.add_argument("--title", default="")
    sub.add_parser("verify", help="check the book on disk still matches the manifest")
    args = ap.parse_args(argv)

    if args.cmd == "register":
        entry = register(args.pdf, url=args.url, licence=args.licence, title=args.title)
        print(f"Registered {entry['title']}: {entry['pages']} pages, sha256 {entry['sha256'][:12]}...")
        return 0
    ok, message = verify()
    print(("OK: " if ok else "PROBLEM: ") + message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
