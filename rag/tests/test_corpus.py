import json

import pytest

from rag.corpus import load_manifest, main, register, sha256_file, verify


def test_sha256_changes_when_one_byte_changes(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"hello")
    before = sha256_file(f)
    f.write_bytes(b"hellp")
    assert sha256_file(f) != before


def test_register_records_source_licence_pages_and_hash(tiny_pdf, tmp_path):
    manifest = tmp_path / "SOURCE.json"
    entry = register(tiny_pdf, url="https://example.org/book.pdf", licence="CC BY 4.0", title="Tiny", manifest=manifest)
    saved = json.loads(manifest.read_text())
    assert saved == entry
    assert entry["pages"] == 6 and entry["licence"] == "CC BY 4.0" and entry["url"].startswith("https://")
    assert entry["sha256"] == sha256_file(tiny_pdf)


def test_verify_passes_then_fails_after_the_file_changes(tiny_pdf, tmp_path):
    manifest = tmp_path / "SOURCE.json"
    register(tiny_pdf, url="u", licence="l", manifest=manifest)
    assert verify(manifest)[0] is True
    tiny_pdf.write_bytes(tiny_pdf.read_bytes() + b"\n%edited")       # any change must be detected
    ok, message = verify(manifest)
    assert ok is False and "changed" in message


def test_verify_reports_a_missing_file(tiny_pdf, tmp_path):
    manifest = tmp_path / "SOURCE.json"
    register(tiny_pdf, url="u", licence="l", manifest=manifest)
    tiny_pdf.unlink()
    ok, message = verify(manifest)
    assert ok is False and "missing" in message


def test_register_rejects_a_missing_pdf(tmp_path):
    with pytest.raises(FileNotFoundError):
        register(tmp_path / "nope.pdf", url="u", licence="l", manifest=tmp_path / "m.json")


def test_load_manifest_explains_what_to_run_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="register"):
        load_manifest(tmp_path / "missing.json")


def test_cli_register_then_verify(tiny_pdf, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)              # the CLI writes data/SOURCE.json relative to the working directory
    assert main(["register", str(tiny_pdf), "--url", "u", "--licence", "CC BY 4.0"]) == 0
    assert main(["verify"]) == 0
    assert "OK" in capsys.readouterr().out
