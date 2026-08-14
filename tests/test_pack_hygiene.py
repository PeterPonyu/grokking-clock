"""I5b: Zenodo git archive / pack omits portal/, _site/, and .github/."""

from __future__ import annotations

import subprocess
import tarfile
from pathlib import Path

from conftest import ROOT

ATTRS = ROOT / ".gitattributes"
PACK = ROOT / "pack_zenodo_tarball.sh"


def test_gitattributes_export_ignore_website_trees():
    text = ATTRS.read_text(encoding="utf-8")
    assert "portal/" in text and "export-ignore" in text
    assert "_site/" in text
    assert ".github/" in text


def test_pack_script_exists_and_excludes_website():
    assert PACK.is_file()
    text = PACK.read_text(encoding="utf-8")
    assert "portal" in text
    assert "_site" in text
    assert ".github" in text
    assert "verify_tarball" in text


def test_from_workdir_pack_omits_portal_site_and_github(tmp_path: Path):
    out = tmp_path / "grokking-clock-workdir.tar.gz"
    proc = subprocess.run(
        ["bash", str(PACK), "--from-workdir", "--out", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out.is_file()
    members = tarfile.open(out).getnames()
    leaked = [
        m
        for m in members
        if "/portal/" in f"/{m}/" or m.endswith("/portal") or "/_site/" in f"/{m}/" or "/.github/" in f"/{m}/"
    ]
    assert not leaked, leaked


def test_verify_tarball_fails_if_portal_member_injected(tmp_path: Path):
    dirty = tmp_path / "dirty.tar.gz"
    with tarfile.open(dirty, "w:gz") as tar:
        info = tarfile.TarInfo(name="grokking-clock/portal/index.html")
        info.size = 4
        tar.addfile(info, fileobj=__import__("io").BytesIO(b"nope"))
    proc = subprocess.run(
        ["bash", "-c", f"source {PACK}; verify_tarball '{dirty}'"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "portal" in (proc.stdout + proc.stderr).lower() or "FAIL" in (proc.stdout + proc.stderr)
