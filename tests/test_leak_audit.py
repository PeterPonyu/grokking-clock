"""Host leak audit: portal is a door to structure/provenance, not a paper dump."""

from __future__ import annotations

import re

from conftest import PORTAL, SKIP_DIR_NAMES, portal_corpus

LEAK_PATTERNS = (
    r"−0\.46",
    r"-0\.46",
    r"12/12",
    r"n=43",
    r"λc",
    r"lambda_c",
    r"half-realized",
    r"\babstract\b",
    r"B_[A-Za-z0-9_]+\.pdf",
    r"delay–λ",
    r"delay-\\lambda",
)


def test_portal_source_has_no_result_leak():
    text = portal_corpus()
    hits = []
    for pat in LEAK_PATTERNS:
        if re.search(pat, text, re.I):
            hits.append(pat)
    assert not hits, f"paper/post leak in portal source: {hits}"


def test_built_site_has_no_result_leak_when_present():
    site = PORTAL.parent / "_site"
    if not site.is_dir():
        return
    chunks = []
    for path in site.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".html", ".js", ".css"}:
            continue
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    if not chunks:
        return
    text = "\n".join(chunks)
    hits = [pat for pat in LEAK_PATTERNS if re.search(pat, text, re.I)]
    assert not hits, f"paper/post leak in _site: {hits}"
