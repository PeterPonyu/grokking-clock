"""Host leak audit: portal is a door to the delay map, not a result dump."""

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
    r"p=251",
    r"headline finding",
    r"single-mechanism accounts",
    r"gapB_common",
)

VISIBLE_PATH = re.compile(r"\b[\w./-]+\.(json|tex|md|py)\b", re.I)
LETTER_CODE = re.compile(r"\bB_[A-Za-z0-9_]+\b")
PUBLICATION = re.compile(
    r"\b(published|publication|journal|manuscript|preprint|arxiv|venue|write-?up|"
    r"neural networks|neurocomputing|tmlr|jmlr|peerj|submission)\b",
    re.I,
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


def _tsx_copy() -> str:
    chunks = []
    for path in PORTAL.rglob("*.tsx"):
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks)


def test_door_tsx_has_no_visible_paths_letter_codes_or_publication():
    text = _tsx_copy()
    assert VISIBLE_PATH.search(text) is None, VISIBLE_PATH.findall(text)
    assert LETTER_CODE.search(text) is None, LETTER_CODE.findall(text)
    assert PUBLICATION.search(text) is None, PUBLICATION.findall(text)


def test_built_html_has_no_visible_warehouse_leaks_when_present():
    site = PORTAL.parent / "_site"
    index = site / "index.html"
    if not index.is_file():
        return
    text = index.read_text(encoding="utf-8", errors="replace")
    if "Which precision regime supports the decay clock?" not in text:
        return
    hits = []
    for path in site.rglob("*.html"):
        html = path.read_text(encoding="utf-8", errors="replace")
        if VISIBLE_PATH.search(html):
            hits.append(f"{path.name}:path:{VISIBLE_PATH.findall(html)[:4]}")
        if LETTER_CODE.search(html):
            hits.append(f"{path.name}:code:{LETTER_CODE.findall(html)[:4]}")
        if PUBLICATION.search(html):
            hits.append(f"{path.name}:pub:{PUBLICATION.findall(html)[:4]}")
    assert not hits, hits


def test_readme_and_workflow_comments_have_no_result_leak():
    readme = (PORTAL.parent / "README.md").read_text(encoding="utf-8")
    hits = [pat for pat in LEAK_PATTERNS if re.search(pat, readme, re.I)]
    assert not hits, f"paper/post leak in README: {hits}"
    assert VISIBLE_PATH.search(readme) is None, VISIBLE_PATH.findall(readme)
    workflows = PORTAL.parent / ".github" / "workflows"
    for path in workflows.glob("*.yml"):
        comments = "\n".join(
            line for line in path.read_text(encoding="utf-8").splitlines() if line.lstrip().startswith("#")
        )
        if not comments:
            continue
        hits = [pat for pat in LEAK_PATTERNS if re.search(pat, comments, re.I)]
        assert not hits, f"{path.name} comments: {hits}"
        assert PUBLICATION.search(comments) is None, PUBLICATION.findall(comments)
