"""P-B / U-STUB / U1 / U3–U7: cream isobar atlas, folded index, Next.js export."""

from __future__ import annotations

import re

from conftest import (
    DESIGN_TOKENS,
    FORBIDDEN_A,
    FORBIDDEN_A_NAV,
    FORBIDDEN_C,
    FORBIDDEN_C_NAV,
    FORBIDDEN_E1,
    FORBIDDEN_E1_NAV,
    FORBIDDEN_E2,
    FORBIDDEN_E2_NAV,
    GITHUB_URL,
    INDEX_HINTS,
    PORTAL,
    REQUIRED_FONTS,
    REQUIRED_NAV,
    REQUIRED_SUMMARIES,
    SKIP_DIR_NAMES,
    STUB_RE,
    ZENODO_CONCEPT,
    portal_corpus,
)


def test_portal_index_is_map_first_atlas():
    text = portal_corpus()
    assert "atlas" in text
    assert "folded-index" in text
    assert "hands" in text
    assert "regime-plane" in text
    assert (PORTAL / "app" / "page.tsx").is_file()
    assert "dashboard-card" not in text.lower()
    assert "status-strip" not in text.lower()
    assert "header.instrument" not in text
    assert "div.notebook" not in text
    assert "article.field-guide" not in text
    assert "div.console" not in text


def test_type_stack_source_serif_and_sans_via_next_font():
    layout = (PORTAL / "app" / "layout.tsx").read_text(encoding="utf-8")
    assert "next/font/local" in layout
    assert "next/font/google" not in layout
    fonts_dir = PORTAL / "app" / "fonts"
    committed = {p.name for p in fonts_dir.glob("*.woff2")}
    assert "source-serif-4-latin-400-normal.woff2" in committed
    assert "source-serif-4-latin-600-normal.woff2" in committed
    assert "source-sans-3-latin-400-normal.woff2" in committed
    assert "source-sans-3-latin-600-normal.woff2" in committed
    assert (fonts_dir / "OFL.txt").is_file()
    text = portal_corpus()
    assert "next/font/google" not in text
    for font in REQUIRED_FONTS:
        assert font in text


def test_folded_index_nav_labels():
    text = portal_corpus()
    for label in REQUIRED_NAV:
        assert re.search(rf"\b{re.escape(label)}\b", text), label


def test_consumes_figure_index_and_atlas_summaries():
    text = portal_corpus()
    assert any(hint in text for hint in INDEX_HINTS)
    for name in REQUIRED_SUMMARIES:
        assert name in text


def test_footer_license_doi_github():
    text = portal_corpus()
    lower = text.lower()
    assert "mit" in lower
    assert "cc by" in lower or "cc-by" in lower
    assert ZENODO_CONCEPT in text
    assert GITHUB_URL in text
    assert "atlas-foot" in text


def test_no_venue_pdf_paths_or_emoji_or_stub():
    text = portal_corpus()
    assert "papers/submissions/B-neural-networks" not in text
    assert re.search(r"B_[A-Za-z0-9_]+\.pdf", text) is None
    assert re.search(r"[\U0001F300-\U0001FAFF]", text) is None
    assert re.search(STUB_RE, text, re.I) is None


def test_not_sibling_paper_shells():
    text = portal_corpus()
    for token in FORBIDDEN_A + FORBIDDEN_C + FORBIDDEN_E1 + FORBIDDEN_E2:
        assert token.lower() not in text.lower(), token
    for label in FORBIDDEN_A_NAV + FORBIDDEN_C_NAV + FORBIDDEN_E1_NAV + FORBIDDEN_E2_NAV:
        assert not re.search(rf"\b{label}\b", text), label


def test_no_shared_theme_package():
    assert PORTAL.is_dir()
    assert not (PORTAL / "portal-theme").exists()
    assert not list(PORTAL.rglob("tokens.css"))
    tokens = list(PORTAL.rglob("atlas-tokens.css"))
    assert tokens, "expected B-local atlas-tokens.css"


def test_design_tokens_are_cream_terracotta_ssot():
    css = (PORTAL / "atlas-tokens.css").read_text(encoding="utf-8")
    for name, value in DESIGN_TOKENS.items():
        assert name in css
        assert value.lower() in css.lower()
    assert "Source Serif 4" in css
    assert "Source Sans 3" in css


FORBIDDEN_DOOR_CHROME = (
    "warehouse",
    "manuscript",
    "journal",
    "submission",
    "main.tex",
    "FIGURE-INDEX",
    "PIPELINE",
    "papers/",
    "paper dump",
    "Neural Networks",
    "Neurocomputing",
    "TMLR",
    "JMLR",
    "PeerJ",
)


def test_door_copy_has_no_document_chrome():
    hits: list[str] = []
    for path in PORTAL.rglob("*.tsx"):
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_DOOR_CHROME:
            if token.lower() in text.lower():
                hits.append(f"{path.relative_to(PORTAL)}:{token}")
    assert not hits, f"document chrome in door copy: {hits}"


def test_no_user_site_root_assets():
    abs_hits = []
    for path in PORTAL.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".html", ".css", ".js", ".ts", ".tsx"}:
            continue
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r"""["'(]/assets""", text):
            abs_hits.append(f"{path}:/assets")
    assert not abs_hits, f"user-site /assets collision: {abs_hits}"
