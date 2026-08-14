"""Warehouse-root fixtures for Paper B (PeterPonyu/grokking-clock)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "papers"
PORTAL = ROOT / "portal"
WORKFLOWS = ROOT / ".github" / "workflows"
SITE = ROOT / "_site"

PAPER_ID = "B"
GITHUB = "PeterPonyu/grokking-clock"
GITHUB_URL = f"https://github.com/{GITHUB}"
ZENODO_CONCEPT = "10.5281/zenodo.21020326"
ZENODO_VERSION = "10.5281/zenodo.21020327"
PIPELINE = "figs/PIPELINE.md"

MANIFEST_IDS = {
    "B_metaslope",
    "B_numerics",
    "B_case",
    "B_objective",
    "B_lrconfound",
    "B_wdcollapse",
    "B_cliff",
    "B_eos",
    "B_scale",
    "B_regimemap",
}
SCHEMATIC_IDS = {"B_scheme"}
ALLOWED_IDS = MANIFEST_IDS | SCHEMATIC_IDS
REQUIRED_SUMMARIES = ("B_regimemap.json", "B_metaslope.json", "B_numerics.json")
REQUIRED_NAV = ("Regimes", "Slopes", "EOS", "Scale", "Methods", "Reproduce")
REQUIRED_FONTS = ("Source Serif 4", "Source Sans 3")
INDEX_HINTS = ("FIGURE-INDEX.json", "data/figures.json", "data/FIGURE-INDEX.json")

DESIGN_TOKENS = {
    "--paper": "#efe6d4",
    "--paper-deep": "#e4d6bc",
    "--fold": "#f7f1e4",
    "--ink": "#1a1612",
    "--ink-soft": "#4a433a",
    "--gall": "#2c261c",
    "--rule": "#c4b49a",
    "--contour": "#c45c32",
    "--contour-deep": "#8b3a2a",
    "--isobar-low": "#d9ccb4",
    "--isobar-mid": "#c9a07a",
    "--isobar-high": "#a85a3c",
    "--hachure": "#6a5c48",
    "--link": "#6b3a28",
    "--focus-ring": "#c45c32",
}

FORBIDDEN_A = ("IBM Plex Sans", "IBM Plex Mono", "header.instrument", "status-strip")
FORBIDDEN_A_NAV = ("Cap", "Dose", "Floor", "LMC")
FORBIDDEN_C = ("Literata", "STIX Two Text", "div.notebook", "notebook gutter")
FORBIDDEN_C_NAV = ("Probes", "Staircase", "Subspace")
FORBIDDEN_E1 = ("Fraunces", "Atkinson Hyperlegible", "article.field-guide", "epoch-band")
FORBIDDEN_E1_NAV = ("Band", "Onset", "Capacity")
FORBIDDEN_E2 = ("JetBrains Mono", "Newsreader", "div.console", "three-pane")
FORBIDDEN_E2_NAV = ("Nomogram", "BIG-Bench", "Preflight")

STUB_RE = (
    r"CI stub|instrument stub|Two-probe contract stub|"
    r"waits on a user-approved reference\.png|\bstub\b"
)


SKIP_DIR_NAMES = {".next", "node_modules", "out"}
SOURCE_SUFFIXES = {".html", ".css", ".js", ".svg", ".json", ".md", ".sh", ".ts", ".tsx"}


def portal_corpus() -> str:
    assert PORTAL.is_dir(), f"missing {PORTAL}"
    chunks: list[str] = []
    for path in sorted(PORTAL.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        if path.suffix.lower() not in SOURCE_SUFFIXES:
            continue
        chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    assert chunks, f"{PORTAL} has no HTML/CSS/JS/TS source"
    return "\n".join(chunks)
