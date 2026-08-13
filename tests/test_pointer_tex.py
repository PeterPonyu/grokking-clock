"""F4–F6b / F8: full canonical pointer tex, heatmap includes allowed, no committed PDFs."""

from __future__ import annotations

import subprocess

from conftest import PAPERS, ROOT

MAIN_TEX = PAPERS / "B" / "main.tex"
PREAMBLE = PAPERS / "figs" / "figpreamble.tex"
GITIGNORE = ROOT / ".gitignore"


def _tracked(pattern: str) -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", pattern],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in proc.stdout.splitlines() if line.strip()]


def test_pointer_main_tex_exists_and_is_not_a_stub():
    assert MAIN_TEX.is_file()
    text = MAIN_TEX.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) >= 1700, f"stub manuscript ({len(lines)} lines); need full canonical copy"
    assert "The grokking clock has several hands" in text or "regime map" in text.lower()


def test_main_tex_inputs_unmodified_figpreamble():
    text = MAIN_TEX.read_text(encoding="utf-8")
    assert r"\input{../figs/figpreamble.tex}" in text
    assert r"\graphicspath{{./}}" not in text
    assert "figpreamble severed by build_submission_figs.py" not in text


def test_figpreamble_defines_figtikz_and_vec_graphicspath():
    text = PREAMBLE.read_text(encoding="utf-8")
    assert r"\graphicspath{{../figs/vec/}{../figs/}}" in text
    assert r"\newcommand{\figtikz}" in text
    assert r"\input{../figs/tex/#2.tex}" in text


def test_f6_heatmap_includes_and_scheme_figtikz_survive():
    text = MAIN_TEX.read_text(encoding="utf-8")
    assert r"\figtikz[\linewidth]{B_scheme}" in text
    assert r"\includegraphics[width=\linewidth]{B_regimemap.pdf}" in text
    assert r"\includegraphics{Figure" not in text
    assert "previews/" not in text
    assert "portal/" not in text


def test_no_pdf_is_tracked_under_papers():
    tracked = _tracked("papers/**/*.pdf")
    assert tracked == [], f"committed PDFs next to pointer tex: {tracked}"


def test_gitignore_excludes_compiled_tex_and_vec_tiers():
    text = GITIGNORE.read_text(encoding="utf-8")
    assert "papers/figs/tex/" in text or "figs/tex/" in text
    assert "papers/figs/vec/" in text or "figs/vec/" in text
    assert "_site/" in text or "_site" in text
