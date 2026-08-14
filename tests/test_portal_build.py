"""I1/I4/U5/F9: copy+validate portal build; no freeze PDFs; data paths resolve."""

from __future__ import annotations

import subprocess

from conftest import PORTAL, ROOT, SITE

BUILD = PORTAL / "build.sh"


def test_portal_build_script_exists_and_skips_latex():
    assert BUILD.is_file()
    text = BUILD.read_text(encoding="utf-8")
    assert "FIGURE-INDEX" in text
    assert "latexmk" not in text.lower()
    assert "pdflatex" not in text.lower()
    assert "lualatex" not in text.lower()


def test_build_script_produces_site_with_relative_data():
    proc = subprocess.run(
        ["bash", str(BUILD)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert SITE.is_dir()
    data = SITE / "data"
    assert (data / "FIGURE-INDEX.json").is_file() or (data / "figures.json").is_file()
    assert (data / "figs" / "summaries" / "B_regimemap.json").is_file()
    assert (data / "figs" / "summaries" / "B_metaslope.json").is_file()
    assert (data / "figs" / "summaries" / "B_numerics.json").is_file()
    assert (SITE / "index.html").is_file()
    corpus = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in SITE.rglob("*.html")
    )
    for question in (
        "Which precision regime supports the decay clock?",
        "How do delay slopes compare?",
        "How does sharpness evolve during training?",
        "How does delay respond to weight decay?",
        "How does the objective change AdamW delay?",
        "Launch a seeded study from the committed runners",
    ):
        assert question in corpus, question
    assert "B_metaslope.json" not in corpus
    assert "run_numerics.py" not in corpus
    assert "published delay" not in corpus
    assert "papers/B/main.tex" not in corpus
    assert "p=251" not in corpus
    assert "headline finding" not in corpus
    assert "Linked-sweep testbed" in corpus


def test_site_does_not_contain_experiments_omc_or_pdfs():
    assert not (SITE / "experiments").exists()
    assert not (SITE / ".omc").exists()
    assert not list(SITE.rglob("main.pdf"))
    assert not list(SITE.rglob("manuscript.pdf"))
    assert not list(SITE.rglob("*.pdf"))
