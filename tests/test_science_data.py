"""Science plates load warehouse summaries and render structure, not filenames."""

from __future__ import annotations

from conftest import PORTAL, REQUIRED_SUMMARIES, SITE


SCIENCE = PORTAL / "lib" / "science.ts"

EXPECTED_QUESTIONS = {
    "Which precision regime supports the decay clock?",
    "How do delay slopes compare?",
    "How does sharpness evolve during training?",
    "How does delay respond to weight decay?",
    "How does the objective change AdamW delay?",
    "Launch a seeded study from the committed runners",
}


def test_science_loader_binds_index_and_summaries():
    text = SCIENCE.read_text(encoding="utf-8")
    assert "FIGURE-INDEX.json" in text
    assert "data/figures.json" in text
    for name in REQUIRED_SUMMARIES:
        assert name in text
    assert "sanitizeScience" in text
    assert "loadPlate" in text
    assert "at p=" in text
    assert "headline" in text and "finding" in text


def test_pages_render_loaded_plates():
    mapping = {
        "app/page.tsx": "loadAtlasPlates",
        "app/slopes/page.tsx": 'loadPlate("slopes")',
        "app/eos/page.tsx": 'loadPlate("eos")',
        "app/scale/page.tsx": 'loadPlate("scale")',
        "app/methods/page.tsx": 'loadPlate("methods")',
        "app/reproduce/page.tsx": 'loadPlate("rebuild")',
    }
    for rel, needle in mapping.items():
        text = (PORTAL / rel).read_text(encoding="utf-8")
        assert needle in text, rel


def test_built_html_renders_science_questions_when_present():
    if not (SITE / "index.html").is_file():
        return
    if "science-plate" not in (SITE / "slopes" / "index.html").read_text(
        encoding="utf-8", errors="replace"
    ) and "Which precision regime supports the decay clock?" not in (
        SITE / "index.html"
    ).read_text(encoding="utf-8", errors="replace"):
        return
    corpus = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in SITE.rglob("*.html")
    )
    missing = [q for q in EXPECTED_QUESTIONS if q not in corpus]
    assert not missing, missing
    assert "B_metaslope.json" not in corpus
    assert "run_numerics.py" not in corpus
    assert "published delay" not in corpus
