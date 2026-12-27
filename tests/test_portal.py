"""The project page after portal/build.sh: addresses, links, texts."""

from pathlib import Path

from pagecheck import built_pages, dead_links

SITE = Path(__file__).resolve().parents[1] / "_site"
TEXTS = (
    "Precision regimes of the decay clock",
    "Delay slopes across studies",
    "Sharpness during training",
    "Delay by weight decay",
    "Delay by objective with AdamW",
    "Every study has a seeded runner",
)


def test_pages_and_links():
    pages = built_pages(SITE)
    for part in ("slopes", "eos", "scale", "methods", "reproduce"):
        assert f"{part}/index.html" in pages
    assert not dead_links(SITE, "/grokking-clock/")


def test_panels_are_on_the_pages():
    text = " ".join(p.text for p in built_pages(SITE).values())
    for t in TEXTS:
        assert t in text, t
