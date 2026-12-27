"""Citation file, licence and read-me agree on the archive."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOI = "10.5281/zenodo.21020326"


def test_citation_file():
    data = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert data["doi"] == DOI and data["title"].strip()


def test_licence():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text


def test_readme_names_the_archive():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert DOI in text and "https://github.com/PeterPonyu/grokking-clock" in text
