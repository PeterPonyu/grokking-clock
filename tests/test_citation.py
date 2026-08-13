"""C1/C3/C4/G4/I6: concept DOI, dual license, GitHub URL on README."""

from __future__ import annotations

import yaml

from conftest import GITHUB_URL, ROOT, ZENODO_CONCEPT, ZENODO_VERSION


def test_citation_cff_parses_and_uses_concept_doi():
    data = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert isinstance(data.get("title"), str)
    assert data.get("doi") == ZENODO_CONCEPT
    identifiers = data.get("identifiers") or []
    values = {item.get("value") for item in identifiers if isinstance(item, dict)}
    assert ZENODO_VERSION in values


def test_citation_cff_is_paper_b_not_five_paper_bundle():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8").lower()
    assert "grokking clock" in text
    assert "calibration-traps" not in text
    assert "architecture-staircase" not in text
    assert "muon-norm-cap" not in text


def test_license_states_mit_code_and_cc_by_data():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "CC BY 4.0" in text or "Creative Commons Attribution 4.0" in text


def test_readme_cites_github_and_zenodo():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert GITHUB_URL in text
    assert ZENODO_CONCEPT in text or "21020326" in text
    assert "papers/B/main.tex" in text
