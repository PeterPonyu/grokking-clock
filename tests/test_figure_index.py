"""F1/F2/F7/F9: FIGURE-INDEX schema, papers/-relative paths, summaries on disk."""

from __future__ import annotations

import json
import os
from pathlib import Path

import jsonschema
import pytest

from conftest import (
    ALLOWED_IDS,
    GITHUB,
    MANIFEST_IDS,
    PAPER_ID,
    PAPERS,
    PIPELINE,
    REQUIRED_SUMMARIES,
    ROOT,
    SCHEMATIC_IDS,
    ZENODO_CONCEPT,
)

INDEX_PATH = PAPERS / "FIGURE-INDEX.json"
SCHEMA_PATH = PAPERS / "FIGURE-INDEX.schema.json"
PATH_FIELDS = ("generator", "summary", "preview_svg", "tex_build", "vec_build")


def _index() -> dict:
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def test_figure_index_and_shared_schema_exist():
    assert INDEX_PATH.is_file()
    assert SCHEMA_PATH.is_file()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    paper_id = schema["properties"]["paper_id"]
    assert "enum" in paper_id
    assert set(paper_id["enum"]) == {"A", "B", "C", "E1", "E2"}
    assert "const" not in paper_id


def test_warehouse_schema_matches_lab_ssot_when_present():
    lab_env = os.environ.get("LAB_FIGURE_INDEX_SCHEMA", "").strip()
    lab = Path(lab_env) if lab_env else None
    if lab is None or not lab.is_file():
        pytest.skip("lab schema not mounted (set LAB_FIGURE_INDEX_SCHEMA)")
    assert SCHEMA_PATH.read_bytes() == lab.read_bytes()


def test_figure_index_validates_against_schema():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=_index(), schema=schema)


def test_figure_index_identifies_paper_b():
    index = _index()
    assert index["paper_id"] == PAPER_ID
    assert index["github"] == GITHUB
    assert index["zenodo_concept_doi"] == ZENODO_CONCEPT
    assert index["pipeline"] == PIPELINE
    assert index["pipeline"].startswith("figs/")


def test_every_index_id_is_manifest_or_scheme():
    index = _index()
    ids = {fig["id"] for fig in index["figures"]}
    unknown = ids - ALLOWED_IDS
    assert not unknown, f"undocumented figure ids: {sorted(unknown)}"
    missing = MANIFEST_IDS - ids
    assert not missing, f"manifest ids missing from INDEX: {sorted(missing)}"
    assert SCHEMATIC_IDS <= ids


def test_index_paths_are_papers_relative_figs_grammar():
    index = _index()
    mixed = []
    for fig in index["figures"]:
        for field in PATH_FIELDS:
            value = fig.get(field)
            if value is None:
                continue
            if not str(value).startswith("figs/"):
                mixed.append((fig["id"], field, value))
    assert not mixed, f"INDEX paths must be papers/-relative figs/…: {mixed}"


@pytest.mark.parametrize("name", REQUIRED_SUMMARIES)
def test_required_atlas_summary_is_listed_and_present(name: str):
    index = _index()
    rel = f"figs/summaries/{name}"
    summaries = {fig.get("summary") for fig in index["figures"]}
    assert rel in summaries, f"{name} must be listed as {rel}"
    assert (PAPERS / rel).is_file(), f"missing warehouse summary {rel}"


def test_every_non_null_summary_and_preview_exists():
    index = _index()
    missing = []
    for fig in index["figures"]:
        for field in ("summary", "preview_svg"):
            value = fig.get(field)
            if not value:
                continue
            if not (PAPERS / value).is_file():
                missing.append(value)
    assert not missing, f"INDEX paths not on warehouse: {missing}"
