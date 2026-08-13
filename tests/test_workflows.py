"""I2/I3: ci.yml required; pages.yml main-only with workflow_dispatch + path filters."""

from __future__ import annotations

import yaml

from conftest import WORKFLOWS

CI = WORKFLOWS / "ci.yml"
PAGES = WORKFLOWS / "pages.yml"


def _load(path):
    assert path.is_file(), f"missing {path.name}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_ci_workflow_runs_ungated_pytest():
    data = _load(CI)
    text = CI.read_text(encoding="utf-8")
    assert "pytest" in text
    assert "tests/" in text
    assert "setup-node" in text
    assert "latexmk" not in text.lower()
    jobs = data.get("jobs") or {}
    assert jobs
    ungated = [job for job in jobs.values() if str(job.get("if", "")).strip() not in {"false", "${{ false }}"}]
    assert ungated


def test_pages_workflow_permissions_and_environment():
    data = _load(PAGES)
    perms = data.get("permissions") or {}
    assert perms.get("pages") == "write"
    assert perms.get("id-token") == "write"
    text = PAGES.read_text(encoding="utf-8")
    assert "github-pages" in text
    assert "setup-node" in text
    assert "latexmk" not in text.lower()


def test_pages_i3_main_only_dispatch_and_paths():
    data = _load(PAGES)
    on = data.get("on") or data.get(True)
    assert isinstance(on, dict)
    assert "workflow_dispatch" in on
    push = on.get("push") or {}
    branches = push.get("branches")
    assert branches == ["main"], f"I3 requires branches: [main], got {branches}"
    paths = push.get("paths") or []
    joined = " ".join(paths)
    assert "portal/**" in joined
    assert "papers/FIGURE-INDEX.json" in joined
    assert "papers/figs/summaries/**" in joined
    assert "papers/figs/previews/**" in joined
    assert ".github/workflows/pages.yml" in joined
    assert "ci/comprehensive" not in PAGES.read_text(encoding="utf-8")


def test_no_extra_visual_ralph_workflows_required():
    names = {p.name for p in WORKFLOWS.glob("*.yml")} | {p.name for p in WORKFLOWS.glob("*.yaml")}
    assert "visual-ralph.yml" not in names
    assert "visual-pixel.yml" not in names
    assert "ci.yml" in names
    assert "pages.yml" in names
