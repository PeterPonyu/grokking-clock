"""Next.js static export + project Pages basePath."""

from __future__ import annotations

from conftest import PORTAL, SITE


def test_next_config_exports_with_grokking_clock_base_path():
    text = (PORTAL / "next.config.ts").read_text(encoding="utf-8")
    assert "output: \"export\"" in text or "output: 'export'" in text
    assert "basePath: \"/grokking-clock\"" in text or "basePath: '/grokking-clock'" in text
    assert "trailingSlash: true" in text


def test_export_html_uses_base_path_when_built():
    if not (SITE / "index.html").is_file():
        return
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert "/grokking-clock/" in html
    assert "/grokking-clock/_next/" in html or "/grokking-clock/_next" in html
    assert 'src="/_next' not in html
    assert 'href="/_next' not in html
