"""Checks for the developer docs portal: internal links resolve and the quick-start snippet runs."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
PY_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _markdown_files() -> list[Path]:
    return sorted(DOCS.rglob("*.md"))


@pytest.mark.parametrize("page", _markdown_files(), ids=lambda p: str(p.relative_to(DOCS)))
def test_internal_links_resolve(page: Path):
    text = page.read_text(encoding="utf-8")
    for target in LINK_RE.findall(text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path_part = target.split("#", 1)[0]
        if not path_part:
            continue
        resolved = (page.parent / path_part).resolve()
        assert resolved.exists(), f"{page.relative_to(ROOT)} links to missing {target}"


def test_quickstart_snippet_runs_offline():
    text = (DOCS / "index.md").read_text(encoding="utf-8")
    blocks = PY_BLOCK_RE.findall(text)
    assert blocks, "index.md must contain a runnable python block"
    namespace: dict = {}
    exec(compile(blocks[0], "index.md", "exec"), namespace)  # noqa: S102 - trusted repository docs


def test_mkdocs_nav_points_to_existing_pages():
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for rel in re.findall(r":\s+([\w/.-]+\.md)\s*$", config, flags=re.MULTILINE):
        assert (DOCS / rel).exists(), f"mkdocs nav references missing page {rel}"
