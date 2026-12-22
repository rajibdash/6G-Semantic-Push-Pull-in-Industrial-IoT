"""Every Python file compiles and names its author.

Author: Rajib Dash
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [*sorted(ROOT.glob("*.py")), *sorted((ROOT / "semantic_pushpull").glob("*.py")),
           *sorted((ROOT / "tests").glob("*.py"))]


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_source_compiles_and_names_author(path):
    text = path.read_text(encoding="utf-8")
    compile(text, str(path), "exec")
    assert "Author: Rajib Dash" in ast.get_docstring(ast.parse(text))
