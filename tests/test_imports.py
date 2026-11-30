"""
tests/test_imports.py
Verify that every symbol app.py imports from src.* actually exists,
preventing silent ImportError mismatches between the UI and pipeline.
"""

import ast
import importlib
from pathlib import Path


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_src_imports_exist():
    """Parse all `from src... import ...` statements in app.py and verify every symbol."""
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))

    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                assert hasattr(mod, alias.name), (
                    f"app.py imports '{alias.name}' from '{node.module}', "
                    f"but '{alias.name}' does not exist in {node.module}"
                )
                checked += 1

    assert checked > 0, "Expected at least one `from src.* import ...` in app.py"
