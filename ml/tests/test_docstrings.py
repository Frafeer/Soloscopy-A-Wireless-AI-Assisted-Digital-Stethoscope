"""Every module, class and function in the project must have a docstring.

This is a project rule (see ``docs/ml/CLAUDE_CONTEXT.md``): nothing is "too small" to document. The
test reads the source files with ``ast`` (it does not import them), so it also covers code that needs
heavy packages. Empty files and the Colab scripts (which contain ``!`` shell lines and are not valid
Python) are skipped.

    pytest ml/tests/test_docstrings.py -q
"""
from __future__ import annotations

import ast
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
FOLDERS = ("src", "tests", "notebooks")


def _python_files() -> list[Path]:
    """Python files of the project that are checked (no virtual environment, no outputs, no Colab scripts)."""
    files = []
    for folder in FOLDERS:
        for path in sorted((ML_DIR / folder).rglob("*.py")):
            if ".venv" in path.parts or path.name.startswith("colab_") or path.stat().st_size <= 5:
                continue
            files.append(path)
    return files


def _missing(path: Path) -> list[str]:
    """Names of the modules, classes and functions of one file that have no docstring."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = [] if ast.get_docstring(tree) else ["<module>"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ast.get_docstring(node) is None:
                missing.append(f"{node.name} (line {node.lineno})")
    return missing


def test_every_module_class_and_function_has_a_docstring():
    """Fails with a list of every definition that has no docstring."""
    problems = {str(p.relative_to(ML_DIR)): m for p in _python_files() if (m := _missing(p))}
    assert not problems, "missing docstrings:\n" + "\n".join(
        f"  {f}: {', '.join(names)}" for f, names in problems.items())


def test_the_checker_itself_finds_missing_docstrings(tmp_path):
    """The checker must report a bare function, a bare class and a bare module."""
    bad = tmp_path / "bad.py"
    bad.write_text("def f():\n    return 1\n\n\nclass C:\n    pass\n", encoding="utf-8")
    assert _missing(bad) == ["<module>", "f (line 1)", "C (line 5)"]
    good = tmp_path / "good.py"
    good.write_text('"""m"""\n\n\ndef f():\n    """f"""\n', encoding="utf-8")
    assert _missing(good) == []
