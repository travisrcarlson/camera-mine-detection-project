"""Build the Jupyter notebooks from their plain Python sources.

Each source in ``notebooks/src/NN_name.py`` is split into cells on lines that
start with ``# %%``. A line ``# %% [markdown]`` starts a Markdown cell whose
lines drop their leading ``# ``. The notebooks are written without outputs;
the outputs come from the runs.

Usage: python tools/build_notebooks.py [repository root]
"""
import json
import sys
from pathlib import Path

KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}


def _cell(kind, lines):
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    if kind == "markdown":
        lines = [line[2:] if line.startswith("# ") else line.lstrip("#") for line in lines]
    text = "\n".join(lines)
    source = [line + "\n" for line in text.split("\n")]
    if source:
        source[-1] = source[-1].rstrip("\n")
    cell = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook(source: str) -> dict:
    """Return the notebook (nbformat 4) for one Python source split on ``# %%`` lines."""
    cells, kind, lines = [], None, []
    for line in source.splitlines():
        if line.startswith("# %%"):
            if kind is not None and any(x.strip() for x in lines):
                cells.append(_cell(kind, lines))
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
        else:
            if kind is None:
                kind = "code"
            lines.append(line)
    if kind is not None and any(x.strip() for x in lines):
        cells.append(_cell(kind, lines))
    return {
        "cells": cells,
        "metadata": {"kernelspec": KERNEL, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_all(root: Path) -> list:
    """Write ``notebooks/NN_name.ipynb`` for every ``notebooks/src/NN_name.py``; return the paths."""
    written = []
    for src in sorted((root / "notebooks" / "src").glob("*.py")):
        nb = build_notebook(src.read_text(encoding="utf-8"))
        out = root / "notebooks" / (src.stem + ".ipynb")
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(out)
    return written


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    for path in build_all(base):
        print(f"wrote {path.relative_to(base)}")
