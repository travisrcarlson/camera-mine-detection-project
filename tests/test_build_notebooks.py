import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from build_notebooks import build_notebook  # noqa: E402

SOURCE = """# %% [markdown]
# # Title
# Some words.

# %%
x = 1

# %%
print(x)
"""


def test_build_notebook_splits_cells():
    nb = build_notebook(SOURCE)
    assert nb["nbformat"] == 4
    kinds = [c["cell_type"] for c in nb["cells"]]
    assert kinds == ["markdown", "code", "code"]
    assert "".join(nb["cells"][0]["source"]).startswith("# Title")
    assert "".join(nb["cells"][1]["source"]).strip() == "x = 1"
    assert nb["cells"][1]["outputs"] == []


def test_build_notebook_is_deterministic():
    a = json.dumps(build_notebook(SOURCE), sort_keys=True)
    b = json.dumps(build_notebook(SOURCE), sort_keys=True)
    assert a == b
