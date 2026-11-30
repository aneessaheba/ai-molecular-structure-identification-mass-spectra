"""Tests for the Kaggle notebooks built by make_kaggle_notebook.py.

A Kaggle notebook cannot import from members/, and it has no __file__. These tests check
that the model cells respect both, that the team code written out by the first cell is
exactly src/, and that the notebooks on disk match the model files.

Run from the repo root:
    python -m pytest members/Mrnidhi/tests/test_kaggle_notebook.py -q
"""
import ast
from pathlib import Path

import nbformat
import pytest

from members.Mrnidhi import make_kaggle_notebook as builder


def code_cells(path: Path) -> list:
    notebook = nbformat.read(path, as_version=4)
    return [cell.source for cell in notebook.cells if cell.cell_type == "code"]


@pytest.mark.parametrize("source", [builder.model_source(), builder.ranker_source()])
def test_model_cells_run_without_the_repo(source: str) -> None:
    compile(source, "model cell", "exec")              # valid Python
    assert "from members" not in source and "import members" not in source
    assert "__file__" not in source


def test_ranker_cell_reads_the_weights_from_the_kaggle_dataset() -> None:
    source = builder.ranker_source()
    assert "MODEL_PATH = Path(WEIGHTS)" in source
    assert source.rstrip().endswith("print(model.name)")
    assert "model = RankerScorer(ref_dir=REF, exclude_libs=())" in source      # the full library on Kaggle


def test_team_code_cell_holds_src_unchanged() -> None:
    tree = ast.parse(builder.team_code_cell())
    files = next(ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and node.targets[0].id == "FILES")
    on_disk = {p.relative_to(builder.ROOT).as_posix(): p.read_text(encoding="utf-8")
               for p in (builder.ROOT / "src").rglob("*.py")}
    assert files == on_disk
    assert {"src/__init__.py", "src/models/base.py", "src/evaluation/validate.py"} <= set(files)


def test_notebooks_need_no_team_dataset() -> None:
    for path in (builder.OUT, builder.OUT_RANKER):
        assert "casmi-team-src" not in path.read_text()


def test_model_1_notebook_is_up_to_date() -> None:
    assert code_cells(builder.OUT) == [
        builder.team_code_cell(), builder.SETUP, builder.model_source(), builder.SUBMIT,
    ]


def test_model_2_notebook_is_up_to_date() -> None:
    assert code_cells(builder.OUT_RANKER) == [
        builder.team_code_cell(), builder.SETUP, builder.WEIGHTS_CELL,
        builder.module_body("model_entropy.py"), builder.ranker_source(), builder.SUBMIT,
    ]


def test_notebooks_carry_no_saved_output() -> None:
    for path in (builder.OUT, builder.OUT_RANKER):
        notebook = nbformat.read(path, as_version=4)
        assert all(not cell.get("outputs") for cell in notebook.cells if cell.cell_type == "code")
