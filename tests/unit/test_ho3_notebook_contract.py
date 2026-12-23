"""Bounded independent contract checks for the HO3 Kaggle notebook.

Only notebook source is parsed. No notebook cell, data scan, model fit, or
external installation is performed by this bundle.
"""

import ast
import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pytest


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "ho3_hetero_gnn_kaggle.ipynb"


def _cell(index):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "".join(notebook["cells"][index]["source"])


def _function(cell, name, namespace):
    node = next(
        node for node in ast.parse(_cell(cell)).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace[name]


def test_notebook_code_is_syntactically_valid():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 10
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"cell-{index}")


def test_pinned_decoder_rejects_corruption_duplicate_ids_and_bad_targets():
    dtype = np.dtype([("case_id", "<i8"), ("day", "<i4"), ("target", "u1")])
    namespace = {"base64": base64, "hashlib": hashlib, "zlib": zlib,
                 "np": np, "RECORD_DTYPE": dtype}
    decode = _function(2, "decode_pinned", namespace)

    def encode(records):
        raw = records.tobytes()
        compressed = zlib.compress(raw)
        meta = {"compressed_bytes": len(compressed), "raw_bytes": len(raw),
                "compressed_sha256": hashlib.sha256(compressed).hexdigest(),
                "raw_sha256": hashlib.sha256(raw).hexdigest(), "rows": len(records)}
        return base64.b64encode(compressed).decode(), meta

    records = np.array([(10, 18200, 0), (11, 18201, 1)], dtype=dtype)
    payload, meta = encode(records)
    assert np.array_equal(decode(payload, meta), records)
    with pytest.raises(ValueError, match="digest mismatch"):
        decode(payload, {**meta, "compressed_sha256": "0" * 64})
    duplicate_payload, duplicate_meta = encode(np.array([(10, 18200, 0), (10, 18201, 1)], dtype=dtype))
    with pytest.raises(ValueError, match="uniqueness"):
        decode(duplicate_payload, duplicate_meta)
    invalid_payload, invalid_meta = encode(np.array([(10, 18200, 2)], dtype=dtype))
    with pytest.raises(ValueError, match="target"):
        decode(invalid_payload, invalid_meta)


def test_embedded_pinned_population_has_locked_counts_and_date_bounds():
    tree = ast.parse(_cell(2))
    assignments = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"PINNED_META", "TRAIN_PAYLOAD", "VALIDATION_PAYLOAD"}:
                assignments[name] = ast.literal_eval(node.value)
    dtype = np.dtype([("case_id", "<i8"), ("day", "<i4"), ("target", "u1")])
    namespace = {"base64": base64, "hashlib": hashlib, "zlib": zlib,
                 "np": np, "RECORD_DTYPE": dtype}
    decode = _function(2, "decode_pinned", namespace)
    train = decode(assignments["TRAIN_PAYLOAD"], assignments["PINNED_META"]["train"])
    validation = decode(assignments["VALIDATION_PAYLOAD"], assignments["PINNED_META"]["validation"])
    fit_cut = np.datetime64("2019-10-31", "D").astype("int32")
    stop_cut = np.datetime64("2019-12-31", "D").astype("int32")
    val_cut = np.datetime64("2020-04-09", "D").astype("int32")
    assert len(train) == 1_070_762 and len(validation) == 226_794
    assert not np.intersect1d(train["case_id"], validation["case_id"]).size
    assert np.count_nonzero(train["day"] <= fit_cut) == 828_906
    assert np.count_nonzero(train["day"] > fit_cut) == 241_856
    assert np.all(train["day"] <= stop_cut)
    assert np.all((validation["day"] > stop_cut) & (validation["day"] <= val_cut))


def test_numeric_features_fit_only_and_keep_missingness():
    class Column:
        def __init__(self, values):
            self.values = values

        def to_numpy(self):
            return self.values

    class Frame:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, name):
            return Column(self.values[name])

    numeric_features = _function(4, "numeric_features", {"np": np})
    values = np.array([1.0, 3.0, np.nan, 1000.0])
    matrix, stats = numeric_features(Frame({"amount": values}),
                                     np.array([True, True, True, False]), ["amount"])
    assert stats["amount"] == {"median": 2.0, "mean": 2.0,
                               "std": 1.0, "fit_observed": 2}
    assert matrix.dtype == np.float32
    assert np.array_equal(matrix[:, 1], [1, 1, 0, 1])
    assert np.array_equal(matrix[:, 0], [-1, 1, 0, 10])
    with pytest.raises(ValueError, match="infinity"):
        numeric_features(Frame({"amount": np.array([1.0, np.inf])}),
                         np.array([True, False]), ["amount"])


def test_publication_requires_all_or_nothing_for_two_outputs():
    """The published pair must not mix runs if the second replace fails."""
    source = _cell(9)
    tree = ast.parse(source)
    publish = next(node for node in tree.body if isinstance(node, ast.For)
                   and ast.get_source_segment(source, node).startswith("for temporary, destination in staged:"))
    assert len(publish.body) != 1 or not (
        isinstance(publish.body[0], ast.Expr)
        and isinstance(publish.body[0].value, ast.Call)
        and isinstance(publish.body[0].value.func, ast.Attribute)
        and publish.body[0].value.func.attr == "replace"
    ), "Sequential os.replace cannot publish TRAIN and VALIDATION as one atomic pair"
