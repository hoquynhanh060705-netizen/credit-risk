"""Static repository policy tests (stdlib only): G5a T0-comparison inventory, G6 split-date literals, G12 import boundaries.

These are INVENTORY checks: they detect drift from a reviewed baseline. They do not certify PIT correctness.
In particular G5 (the `IS NULL OR` same-day/NULL-date semantics) stays BLOCKED and is deliberately NOT asserted here.
"""
import ast
import json
import re
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.policy

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
PKG = SRC / "credit_risk"


def _py_files(directory: Path):
    return sorted(directory.rglob("*.py"))


def _rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


# --------------------------------------------------------------------------- G5a
# A line mentions `date_decision` AND a comparison operator (<, <=, >, >=). Counts docstrings/SQL/comments alike:
# the point is to flag NEW comparison sites for human review. `->`, `=>`, `<>` are not comparisons.
_OP = r"(?<![-=<>!])(?:<=|>=|<>|!=|<|>)(?![=>])"
_T0 = r"(?<![A-Za-z0-9_])(?:[A-Za-z_][A-Za-z0-9_]*\.)?date_decision(?![A-Za-z0-9_])"
# `<op> [FUNC(]* date_decision` or `date_decision [AS TYPE]) ... <op>`; [\s] spans newlines so wrapped SQL is caught.
_T0_COMPARISON = re.compile(
    _OP + r"[\s]*(?:[A-Za-z_][A-Za-z0-9_]*[\s]*\([\s]*)*" + _T0
    + "|" + _T0 + r"(?:(?:[\s]+AS[\s]+[A-Za-z_][A-Za-z0-9_]*)?[\s]*\))*[\s]*" + _OP, re.IGNORECASE)

# Reviewed 2026-11-21 (count of lines per file in src/credit_risk/gold/). Adding a site requires a reviewed update here.
G5A_REVIEWED_INVENTORY = {
    "src/credit_risk/features/builders.py": 3,
    "src/credit_risk/gold/contracts.py": 2,
    "src/credit_risk/gold/feature_wave1.py": 1,
    "src/credit_risk/gold/feature_wave3.py": 2,
    "src/credit_risk/gold/feature_wave4.py": 3,
    "src/credit_risk/gold/pit_filter.py": 2,
}


def find_t0_comparisons(source_text: str, rel_path: str) -> list[tuple[str, int, str]]:
    """Return (rel_path, lineno, stripped line) per line where a comparison operator touches `date_decision`
    (also across newlines/wrapping casts); lineno is where the match starts, one entry per line."""
    lines, seen, hits = source_text.splitlines(), set(), []
    for m in _T0_COMPARISON.finditer(source_text):
        n = source_text.count("\n", 0, m.start()) + 1
        if n not in seen:
            seen.add(n)
            hits.append((rel_path, n, lines[n - 1].strip()))
    return hits


def diff_inventory(found: Counter, reviewed: dict) -> dict:
    keys = set(found) | set(reviewed)
    return {k: (reviewed.get(k, 0), found.get(k, 0)) for k in sorted(keys) if reviewed.get(k, 0) != found.get(k, 0)}


@pytest.mark.policy
def test_gold_t0_comparison_inventory():
    found: Counter = Counter()
    for folder in ("gold", "features"):
        pkg_dir = PKG / folder
        if pkg_dir.is_dir():
            for path in sorted(pkg_dir.glob("*.py")):
                for rel, _, _ in find_t0_comparisons(path.read_text(encoding="utf-8"), _rel(path)):
                    found[rel] += 1
    assert diff_inventory(found, G5A_REVIEWED_INVENTORY) == {}, "T0 comparison sites changed: review and update G5A_REVIEWED_INVENTORY"


def test_n_p1_05_new_t0_comparison_detected_and_null_clause_not_approved():
    hit = find_t0_comparisons("sql = 'WHERE ev_date <= date_decision'\n", "src/credit_risk/gold/new.py")
    assert [(r, n) for r, n, _ in hit] == [("src/credit_risk/gold/new.py", 1)]
    assert diff_inventory(Counter(G5A_REVIEWED_INVENTORY) + Counter({"src/credit_risk/gold/new.py": 1}), G5A_REVIEWED_INVENTORY) == {
        "src/credit_risk/gold/new.py": (0, 1)}
    # The inventory neither detects nor approves `IS NULL OR` semantics (G5 stays BLOCKED).
    assert find_t0_comparisons("WHERE date_decision IS NULL OR x IS NULL\n", "x.py") == []
    assert find_t0_comparisons("def f() -> date_decision_t: ...\n", "x.py") == []


def test_n_p1_05_multiline_sql_t0_comparison_detected():  # R1-04
    sql = "q = '''\nSELECT 1\nWHERE event_date <\n  sc.date_decision\n'''\n"
    assert [(n, t) for _, n, t in find_t0_comparisons(sql, "x.py")] == [(3, "WHERE event_date <")]
    assert [n for _, n, _ in find_t0_comparisons("WHERE sc.date_decision\n  >= event_date\n", "x.py")] == [1]
    assert [n for _, n, _ in find_t0_comparisons("WHERE d <\n TRY_CAST(CAST(sc.date_decision AS VARCHAR) AS DATE)\n", "x.py")] == [1]
    assert [n for _, n, _ in find_t0_comparisons("WHERE d != date_decision AND d <> sc.date_decision\n", "x.py")] == [1]
    # no operator touching date_decision across the newline -> not a comparison
    assert find_t0_comparisons("SELECT date_decision\nFROM t WHERE a < b\n", "x.py") == []


# --------------------------------------------------------------------------- G6
SPLIT_DATE_LITERALS = ("2019-10-31", "2020-01-01")
# Reviewed 2026-11-21: (file, literal) -> occurrences. Split logic itself is owned by silver/split_map.py.
G6_REVIEWED_INVENTORY = {
    ("src/credit_risk/silver/split_map.py", "2019-10-31"): 4,
    ("src/credit_risk/silver/split_map.py", "2020-01-01"): 1,
}


def find_split_date_literals(source_text: str, rel_path: str) -> list[tuple[str, str, int]]:
    """Return (rel_path, literal, lineno) for every hardcoded split date occurrence."""
    return [(rel_path, lit, n) for n, line in enumerate(source_text.splitlines(), 1)
            for lit in SPLIT_DATE_LITERALS if lit in line for _ in range(line.count(lit))]


def test_split_date_literal_inventory():
    found: Counter = Counter()
    for path in _py_files(PKG):
        for rel, lit, _ in find_split_date_literals(path.read_text(encoding="utf-8"), _rel(path)):
            found[(rel, lit)] += 1
    assert diff_inventory(found, G6_REVIEWED_INVENTORY) == {}, "split date literals changed: review G6_REVIEWED_INVENTORY"


def test_n_p1_06_new_split_literal_detected():
    hit = find_split_date_literals("cut = '2019-10-31'\nstop = date(2020-01-01)\n", "src/credit_risk/api/new.py")
    assert hit == [("src/credit_risk/api/new.py", "2019-10-31", 1), ("src/credit_risk/api/new.py", "2020-01-01", 2)]
    found = Counter((r, lit) for r, lit, _ in hit)
    assert diff_inventory(found, G6_REVIEWED_INVENTORY)  # not in reviewed inventory -> test would fail
    assert find_split_date_literals("x = '2019-10-30'\n", "x.py") == []


# --------------------------------------------------------------------------- G12
def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _forbidden(source_pkg: str, target: str) -> bool:
    parts = target.split(".")
    if source_pkg == "api":
        return (target == "scripts" or target.startswith("scripts.")
                or target == "credit_risk.experiments" or target.startswith("credit_risk.experiments.")
                or (len(parts) >= 3 and parts[:2] == ["credit_risk", "models"] and parts[2].startswith("train")))
    if source_pkg == "features":
        return any(
            target == prefix or target.startswith(prefix + ".")
            for prefix in ("credit_risk.api", "credit_risk.models", "credit_risk.experiments")
        )
    if source_pkg in ("gold", "silver", "ingestion"):
        return target == "credit_risk.api" or target.startswith("credit_risk.api.")
    return False


def find_forbidden_imports(source_text: str, module_name: str, is_package: bool = False) -> list[tuple[int, str]]:
    """AST import-edge check. module_name is dotted (e.g. 'credit_risk.api.app'). Returns (lineno, imported target)."""
    parts = module_name.split(".")
    source_pkg = parts[1] if len(parts) > 1 and parts[0] == "credit_risk" else ""
    package = parts if is_package else parts[:-1]
    bad: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source_text)):
        targets: list[str] = []
        if isinstance(node, ast.Import):
            targets = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ".".join(package[: len(package) - node.level + 1] + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            targets = [base] + [f"{base}.{a.name}" for a in node.names if a.name != "*"]  # `from pkg import submodule`
        bad += [(node.lineno, t) for t in dict.fromkeys(targets) if _forbidden(source_pkg, t)]
    return sorted(set(bad))


def test_module_import_boundaries():
    violations = []
    for path in _py_files(PKG):
        name = _module_name(path)
        for lineno, target in find_forbidden_imports(path.read_text(encoding="utf-8-sig"), name, path.name == "__init__.py"):
            violations.append(f"{_rel(path)}:{lineno} imports {target}")
    assert violations == []


@pytest.mark.parametrize("module,src,expected", [
    ("credit_risk.api.app", "from credit_risk.models.train_v5 import x",
     ["credit_risk.models.train_v5", "credit_risk.models.train_v5.x"]),
    ("credit_risk.api.app", "from credit_risk.models import train_v5", ["credit_risk.models.train_v5"]),
    ("credit_risk.api.app", "import credit_risk.experiments.e01", ["credit_risk.experiments.e01"]),
    ("credit_risk.api.app", "from scripts import verify", ["scripts", "scripts.verify"]),
    ("credit_risk.api.app", "from ..experiments import runner", ["credit_risk.experiments", "credit_risk.experiments.runner"]),
    ("credit_risk.gold.x", "from credit_risk.api import app", ["credit_risk.api", "credit_risk.api.app"]),
    ("credit_risk.silver.x", "import credit_risk.api.config", ["credit_risk.api.config"]),
    ("credit_risk.ingestion.x", "from ..api.config import C", ["credit_risk.api.config", "credit_risk.api.config.C"]),
    ("credit_risk.features.sources", "from credit_risk.api import service", ["credit_risk.api", "credit_risk.api.service"]),
    ("credit_risk.features.registry", "from credit_risk.models import hetero_gnn_e08", ["credit_risk.models", "credit_risk.models.hetero_gnn_e08"]),
])
def test_n_p1_07_forbidden_imports_detected(module, src, expected):
    assert [t for _, t in find_forbidden_imports(src, module)] == expected


@pytest.mark.parametrize("module,src", [
    ("credit_risk.api.app", "from credit_risk.models.inference import x\nimport json"),
    ("credit_risk.api.app", "from credit_risk.gold import contracts"),
    ("credit_risk.gold.x", "from credit_risk.common import paths"),
    ("credit_risk.experiments.e1", "from credit_risk.api import x"),  # only gold/silver/ingestion are restricted
])
def test_n_p1_07_allowed_imports_pass(module, src):
    assert find_forbidden_imports(src, module) == []


# --------------------------------------------------------------------------- G14 & G15 (Fast Check Guardrails)
from scripts.fast_check import (
    find_temporal_split_violations,
    find_quarantine_violations,
    check_file,
    handle_hook_input,
    AUTHORIZED_SPLIT_FILES,
    AUTHORIZED_QUARANTINE_FILES,
)


def test_g14_temporal_split_guard():
    """Assert no unauthorized random splitting functions exist in src/credit_risk."""
    violations = []
    for path in _py_files(PKG):
        rel = _rel(path)
        source = path.read_text(encoding="utf-8-sig")
        for lineno, msg in find_temporal_split_violations(source, rel):
            violations.append(f"{rel}:{lineno}: {msg}")
    assert violations == [], "Unauthorized random split functions detected in repository"


@pytest.mark.parametrize("code,rel_path,should_catch", [
    ("from sklearn.model_selection import train_test_split\n", "src/credit_risk/gold/feature_new.py", True),
    ("from sklearn.model_selection import train_test_split as tts\n", "src/credit_risk/gold/feature_new.py", True),
    ("import sklearn.model_selection as ms\n", "src/credit_risk/gold/feature_new.py", True),
    ("import sklearn.model_selection.train_test_split\n", "src/credit_risk/gold/feature_new.py", True),
    ("from sklearn.model_selection import KFold\n", "src/credit_risk/models/train_new.py", True),
    ("from sklearn.model_selection import KFold as KF\n", "src/credit_risk/models/train_new.py", True),
    ("from sklearn.model_selection import StratifiedKFold\n", "src/credit_risk/silver/split_map.py", True),
    ("from sklearn.model_selection import ShuffleSplit\n", "src/credit_risk/features/engineer.py", True),
    ("import sklearn.model_selection\n", "src/credit_risk/models/bad.py", True),
    # Authorized exceptions
    ("from sklearn.model_selection import StratifiedKFold, train_test_split\n", "src/credit_risk/models/sequence_e06_e07.py", False),
    ("from sklearn.model_selection import StratifiedKFold\n", "src/credit_risk/experiments/crossfit.py", False),
    ("import numpy as np\n", "src/credit_risk/gold/feature_new.py", False),
])
def test_n_g14_temporal_split_violations_detected(code, rel_path, should_catch):
    hits = find_temporal_split_violations(code, rel_path)
    if should_catch:
        assert len(hits) > 0, f"Expected violation not caught for: {code}"
    else:
        assert hits == [], f"Unexpected violation reported for authorized code: {code}"


def test_g15_quarantine_perimeter_guard():
    """Assert no unauthorized references to QUARANTINED_INTERNAL_TEST exist in src/credit_risk or scripts/ (M4)."""
    violations = []
    for path in [*_py_files(PKG), *_py_files(REPO_ROOT / "scripts")]:
        rel = _rel(path)
        source = path.read_text(encoding="utf-8-sig")
        for lineno, msg in find_quarantine_violations(source, rel):
            violations.append(f"{rel}:{lineno}: {msg}")
    assert violations == [], "Unauthorized QUARANTINED_INTERNAL_TEST references detected in repository"


@pytest.mark.parametrize("code,rel_path,should_catch", [
    ("test_rows = df[df['split'] == 'QUARANTINED_INTERNAL_TEST']\n", "src/credit_risk/models/train_v5.py", True),
    ("TARGET = 'QUARANTINED_INTERNAL_TEST'\n", "src/credit_risk/gold/features.py", True),
    ("split_val = QUARANTINED_INTERNAL_TEST\n", "src/credit_risk/models/train_v5.py", True),
    ("# This comment explains QUARANTINED_INTERNAL_TEST safely\n", "src/credit_risk/models/train_v5.py", False),
    ("x = 1  # We never use QUARANTINED_INTERNAL_TEST\n", "src/credit_risk/models/train_v5.py", False),
    ('"""Module docstring mentions QUARANTINED_INTERNAL_TEST safely."""\n', "src/credit_risk/models/train_v5.py", False),
    # Authorized boundary files
    ("q = 'QUARANTINED_INTERNAL_TEST'\n", "src/credit_risk/silver/split_map.py", False),
    ("q = 'QUARANTINED_INTERNAL_TEST'\n", "src/credit_risk/silver/verification.py", False),
    ("q = 'QUARANTINED_INTERNAL_TEST'\n", "src/credit_risk/gold/scaffold.py", False),
    ("q = 'QUARANTINED_INTERNAL_TEST'\n", "scripts/reproduce_champion_a.py", False),  # historical legacy exception (M3/L8)
    # M4 + Step 4: scripts/ is inside the perimeter; Lockbox entry points are allowlisted under DEC-FINAL-TEST-001 (ACCEPTED 2026-12-02)
    ("q = 'QUARANTINED_INTERNAL_TEST'\n", "scripts/run_lockbox_evaluation.py", False),
    ("q = 'QUARANTINED_INTERNAL_TEST'\n", "scripts/experiments/run_any.py", True),
    ("q = 'QUARANTINED_INTERNAL_TEST'\n", "src/credit_risk/lockbox/pipeline.py", False),
    ("q = 'QUARANTINED_INTERNAL_TEST'\n", "src/credit_risk/lockbox/evaluate.py", True),
])
def test_n_g15_quarantine_breach_detected(code, rel_path, should_catch):
    hits = find_quarantine_violations(code, rel_path)
    if should_catch:
        assert len(hits) > 0, f"Expected quarantine breach not caught for: {code}"
    else:
        assert hits == [], f"Unexpected breach reported for: {code}"


def test_fast_check_hook_json_parsing(tmp_path):
    """Test Claude Code PostToolUse hook JSON parser on valid and violating files."""
    bad_py = tmp_path / "bad_code.py"
    bad_py.write_text("from sklearn.model_selection import train_test_split\n", encoding="utf-8")
    
    # Hook payload format with file_path
    payload_file_path = json.dumps({"tool_input": {"file_path": str(bad_py)}})
    diagnostics = handle_hook_input(payload_file_path)
    assert any(d.category == "G14_TEMPORAL_SPLIT" for d in diagnostics)

    # Hook payload format with path
    payload_path = json.dumps({"tool_input": {"path": str(bad_py)}})
    diagnostics_path = handle_hook_input(payload_path)
    assert any(d.category == "G14_TEMPORAL_SPLIT" for d in diagnostics_path)

    # Good file
    good_py = tmp_path / "good_code.py"
    good_py.write_text("import math\ndef f(x): return math.sqrt(x)\n", encoding="utf-8")
    good_payload = json.dumps({"tool_input": {"file_path": str(good_py)}})
    assert handle_hook_input(good_payload) == []


# --------------------------------------------------------------------------- G16 (legacy matrix entry points, pit1 T2)
from scripts.fast_check import LEGACY_MATRIX_IMPORTERS, check_all_repo, find_legacy_matrix_imports  # noqa: E402


@pytest.mark.parametrize("code", [
    "from credit_risk.models.dataset import load_gold_split\n",
    "from credit_risk.models.train_v5 import load_verified_v5_matrices as lv\n",
    "import credit_risk.models.matrix_builder as mb\nmb.build_model_matrix_v5(1)\n",
])
@pytest.mark.parametrize("rel_path", ["src/credit_risk/models/new_trainer.py", "scripts/experiments/run_new.py"])
def test_g16_flags_new_file_importing_load_gold_split(code, rel_path):
    assert find_legacy_matrix_imports(code, rel_path)


def test_g16_allows_frozen_legacy_file():
    code = "from credit_risk.models.dataset import load_gold_split\n"
    for rel_path in LEGACY_MATRIX_IMPORTERS:
        assert find_legacy_matrix_imports(code, rel_path) == []
    assert find_legacy_matrix_imports("import math\n", "src/credit_risk/models/new_trainer.py") == []


def test_fast_check_repo_clean():
    assert [d for d in check_all_repo() if d.category == "G16_LEGACY_MATRIX_IMPORT"] == []
