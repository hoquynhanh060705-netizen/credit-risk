#!/usr/bin/env python3
"""scripts/fast_check.py — Fast Static Policy & Guardrail Verification (< 0.2s)

Designed following:
1. Lauren Tan's Inverse Trust Pyramid (AI Engineer CODE 2026):
   - Fast, deterministic static analysis in the inner loop before review.
   - Explicit error messages pointing directly to the root cause and remediation.
2. AI VIET NAM's VQA with Claude Code:
   - AST-based inspection of Python files.
   - Stratified exit codes: 0 = PASS, 1 = WARN, 2 = BLOCKED.
   - Compatible with Claude Code PostToolUse Hook via stdin JSON or direct CLI.

Checks implemented:
- G12: Module Import Boundaries (api vs train/experiments, gold/silver vs api).
- G14: Temporal Split Enforcement (blocks random train_test_split/KFold outside authorized modules).
- G15: Quarantine Perimeter Guard (blocks QUARANTINED_INTERNAL_TEST outside authorized modules).
- G5a: T0 Comparison Operator Inventory (detects drift in date_decision comparisons).
- G6: Split Date Literals Inventory (detects hardcoded split cutoffs outside silver/split_map.py).
- G16: Legacy 134-column matrix entry points (new files must use the pit1 profile loaders; supporting guard only).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

# Repository layout
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "credit_risk"
SCRIPTS_ROOT = REPO_ROOT / "scripts"

# ---------------------------------------------------------------------------
# Check G12: Module Import Boundaries
# ---------------------------------------------------------------------------
def _module_name(path: Path) -> str:
    try:
        parts = list(path.relative_to(SRC_ROOT).with_suffix("").parts)
        return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
    except ValueError:
        return ""

def _is_forbidden_import(source_pkg: str, target: str) -> bool:
    parts = target.split(".")
    if source_pkg == "api":
        return (
            target == "scripts"
            or target.startswith("scripts.")
            or target == "credit_risk.experiments"
            or target.startswith("credit_risk.experiments.")
            or (len(parts) >= 3 and parts[:2] == ["credit_risk", "models"] and parts[2].startswith("train"))
        )
    if source_pkg == "features":
        return any(
            target == prefix or target.startswith(prefix + ".")
            for prefix in ("credit_risk.api", "credit_risk.models", "credit_risk.experiments")
        )
    if source_pkg in ("gold", "silver", "ingestion"):
        return target == "credit_risk.api" or target.startswith("credit_risk.api.")
    return False

def find_forbidden_imports(source_text: str, module_name: str, is_package: bool = False) -> list[tuple[int, str]]:
    """AST import boundary check. Returns (lineno, imported_target)."""
    parts = module_name.split(".")
    source_pkg = parts[1] if len(parts) > 1 and parts[0] == "credit_risk" else ""
    package = parts if is_package else parts[:-1]
    bad: list[tuple[int, str]] = []
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return bad

    for node in ast.walk(tree):
        targets: list[str] = []
        if isinstance(node, ast.Import):
            targets = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ".".join(package[: len(package) - node.level + 1] + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            targets = [base] + [f"{base}.{a.name}" for a in node.names if a.name != "*"]
        bad += [(node.lineno, t) for t in dict.fromkeys(targets) if _is_forbidden_import(source_pkg, t)]
    return sorted(set(bad))

# ---------------------------------------------------------------------------
# Check G14: Temporal Split Enforcement (Chống Random Split)
# ---------------------------------------------------------------------------
FORBIDDEN_SPLIT_FUNCTIONS = {
    "train_test_split",
    "KFold",
    "StratifiedKFold",
    "ShuffleSplit",
    "StratifiedShuffleSplit",
    "GroupKFold",
    "GroupShuffleSplit",
}

AUTHORIZED_SPLIT_FILES = {
    "src/credit_risk/experiments/crossfit.py",
    "src/credit_risk/models/sequence_e06_e07.py",  # Internal GRU validation fold only
}

def find_temporal_split_violations(source_text: str, rel_path: str) -> list[tuple[int, str]]:
    """Detect unauthorized random/cross-validation split functions that violate Temporal OOT."""
    norm_path = rel_path.replace("\\", "/")
    if norm_path.startswith("tests/"):
        return []
    if norm_path in AUTHORIZED_SPLIT_FILES:
        return []

    violations: list[tuple[int, str]] = []
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return violations

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "sklearn.model_selection" in mod or mod.startswith("sklearn.model_selection"):
                for alias in node.names:
                    if alias.name in FORBIDDEN_SPLIT_FUNCTIONS:
                        violations.append((
                            node.lineno,
                            f"Import '{alias.name}' from {mod} violates Temporal OOT. Credit Risk requires temporal split (split_by_month/date) to prevent forward data leakage."
                        ))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sklearn.model_selection" or alias.name.startswith("sklearn.model_selection."):
                    parts = alias.name.split(".")
                    if any(p in FORBIDDEN_SPLIT_FUNCTIONS for p in parts):
                        violations.append((
                            node.lineno,
                            f"Import '{alias.name}' violates Temporal OOT. Credit Risk requires temporal split (split_by_month/date) to prevent forward data leakage."
                        ))
                    elif alias.name == "sklearn.model_selection":
                        violations.append((
                            node.lineno,
                            f"Import '{alias.name}' detected. Ensure no random splitters are used in temporal domains."
                        ))
    return violations

# ---------------------------------------------------------------------------
# Check G15: Quarantine Perimeter Guard (Bảo vệ Holdout Test)
# ---------------------------------------------------------------------------
# Built by concatenation: since G15 also scans scripts/ (M4), a plain literal here would flag the guard itself.
QUARANTINE_IDENTIFIER = "QUARANTINED_" + "INTERNAL_TEST"

AUTHORIZED_QUARANTINE_FILES = {
    "src/credit_risk/silver/split_map.py",
    "src/credit_risk/silver/verification.py",
    "src/credit_risk/gold/scaffold.py",
    "scripts/reproduce_champion_a.py",  # historical legacy exception (Champion A, SPEC-LOCKBOX-EVAL-V1.1 M3/L8)
    "src/credit_risk/lockbox/pipeline.py",  # authorized under DEC-FINAL-TEST-001 (ACCEPTED 2026-12-02)
    "scripts/run_lockbox_evaluation.py",  # authorized under DEC-FINAL-TEST-001 (ACCEPTED 2026-12-02)
}

def find_quarantine_violations(source_text: str, rel_path: str) -> list[tuple[int, str]]:
    """Detect unauthorized references to QUARANTINED_INTERNAL_TEST outside boundary files."""
    norm_path = rel_path.replace("\\", "/")
    if norm_path.startswith("tests/"):
        return []
    if norm_path in AUTHORIZED_QUARANTINE_FILES:
        return []

    if QUARANTINE_IDENTIFIER not in source_text:
        return []

    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return []

    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                docstrings.add(doc)

    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if QUARANTINE_IDENTIFIER in node.value:
                if node.value in docstrings:
                    continue  # Ignore docstrings
                violations.append((
                    node.lineno,
                    f"Reference to '{QUARANTINE_IDENTIFIER}' in string literal outside authorized silver/gold perimeter files. Holdout test data is quarantined and must never be accessed by model or feature extraction code."
                ))
        elif isinstance(node, ast.Name):
            if QUARANTINE_IDENTIFIER in node.id:
                violations.append((
                    node.lineno,
                    f"Reference to '{QUARANTINE_IDENTIFIER}' in identifier outside authorized silver/gold perimeter files. Holdout test data is quarantined and must never be accessed by model or feature extraction code."
                ))
    return sorted(set(violations))

# ---------------------------------------------------------------------------
# Check G5a: T0 Comparison Operator Inventory
# ---------------------------------------------------------------------------
_OP = r"(?<![-=<>!])(?:<=|>=|<>|!=|<|>)(?![=>])"
_T0 = r"(?<![A-Za-z0-9_])(?:[A-Za-z_][A-Za-z0-9_]*\.)?date_decision(?![A-Za-z0-9_])"
_T0_COMPARISON = re.compile(
    _OP + r"[\s]*(?:[A-Za-z_][A-Za-z0-9_]*[\s]*\([\s]*)*" + _T0
    + "|" + _T0 + r"(?:(?:[\s]+AS[\s]+[A-Za-z_][A-Za-z0-9_]*)?[\s]*\))*[\s]*" + _OP,
    re.IGNORECASE,
)

G5A_REVIEWED_INVENTORY = {
    "src/credit_risk/features/builders.py": 3,
    "src/credit_risk/gold/contracts.py": 2,
    "src/credit_risk/gold/feature_wave1.py": 1,
    "src/credit_risk/gold/feature_wave3.py": 2,
    "src/credit_risk/gold/feature_wave4.py": 3,
    "src/credit_risk/gold/pit_filter.py": 2,
}

def find_t0_comparisons(source_text: str, rel_path: str) -> list[tuple[str, int, str]]:
    lines, seen, hits = source_text.splitlines(), set(), []
    for m in _T0_COMPARISON.finditer(source_text):
        n = source_text.count("\n", 0, m.start()) + 1
        if n not in seen:
            seen.add(n)
            hits.append((rel_path, n, lines[n - 1].strip()))
    return hits

# ---------------------------------------------------------------------------
# Check G6: Split Date Literals Inventory
# ---------------------------------------------------------------------------
SPLIT_DATE_LITERALS = ("2019-10-31", "2020-01-01")
G6_REVIEWED_INVENTORY = {
    ("src/credit_risk/silver/split_map.py", "2019-10-31"): 4,
    ("src/credit_risk/silver/split_map.py", "2020-01-01"): 1,
}

def find_split_date_literals(source_text: str, rel_path: str) -> list[tuple[str, str, int]]:
    return [
        (rel_path, lit, n)
        for n, line in enumerate(source_text.splitlines(), 1)
        for lit in SPLIT_DATE_LITERALS
        if lit in line
        for _ in range(line.count(lit))
    ]

# ---------------------------------------------------------------------------
# Check Orchestration & Result Classification
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Check G16: legacy 134-column matrix entry points (Gold pit1, PLAN T2)
# Supporting static guard only: it does not see indirect imports, edits of the frozen files below, or direct artifact reads.
# The real protection of the pit1 pipeline is the runtime execution gate (credit_risk.gold.release_pit1).
# ---------------------------------------------------------------------------
LEGACY_MATRIX_NAMES = frozenset({"load_gold_split", "load_verified_v5_matrices", "build_model_matrix_v5"})
LEGACY_MATRIX_IMPORTERS = frozenset({  # frozen: the files that used these entry points when G16 was introduced
    "scripts/build_model_matrix_v5.py", "scripts/experiments/export_v5_train_stop_predictions.py", "scripts/experiments/run_e04_tabm.py",
    "scripts/experiments/run_task03d_uncertainty.py", "scripts/experiments/run_v5_pit_remediation.py",
    "scripts/experiments/run_v5_sr11_7_clean.py", "scripts/verify_v5_online_parity.py", "src/credit_risk/lockbox/pipeline.py",
    "src/credit_risk/models/__init__.py", "src/credit_risk/models/dataset.py", "src/credit_risk/models/matrix_builder.py",
    "src/credit_risk/models/train_v5.py",
})


def find_legacy_matrix_imports(source_text: str, rel_path: str) -> list[tuple[int, str]]:
    if rel_path in LEGACY_MATRIX_IMPORTERS:
        return []
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return []
    hits: dict[int, str] = {}
    for node in ast.walk(tree):
        name = None
        if isinstance(node, ast.ImportFrom):
            name = next((a.name for a in node.names if a.name in LEGACY_MATRIX_NAMES), None)
        elif isinstance(node, ast.Attribute) and node.attr in LEGACY_MATRIX_NAMES:
            name = node.attr
        elif isinstance(node, ast.Name) and node.id in LEGACY_MATRIX_NAMES:
            name = node.id
        if name:
            hits.setdefault(node.lineno, f"'{name}' loads the legacy 134-column matrix (4 R-P0-02 + 5 tax columns). "
                                         "New code must use the pit1 profile loaders (credit_risk.models.matrix_pit1).")
    return sorted(hits.items())


class Diagnostic(NamedTuple):
    severity: int  # 2: BLOCKER, 1: WARNING
    category: str
    file_path: str
    lineno: int
    message: str

def check_file(path: Path) -> list[Diagnostic]:
    try:
        source_text = path.read_text(encoding="utf-8-sig")
    except Exception as e:
        return [Diagnostic(2, "IO_ERROR", str(path), 0, f"Cannot read file: {e}")]

    try:
        rel_path = path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_path = path.as_posix()

    diagnostics: list[Diagnostic] = []

    # 1. G12 Import boundaries
    mod_name = _module_name(path)
    if mod_name:
        for lineno, target in find_forbidden_imports(source_text, mod_name, path.name == "__init__.py"):
            diagnostics.append(Diagnostic(
                2, "G12_IMPORT_BOUNDARY", rel_path, lineno,
                f"Forbidden import '{target}'. Architecture rule: api cannot import train/experiments; gold/silver/ingestion cannot import api."
            ))

    # 2. G14 Temporal split leakage
    for lineno, msg in find_temporal_split_violations(source_text, rel_path):
        diagnostics.append(Diagnostic(2, "G14_TEMPORAL_SPLIT", rel_path, lineno, msg))

    # 3. G15 Quarantine perimeter
    for lineno, msg in find_quarantine_violations(source_text, rel_path):
        diagnostics.append(Diagnostic(2, "G15_QUARANTINE_PERIMETER", rel_path, lineno, msg))

    # 3b. G16 legacy matrix entry points
    for lineno, msg in find_legacy_matrix_imports(source_text, rel_path):
        diagnostics.append(Diagnostic(2, "G16_LEGACY_MATRIX_IMPORT", rel_path, lineno, msg))

    # 4. G6 Split date literal check (if file in credit_risk and not silver/split_map.py)
    if rel_path.startswith("src/credit_risk/") and not rel_path.endswith("silver/split_map.py"):
        hits = find_split_date_literals(source_text, rel_path)
        for _, lit, lineno in hits:
            diagnostics.append(Diagnostic(
                2, "G6_SPLIT_DATE_LITERAL", rel_path, lineno,
                f"Hardcoded split date literal '{lit}'. Split logic is owned exclusively by 'src/credit_risk/silver/split_map.py'."
            ))

    # 5. G5a T0 comparison drift (if in gold/ or features/ and not in reviewed inventory)
    if rel_path.startswith(("src/credit_risk/gold/", "src/credit_risk/features/")):
        hits = find_t0_comparisons(source_text, rel_path)
        reviewed_count = G5A_REVIEWED_INVENTORY.get(rel_path, 0)
        if len(hits) != reviewed_count:
            diagnostics.append(Diagnostic(
                1, "G5A_T0_COMPARISON_DRIFT", rel_path, 1,
                f"T0 comparison sites drift: found {len(hits)}, reviewed inventory expects {reviewed_count}. Review and update G5A_REVIEWED_INVENTORY."
            ))

    return diagnostics

def check_quarantine_file(path: Path) -> list[Diagnostic]:
    """G15 and G16 (used for scripts/, where the src-only checks G12/G14/G5a/G6 do not apply)."""
    try:
        source_text = path.read_text(encoding="utf-8-sig")
    except Exception as e:
        return [Diagnostic(2, "IO_ERROR", str(path), 0, f"Cannot read file: {e}")]
    rel_path = path.resolve().relative_to(REPO_ROOT).as_posix()
    return ([Diagnostic(2, "G15_QUARANTINE_PERIMETER", rel_path, lineno, msg)
             for lineno, msg in find_quarantine_violations(source_text, rel_path)]
            + [Diagnostic(2, "G16_LEGACY_MATRIX_IMPORT", rel_path, lineno, msg)
               for lineno, msg in find_legacy_matrix_imports(source_text, rel_path)])


def check_all_repo() -> list[Diagnostic]:
    all_diagnostics: list[Diagnostic] = []
    py_files = sorted(PKG_ROOT.rglob("*.py"))
    for py_file in py_files:
        all_diagnostics.extend(check_file(py_file))
    for py_file in sorted(SCRIPTS_ROOT.rglob("*.py")):  # M4: the quarantine perimeter also covers scripts/
        all_diagnostics.extend(check_quarantine_file(py_file))
    return all_diagnostics

def handle_hook_input(raw_input: str) -> list[Diagnostic]:
    """Parse JSON input from Claude Code PostToolUse hook."""
    try:
        data = json.loads(raw_input)
        # Claude Code hook passes tool_input with file_path
        file_path_str = ""
        if isinstance(data, dict):
            if "tool_input" in data and isinstance(data["tool_input"], dict):
                file_path_str = (
                    data["tool_input"].get("file_path")
                    or data["tool_input"].get("path")
                    or data["tool_input"].get("filePath")
                    or ""
                )
            elif "file_path" in data:
                file_path_str = data.get("file_path", "")
            elif "path" in data:
                file_path_str = data.get("path", "")
            elif "filePath" in data:
                file_path_str = data.get("filePath", "")

        if not file_path_str or not file_path_str.endswith(".py"):
            return []

        target_path = Path(file_path_str)
        if not target_path.is_absolute():
            target_path = (REPO_ROOT / target_path).resolve()
        if target_path.exists():
            return check_file(target_path)
    except Exception as e:
        return [Diagnostic(1, "HOOK_PARSE_ERROR", "", 0, f"Hook payload parse error: {e}")]
    return []

def main() -> int:
    parser = argparse.ArgumentParser(description="Credit Risk Fast Static Policy & Guardrail Verification")
    parser.add_argument("--file", type=str, help="Check a specific Python file")
    parser.add_argument("--hook", action="store_true", help="Read tool event JSON from stdin (Claude Code hook mode)")
    parser.add_argument("--json", action="store_true", help="Output diagnostics in JSON format")
    args = parser.parse_args()

    diagnostics: list[Diagnostic] = []

    if args.hook:
        try:
            stdin_data = sys.stdin.read()
            diagnostics = handle_hook_input(stdin_data)
        except Exception as e:
            diagnostics = [Diagnostic(1, "HOOK_ERROR", "", 0, str(e))]
    elif args.file:
        file_path = Path(args.file)
        if not file_path.is_absolute():
            file_path = (REPO_ROOT / file_path).resolve()
        if not file_path.exists():
            print(f"[ERROR] File not found: {args.file}", file=sys.stderr)
            return 2
        diagnostics = check_file(file_path)
    else:
        diagnostics = check_all_repo()

    # Classification
    blockers = [d for d in diagnostics if d.severity == 2]
    warnings = [d for d in diagnostics if d.severity == 1]

    if args.json:
        out = {
            "exit_code": 2 if blockers else (1 if warnings else 0),
            "status": "BLOCKED" if blockers else ("WARN" if warnings else "PASS"),
            "blockers_count": len(blockers),
            "warnings_count": len(warnings),
            "diagnostics": [
                {
                    "severity": "BLOCKER" if d.severity == 2 else "WARNING",
                    "category": d.category,
                    "file": d.file_path,
                    "line": d.lineno,
                    "message": d.message,
                }
                for d in diagnostics
            ],
        }
        print(json.dumps(out, indent=2))
    else:
        if blockers:
            print("======================================================================", file=sys.stderr)
            print(f"[BLOCKED] Fast Check identified {len(blockers)} critical guardrail violation(s):", file=sys.stderr)
            print("======================================================================", file=sys.stderr)
            for b in blockers:
                print(f"  - [{b.category}] {b.file_path}:{b.lineno}: {b.message}", file=sys.stderr)
            print("\nAction required: Fix the architectural violation above before requesting review.", file=sys.stderr)
        elif warnings:
            print(f"[WARN] Fast Check passed with {len(warnings)} warning(s):", file=sys.stderr)
            for w in warnings:
                print(f"  - [{w.category}] {w.file_path}:{w.lineno}: {w.message}", file=sys.stderr)
        else:
            print("[PASS] Fast Check passed: all architectural boundaries and invariants satisfied (0 violations).")

    if blockers:
        return 2
    if warnings:
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
