"""Publish a bounded experimental derivative of the accepted Gold PIT1 release."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from credit_risk.gold import feature_contract as fc
from credit_risk.gold.contracts import (
    GOLD_SUBSPLITS, SUBSPLIT_TO_STEM, SUCCESS_GOLD_FOUNDATION_MARKER,
    assert_no_forbidden_label_columns_in_parquet, validate_allowed_gold_splits,
)
from credit_risk.gold.feature_wave3 import build_d04_bureau_b_table, build_d05_bureau_a_table
from credit_risk.gold.feature_wave4 import build_d08_cashflow_liquidity_table, build_d09_financial_ratios_table
from credit_risk.gold.release_pit1 import FEATURE_GROUPS, gate_contract_columns
from credit_risk.gold.scaffold import verify_upstream_silver_release
from credit_risk.gold.storage import compute_file_sha256, verify_gold_manifest_artifacts
from credit_risk.silver.storage import SilverStorageResolver

RELEASE_ID = "GREL_20261223_foundation_pit1_completion"
OUTPUT = Path("data/processed/gold_pit1_completion")
REBUILT = {
    "d04_bureau_b": build_d04_bureau_b_table,
    "d05_bureau_a": build_d05_bureau_a_table,
    "d08_cashflow_liquidity": build_d08_cashflow_liquidity_table,
}
RATIOS = "d09_financial_ratios"
CHANGED_GROUPS = frozenset((*REBUILT, RATIOS))
TECHNICAL = {
    "housing_type": "All NULL on both training splits",
    "ratio_annuity_to_monthly_income": "Same inputs as debt_service_ratio; differs by rounding",
}
SCOPE = "POST-LOCKBOX EXPLORATORY; PIT structural controls only; availability and snapshot risks remain."
LIMITS = (
    "Bureau A uses the historical Gold slot-date mapping, whose source semantics are unresolved. "
    "An observed pre-decision closed-slot start counts toward row presence; closed values require "
    "a recorded pre-decision repayment date. No closed-slot value is relabelled as active."
)


def completed_contract(removed: dict[str, str]) -> tuple[fc.FeatureContract, ...]:
    if set(removed) - TECHNICAL.keys():
        raise ValueError("Only the approved technical exclusions are allowed")
    by_name = {c.name: c for c in fc.CONTRACT}
    selected = [by_name[n] for n in fc.PHYSICAL_COLUMNS if n not in removed]
    cautions: dict[str, tuple[str, ...]] = {}
    entries = {}
    for column in selected:
        if column.group in REBUILT:
            flags = set(column.caution) - {"NULL_DATE_KEPT"}
            flags.add("SNAPSHOT_UNKNOWN")
            column = replace(column, time_control=fc.TimeControl.EVENT_LT_T0_NULL_EXCLUDED,
                             caution=tuple(sorted(flags)))
        if column.name == "ratio_avg_balance_to_annuity":
            column = replace(column, status=fc.PITStatus.UNVERIFIED)
        entries[column.name] = column
    for name in fc.validate_lineage(tuple(entries.values())):
        column = entries[name]
        flags = set(column.caution)
        for dependency in column.derived_from:
            flags.update(cautions[dependency])
        cautions[name] = tuple(sorted(flags))
    return tuple(replace(c, caution=cautions[c.name]) for c in entries.values())


def _sql(path: Path) -> str:
    return "'" + path.resolve().as_posix().replace("'", "''") + "'"


def _columns(names) -> str:
    return ", ".join('"' + n + '"' for n in names)


def _json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _technical_checks(con, matrix: Path) -> tuple[dict[str, str], dict]:
    results = {}
    for split in ("train_fit", "train_stop"):
        source = _sql(matrix / f"X_{split}_pit1.parquet")
        house, missing, delta = con.execute(f"""
            SELECT count(housing_type),
                   count(*) FILTER (WHERE (debt_service_ratio IS NULL) <> (ratio_annuity_to_monthly_income IS NULL)),
                   max(abs(debt_service_ratio - ratio_annuity_to_monthly_income))
            FROM read_parquet({source})
        """).fetchone()
        results[split] = dict(housing_observed=house, ratio_null_mismatch=missing, ratio_max_delta=delta)
    removed = {}
    if all(v["housing_observed"] == 0 for v in results.values()):
        removed["housing_type"] = TECHNICAL["housing_type"]
    if all(v["ratio_null_mismatch"] == 0 and v["ratio_max_delta"] is not None
           and v["ratio_max_delta"] <= 0.000065 for v in results.values()):
        removed["ratio_annuity_to_monthly_income"] = TECHNICAL["ratio_annuity_to_monthly_income"]
    return removed, results


def _verify_ids(con, data: Path, scaffold: Path, expected: int) -> None:
    reader = lambda p: f"read_parquet({_sql(p)})"
    count, unique = con.execute(f"SELECT count(*), count(DISTINCT case_id) FROM {reader(data)}").fetchone()
    if (count, unique) != (expected, expected):
        raise ValueError(f"Row/unique count mismatch for {data.name}")
    missing = con.execute(f"SELECT count(*) FROM {reader(scaffold)} ANTI JOIN {reader(data)} USING (case_id)").fetchone()[0]
    if missing:
        raise ValueError(f"Scaffold keys missing from {data.name}: {missing}")


def _same_order(con, first: Path, second: Path) -> bool:
    return not con.execute(f"""
        SELECT count(*) FROM read_parquet({_sql(first)}) a
        POSITIONAL JOIN read_parquet({_sql(second)}) b
        WHERE a.case_id IS DISTINCT FROM b.case_id OR a.case_id IS NULL OR b.case_id IS NULL
    """).fetchone()[0]


def _sha_inventory(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): compute_file_sha256(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def _matrix_split(con, old_x: Path, new_x: Path, gold: Path, split: str, contract) -> None:
    fields = pq.read_schema(old_x)
    schema = pa.schema([fields.field(name) for name in ["case_id", *(c.name for c in contract)]])
    joins = []
    aliases = {}
    for i, group in enumerate(FEATURE_GROUPS):
        if group in CHANGED_GROUPS:
            alias = f"g{i}"
            aliases[group] = alias
            joins.append(f"LEFT JOIN read_parquet({_sql(gold / 'feature_tables' / group / (split + '.parquet'))}) {alias} USING(case_id)")
    predictors = ", ".join(f'{aliases.get(c.group, "p")}."{c.name}"' for c in contract)
    query = f"SELECT p.case_id, {predictors} FROM read_parquet({_sql(old_x)}) p {' '.join(joins)} ORDER BY p.case_id"
    with pq.ParquetWriter(new_x, schema, compression="zstd") as writer:
        for batch in con.execute(query).to_arrow_reader(65536):
            writer.write_batch(batch.cast(schema))


def read_matrix_features(matrix: Path, subsplit: str, columns: tuple[str, ...]) -> pa.Table:
    """Project the requested predictors and case_id from an approved dataset split."""
    (subsplit,) = validate_allowed_gold_splits([subsplit])
    manifest = json.loads((matrix / "matrix_manifest.json").read_text(encoding="utf-8"))
    if not columns or len(columns) != len(set(columns)) or set(columns) - set(manifest["columns"]):
        raise ValueError("Unknown, repeated or empty feature selection")
    stem = SUBSPLIT_TO_STEM[subsplit]
    path = matrix / f"X_{stem}_pit1_completion.parquet"
    if manifest["test_rows"] != 0 or compute_file_sha256(path) != manifest["files"][path.name]["sha256"]:
        raise ValueError("Matrix payload differs from its manifest")
    return pq.read_table(path, columns=["case_id", *columns])


def publish(repo: Path) -> Path:
    """Build both outputs in one sibling staging directory and publish by rename."""
    validate_allowed_gold_splits(GOLD_SUBSPLITS)
    output = repo / OUTPUT
    if output.exists() or not output.resolve().is_relative_to(repo.resolve()):
        raise FileExistsError(f"Output already exists or escapes the workspace: {output}")
    lock_path = repo / "docs/handoffs/gold_pit1_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    parent = Path(lock["release"]["path"])
    old_matrix = Path(lock["matrix"]["dir"])
    gold_name, matrix_name = "gold_release_manifest.json", "matrix_manifest.json"
    if (compute_file_sha256(parent / gold_name) != lock["release"]["manifest_sha256"]
            or compute_file_sha256(old_matrix / matrix_name) != lock["matrix"]["manifest_sha256"]
            or not (parent / SUCCESS_GOLD_FOUNDATION_MARKER).is_file()):
        raise ValueError("Parent release or matrix differs from the accepted lock")
    verify_gold_manifest_artifacts(parent)
    gate_contract_columns(parent / "feature_tables")
    parent_manifest = json.loads((parent / gold_name).read_text(encoding="utf-8"))
    old_manifest = json.loads((old_matrix / matrix_name).read_text(encoding="utf-8"))
    if (parent_manifest["test_rows"] != 0 or old_manifest["test_rows"] != 0
            or old_manifest["gold_manifest_sha256"] != lock["release"]["manifest_sha256"]
            or parent_manifest["feature_contract_sha256"] != fc.contract_sha256()):
        raise ValueError("Parent split perimeter or contract mismatch")
    vocabulary = old_manifest["categorical_vocabulary_file"]
    expected = {name: item["sha256"] for name, item in old_manifest["files"].items()}
    expected[vocabulary] = old_manifest["categorical_vocabulary_file_sha256"]
    if any(compute_file_sha256(old_matrix / n) != h for n, h in expected.items()):
        raise ValueError("Accepted parent matrix payload mismatch")
    silver_id = parent_manifest["source_silver_release_id"]
    silver_lock = json.loads((repo / "DATA_LOCK.json").read_text(encoding="utf-8"))["silver"]
    if (silver_id != silver_lock["release_id"] or
            compute_file_sha256(repo / silver_lock["manifest_path"]) != silver_lock["manifest_sha256"]):
        raise ValueError("Parent Silver release differs from DATA_LOCK")
    resolver = SilverStorageResolver()
    verify_upstream_silver_release(silver_id, resolver)
    protected = [parent, old_matrix, repo / "docs/handoffs", repo / "models/challenger_v5/gold_pit1",
                 repo / "models/challenger_v5/gold_pit1_stability", repo / "reports/experiments/gold_pit1",
                 repo / "reports/experiments/d126_decision_stability", repo / "reports/experiments/d126_threshold_analysis"]
    before = {str(p): _sha_inventory(p) for p in protected}
    lock_sha = compute_file_sha256(repo / "DATA_LOCK.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".gold_pit1_completion_") as tmp:
        bundle = Path(tmp) / output.name
        gold, matrix = bundle / RELEASE_ID, bundle / "matrix"
        matrix.mkdir(parents=True)
        shutil.copytree(parent / "scaffolds", gold / "scaffolds")
        shutil.copytree(parent / "labels", gold / "labels")
        con = duckdb.connect(config={"threads": 2, "memory_limit": "950MB", "preserve_insertion_order": False,
                                     "temp_directory": str(Path(tmp) / "spill"), "max_temp_directory_size": "8GB"})
        try:
            removed, technical = _technical_checks(con, old_matrix)
            contract = completed_contract(removed)
            grouped = {g: [c.name for c in contract if c.group == g] for g in FEATURE_GROUPS}
            vocab = json.loads((old_matrix / vocabulary).read_text(encoding="utf-8"))
            vocab = {k: v for k, v in vocab.items() if k not in removed}
            _json(matrix / vocabulary, vocab)
            changes, diagnostics, coverage = {}, {}, {}
            for subsplit in GOLD_SUBSPLITS:
                split = SUBSPLIT_TO_STEM[subsplit]
                scaffold = gold / "scaffolds" / f"{split}_scaffold.parquet"
                n = lock["release"]["scaffold_rows"][subsplit]
                if con.execute(f"SELECT DISTINCT internal_subsplit FROM read_parquet({_sql(scaffold)})").fetchall() != [(subsplit,)]:
                    raise ValueError(f"Unexpected split membership in {scaffold.name}")
                _verify_ids(con, scaffold, scaffold, n)
                diagnostics[split] = {}
                raw = Path(tmp) / "rebuilt.parquet"
                for group in FEATURE_GROUPS:
                    filename = f"{split}.parquet"
                    src = parent / "feature_tables" / group / filename
                    dst = gold / "feature_tables" / group / filename
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    projection_source = src
                    if group in REBUILT:
                        diagnostics[split][group] = REBUILT[group](scaffold, silver_id, subsplit, resolver, raw, con,
                                                                   strict_history=True)
                        projection_source = raw
                    elif group == RATIOS:
                        g = gold / "feature_tables"
                        build_d09_financial_ratios_table(scaffold, g / FEATURE_GROUPS[1] / filename,
                                                       g / FEATURE_GROUPS[2] / filename, g / FEATURE_GROUPS[4] / filename,
                                                       g / FEATURE_GROUPS[7] / filename, raw, con)
                        projection_source = raw
                    if group not in CHANGED_GROUPS and not (set(pq.read_schema(src).names) & removed.keys()):
                        shutil.copyfile(src, dst)
                    else:
                        con.execute(f"COPY (SELECT {_columns(['case_id', *grouped[group]])} "
                                    f"FROM read_parquet({_sql(projection_source)}) ORDER BY case_id) "
                                    f"TO {_sql(dst)} (FORMAT PARQUET, COMPRESSION ZSTD)")
                    if projection_source == raw:
                        raw.unlink()
                    assert_no_forbidden_label_columns_in_parquet(dst)
                    _verify_ids(con, dst, scaffold, n)
                previous_x = old_matrix / f"X_{split}_pit1.parquet"
                x = matrix / f"X_{split}_pit1_completion.parquet"
                y = matrix / f"y_{split}_pit1_completion.parquet"
                shutil.copyfile(old_matrix / f"y_{split}_pit1.parquet", y)
                _matrix_split(con, previous_x, x, gold, split, contract)
                if not _same_order(con, x, previous_x) or not _same_order(con, x, y):
                    raise ValueError(f"Row ordering changed for {split}")
                names = [c.name for c in contract]
                deltas = ", ".join(f'count(*) FILTER (WHERE a."{c}" IS DISTINCT FROM b."{c}")' for c in names)
                vals = con.execute(f"SELECT {deltas} FROM read_parquet({_sql(previous_x)}) a "
                                   f"POSITIONAL JOIN read_parquet({_sql(x)}) b").fetchone()
                changes[split] = dict(zip(names, vals))
                if any(changes[split][c.name] for c in contract if c.group not in CHANGED_GROUPS):
                    raise ValueError(f"Untouched predictors changed on {split}")
                observed = ", ".join(f'count("{c}")' for c in names)
                coverage[split] = dict(zip(names, con.execute(
                    f"SELECT {observed} FROM read_parquet({_sql(x)})").fetchone()))
                print(f"{subsplit}: {n:,} rows, {len(contract)} predictors verified", flush=True)
        finally:
            con.close()
        columns = [c.name for c in contract]
        lineage = [asdict(c) for c in contract]
        shared = dict(pit_certification="NONE", test_rows=0, scope=SCOPE, limitations=LIMITS,
                      physical_feature_count=len(columns), feature_contract_sha256=hashlib.sha256(
                          json.dumps(lineage, sort_keys=True).encode()).hexdigest())
        gold_files = _sha_inventory(gold)
        _json(gold / gold_name, dict(shared, gold_release_id=RELEASE_ID, status="COMMITTED",
              source_silver_release_id=silver_id, feature_groups=list(FEATURE_GROUPS),
              parent_gold_release_id=lock["release"]["release_id"], parent_manifest_sha256=lock["release"]["manifest_sha256"],
              artifacts={p: dict(sha256=h, rows=pq.ParquetFile(gold / p).metadata.num_rows,
                                size_bytes=(gold / p).stat().st_size) for p, h in gold_files.items()}))
        verify_gold_manifest_artifacts(gold)
        matrix_files = _sha_inventory(matrix)
        _json(matrix / matrix_name, dict(shared, gold_release_id=RELEASE_ID,
              gold_manifest_sha256=compute_file_sha256(gold / gold_name), columns=columns,
              categorical_vocabulary_file=vocabulary, rows=old_manifest["rows"],
              files={p: dict(sha256=h) for p, h in matrix_files.items()}))
        _json(bundle / "feature_contract.json", dict(shared, columns=lineage))
        by_name = {c.name: c for c in contract}
        summary = {}
        with (bundle / "feature_disposition.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["group", "column", "disposition", "reason", "pit_status", "caution",
                             *(f"{s}_changed_rows" for s in changes), *(f"{s}_observed" for s in coverage)])
            for c in fc.CONTRACT:
                if c.name not in fc.PHYSICAL_COLUMNS:
                    continue
                new = by_name.get(c.name, c)
                if c.name in removed:
                    state, reason = "DROP", removed[c.name]
                elif c.group in CHANGED_GROUPS:
                    state, reason = "REBUILD", "Recomputed from filtered source or corrected input lineage"
                else:
                    state, reason = "KEEP", "Accepted PIT1 values copied"
                summary.setdefault(c.group, Counter())[state] += 1
                writer.writerow([c.group, c.name, state, reason, new.status.value, "|".join(new.caution),
                                 *(d.get(c.name, "") for d in changes.values()), *(d.get(c.name, "") for d in coverage.values())])
        if before != {str(p): _sha_inventory(p) for p in protected} or lock_sha != compute_file_sha256(repo / "DATA_LOCK.json"):
            raise ValueError("Protected historical artifact changed")
        _json(bundle / "report.json", dict(shared, rebuilt_groups=diagnostics, by_group=summary,
              removed=removed, technical_checks=technical, protected_files=sum(map(len, before.values())) + 1,
              unresolved_r_p0_02=sum("R_P0_02_UNRESOLVED" in c.caution for c in contract),
              changed_rows_by_feature=changes, non_null_by_feature=coverage))
        _json(gold / SUCCESS_GOLD_FOUNDATION_MARKER, {"gold_release_id": RELEASE_ID, "status": "COMMITTED"})
        bundle.rename(output)
    return output
