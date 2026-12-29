"""Phase 2 benchmarks B1-B3: DuckDB direct-on-Bronze vs Silver, virtual vs pre-joined matrix, extract vs read back.

    python scripts/benchmark_phase2.py --smoke 3000     # wiring check on 3,000 cases per split
    python scripts/benchmark_phase2.py                  # full run -> reports/benchmarks/phase2/results.json

Every measurement runs in its own subprocess (peak USS, DuckDB spill). Temporary artifacts stay in .tmp/phase2_bench,
never in a release. Cases come only from the TRAIN_FIT / TRAIN_STOP / VALIDATION scaffolds; no split map, no TEST.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "credit-risk-data"
BRONZE = DATA / "01_bronze/home_credit_2024"
RELEASE = "SREL_20261110_train_v2"
SILVER = DATA / "02_silver/home_credit_2024/releases" / RELEASE
COMPLETION = ROOT / "data/processed/gold_pit1_completion"
GOLD = COMPLETION / "GREL_20261223_foundation_pit1_completion"
WORK = ROOT / ".tmp/phase2_bench"
REPORT = ROOT / "reports/benchmarks/phase2/results.json"
STEMS = ("train_fit", "train_stop", "validation")
EXPECTED_ROWS = {"train_fit": 828_906, "train_stop": 241_856, "validation": 226_794}
BRONZE_SHARDS = {
    "applprev_1": [f"train_applprev_1_{i}.parquet" for i in range(2)],
    "credit_bureau_a_1": [f"train_credit_bureau_a_1_{i}.parquet" for i in range(4)],
    "credit_bureau_a_2": [f"train_credit_bureau_a_2_{i}.parquet" for i in range(11)],
    "credit_bureau_b_2": ["train_credit_bureau_b_2.parquet"],
}
CONFIG = {"memory_limit": "1500MB", "threads": 2, "preserve_insertion_order": False, "max_temp_directory_size": "20GB"}


def q(path) -> str:
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"


# ---------------------------------------------------------------------------------------------- Canonical Source Views
def canonical_view_sql(paths: list, schema: dict[str, str], safe_null: bool) -> str:
    """Bronze shards projected to the Silver contract: same columns, same types, optionally NaN/Inf -> NULL."""
    cols = []
    for name, dtype in schema.items():
        value = f'CAST("{name}" AS {dtype})'
        if safe_null and dtype.upper() == "DOUBLE":
            value = f"CASE WHEN isfinite({value}) THEN {value} END"
        cols.append(f'{value} AS "{name}"')
    return f"SELECT {', '.join(cols)} FROM read_parquet([{', '.join(q(p) for p in paths)}])"


def source_view(con, source: str, table: str, view: str, safe_null: bool) -> None:
    if source == "bronze":
        from credit_risk.silver.contracts import get_table_contract
        schema = dict(get_table_contract(table).schema)
        con.execute(f"CREATE OR REPLACE TEMP VIEW {view} AS "
                    + canonical_view_sql([BRONZE / n for n in BRONZE_SHARDS[table]], schema, safe_null))
    else:
        from credit_risk.silver.reader import read_silver_table
        read_silver_table(table, release_id=RELEASE, con=con, value_mode="safe_null" if safe_null else "raw_exact").create_view(view)


# ---------------------------------------------------------------------------------------------------------- equivalence
def compare(first: str, second: str, keys: list[str], as_float32: bool = False) -> dict:
    """Exact comparison of two parquet files: schema, row count, NULL counts and per-column value mismatches.

    `as_float32` first casts DOUBLE columns to FLOAT, the precision of the model matrix."""
    con = duckdb.connect(config={"memory_limit": "1500MB", "threads": 2})
    a, b = f"read_parquet({q(first)})", f"read_parquet({q(second)})"
    if as_float32:
        a, b = (f"(SELECT " + ", ".join(f'"{r[0]}"::FLOAT AS "{r[0]}"' if r[1] == "DOUBLE" else f'"{r[0]}"'
                                        for r in con.execute(f"DESCRIBE SELECT * FROM {t}").fetchall()) + f" FROM {t})"
                for t in (a, b))
    schema = [[(r[0], r[1]) for r in con.execute(f"DESCRIBE SELECT * FROM {t}").fetchall()] for t in (a, b)]
    rows = [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in (a, b)]
    result = {"rows": rows, "columns": len(schema[0]), "schema_equal": schema[0] == schema[1], "identical": False}
    if not result["schema_equal"]:
        return result
    names = [n for n, _ in schema[0] if n not in keys]
    nulls = [con.execute(f"SELECT {', '.join(f'count(*) - count(\"{n}\")' for n in names)} FROM {t}").fetchone() for t in (a, b)]
    result["null_total"] = [int(sum(nulls[0])), int(sum(nulls[1]))]
    result["null_counts_differ"] = {n: [x, y] for n, x, y in zip(names, *nulls) if x != y}
    on = " AND ".join(f'a."{k}" = b."{k}"' for k in keys)
    joined = f"{a} a JOIN {b} b ON {on}"
    matched = con.execute(f"SELECT count(*) FROM {joined}").fetchone()[0]
    result["unmatched_keys"] = max(rows) - matched
    diff = con.execute(f"SELECT {', '.join(f'count(*) FILTER (WHERE a.\"{n}\" IS DISTINCT FROM b.\"{n}\")' for n in names)} FROM {joined}").fetchone()
    result["mismatched_values"] = {n: int(d) for n, d in zip(names, diff) if d}
    numeric = [n for n, t in schema[0] if n in result["mismatched_values"] and t in ("DOUBLE", "FLOAT", "BIGINT", "INTEGER")]
    if numeric:  # size of the disagreement, relative to the first file
        rel = ", ".join(f'max(abs(a."{n}" - b."{n}") / nullif(abs(a."{n}"), 0))' for n in numeric)
        result["max_rel_diff"] = dict(zip(numeric, con.execute(f"SELECT {rel} FROM {joined}").fetchone()))
    result["identical"] = bool(rows[0] == rows[1] and not result["unmatched_keys"] and not result["mismatched_values"]
                               and not result["null_counts_differ"])
    return result


# -------------------------------------------------------------------------------------------------------------- arms
class Monitor:
    """Peak unique set size of this process and peak size of its DuckDB spill directory, sampled every 0.2 s."""

    def __init__(self, spill: Path) -> None:
        import psutil
        self.proc, self.spill, self.uss, self.spilled, self.done = psutil.Process(), spill, 0, 0, threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while True:
            self.uss = max(self.uss, self.proc.memory_full_info().uss)
            try:
                self.spilled = max(self.spilled, sum(p.stat().st_size for p in self.spill.rglob("*") if p.is_file()))
            except OSError:
                pass  # spill files disappear while being listed
            if self.done.wait(0.2):
                return

    def stop(self) -> dict:
        self.done.set()
        self.thread.join()
        return {"peak_uss_gb": round(self.uss / 1024**3, 3), "peak_spill_mb": round(self.spilled / 1024**2, 1)}


def scaffold(smoke: int):
    """case_id + date_decision of the three authorised splits; refuses anything else."""
    import pandas as pd
    parts = []
    for stem in STEMS:
        df = pd.read_parquet(GOLD / "scaffolds" / f"{stem}_scaffold.parquet")
        if set(df["internal_subsplit"].str.lower()) != {stem}:
            raise SystemExit(f"{stem} scaffold holds another split")
        df = df.sort_values("case_id")
        if smoke:
            df = df.head(smoke)
        elif len(df) != EXPECTED_ROWS[stem]:
            raise SystemExit(f"{stem}: {len(df)} rows, expected {EXPECTED_ROWS[stem]}")
        parts.append(df.assign(split=stem))
    return pd.concat(parts, ignore_index=True)


def arm_fingerprint(con, source, out, cases) -> dict:
    """Order-independent row hash of the cohort's source rows, per table (Silver accepted rows vs Bronze view)."""
    from credit_risk.silver.contracts import get_table_contract
    con.register("ids", cases[["case_id"]])
    result = {}
    for table in BRONZE_SHARDS:
        source_view(con, source, table, "src", safe_null=False)
        cols = list(get_table_contract(table).schema)
        types = {r[0]: r[1] for r in con.execute("DESCRIBE src").fetchall()}
        row = con.execute(
            f"SELECT count(*), sum(hash({', '.join(f'\"{c}\"' for c in cols)})::HUGEINT), "
            f"{', '.join(f'count(*) - count(\"{c}\")' for c in cols)} FROM src SEMI JOIN ids USING (case_id)").fetchone()
        result[table] = {"rows": row[0], "hash_sum": str(row[1]), "schema": {c: types[c] for c in cols},
                         "null_counts": dict(zip(cols, row[2:]))}
        con.execute("DROP VIEW src")
    return result


def arm_p2(con, source, out, cases) -> dict:
    from credit_risk.models import bureau_depth2_p2_e09 as D
    source_view(con, source, "credit_bureau_a_2", "a2", safe_null=False)
    source_view(con, source, "credit_bureau_b_2", "b2", safe_null=False)
    feats, diags = D.extract_depth2(con, "a2", "b2", cases[["case_id", "date_decision"]], n_partitions=8)
    feats.merge(diags, on="case_id", validate="one_to_one").to_parquet(out / "p2.parquet", index=False)
    return {"rows": len(feats)}


def arm_d01(con, source, out, cases) -> dict:
    from credit_risk.gold.aggregator import aggregate_child_to_gold_scaffold
    from credit_risk.gold.feature_wave1 import get_wave1_feature_specs
    from credit_risk.gold.pit_filter import apply_structural_pit_filter
    spec = get_wave1_feature_specs()[0]
    source_view(con, source, "applprev_1", "applprev_src", safe_null=True)
    for stem in STEMS:
        path = out / f"scaffold_{stem}.parquet"
        cases[cases.split == stem].drop(columns="split").to_parquet(path, index=False)
        child, _ = apply_structural_pit_filter(
            child_rel=con.table("applprev_src"), scaffold_parquet_path=path, pit_date_columns=spec.pit_date_columns, con=con,
            feature_group_name=spec.feature_group_name, source_table_name=spec.source_table_name, subsplit=stem.upper(),
            pit_mode=spec.pit_mode)
        aggregate_child_to_gold_scaffold(spec=spec, child_rel=child, scaffold_parquet_path=path,
                                         output_parquet_path=out / f"d01_{stem}.parquet", con=con, subsplit=stem.upper())
    return {"rows": len(cases)}


def arm_applprev(con, source, out, cases) -> dict:
    from credit_risk.models.sequence_e06_e07 import query_pit_events
    source_view(con, source, "applprev_1", "applprev_src", safe_null=True)
    start = time.perf_counter()
    events = query_pit_events(con, "applprev_src", cases[["case_id", "date_decision"]])
    extracted = time.perf_counter()
    events.to_parquet(out / "applprev_t0.parquet", index=False, compression="zstd")
    return {"rows": len(events), "extract_seconds": round(extracted - start, 1),
            "write_seconds": round(time.perf_counter() - extracted, 1),
            "artifact_mb": round((out / "applprev_t0.parquet").stat().st_size / 1024**2, 1)}


def arm_cba(con, source, out, cases) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from credit_risk.models import hetero_gnn_e08 as E
    source_view(con, source, "credit_bureau_a_1", "cba1", safe_null=True)
    source_view(con, source, "credit_bureau_a_2", "cba2", safe_null=False)
    writer, write_seconds, rows = None, 0.0, 0

    def sink(_k, nodes) -> None:
        nonlocal writer, write_seconds, rows
        t = time.perf_counter()
        table = pa.Table.from_pandas(nodes, preserve_index=False)
        writer = writer or pq.ParquetWriter(out / "cba_contract_t0.parquet", table.schema, compression="zstd")
        writer.write_table(table.cast(writer.schema))
        write_seconds += time.perf_counter() - t
        rows += len(nodes)

    start = time.perf_counter()
    static, audit = E.extract_cba(con, "cba1", "cba2", cases[["case_id", "date_decision"]], n_partitions=8, sink=sink)
    total = time.perf_counter() - start
    writer.close()
    static.to_parquet(out / "cba_static_t0.parquet", index=False)
    files = [out / "cba_contract_t0.parquet", out / "cba_static_t0.parquet"]
    return {"rows": rows, "static_rows": len(static), "audit": audit, "extract_seconds": round(total - write_seconds, 1),
            "write_seconds": round(write_seconds, 1), "artifact_mb": round(sum(f.stat().st_size for f in files) / 1024**2, 1)}


def arm_read(con, source, out, cases) -> dict:
    """Read back the artifacts that the Bronze extraction arms materialised (`source` names the artifact)."""
    import pandas as pd
    files = {"applprev": ["applprev_bronze/applprev_t0.parquet"],
             "cba": ["cba_bronze/cba_contract_t0.parquet", "cba_bronze/cba_static_t0.parquet"]}[source]
    result = {}
    for attempt in ("first", "second"):
        start = time.perf_counter()
        frames = [pd.read_parquet(WORK / f) for f in files]
        result[f"{attempt}_read_seconds"] = round(time.perf_counter() - start, 2)
    result["rows"] = len(frames[0])
    return result


def arm_comp106(con, source, out, cases) -> dict:
    """source = 'matrix' (current pre-joined file) or 'view' (DuckDB view over the Gold feature tables)."""
    import pyarrow.parquet as pq
    sys.path.append(str(ROOT / "scripts/experiments"))
    import kaggle_pit1_completion_suite as K
    matrix = COMPLETION / "matrix"
    manifest = json.loads((matrix / "matrix_manifest.json").read_text(encoding="utf-8"))
    cols = K.define_feature_sets(manifest["columns"])["Comp106"]
    vocab = json.loads((matrix / "categorical_vocabulary_pit1.json").read_text(encoding="utf-8"))
    seconds, casts = {}, {}
    for stem in STEMS:
        path = matrix / f"X_{stem}_pit1_completion.parquet"
        ids = cases[cases.split == stem]["case_id"].to_numpy()
        if source == "matrix":
            start = time.perf_counter()
            table = pq.read_table(path, columns=["case_id", *cols])
            frame = table.to_pandas()
        else:
            start = time.perf_counter()
            types = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({q(path)})").fetchall()}
            joins, origin = [], {}
            for group in sorted(p for p in (GOLD / "feature_tables").iterdir() if p.is_dir()):
                relation = f"read_parquet({q(group / f'{stem}.parquet')})"
                for name, dtype, *_ in con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall():
                    if name in cols:
                        if name in origin:
                            raise SystemExit(f"column {name} is served by two feature tables")
                        origin[name] = (group.name, dtype)
                joins.append(f"LEFT JOIN {relation} {group.name} USING (case_id)")
            if set(cols) - set(origin):
                raise SystemExit(f"columns absent from the feature tables: {sorted(set(cols) - set(origin))}")
            casts = {c: f"{origin[c][1]}->{types[c]}" for c in cols if origin[c][1] != types[c]}
            select = ", ".join(f'CAST({origin[c][0]}."{c}" AS {types[c]}) AS "{c}"' for c in cols)
            con.execute(f"CREATE OR REPLACE TEMP VIEW comp106 AS SELECT s.case_id, {select} FROM "
                        f"read_parquet({q(GOLD / 'scaffolds' / f'{stem}_scaffold.parquet')}) s {' '.join(joins)}")
            frame = con.execute("SELECT * FROM comp106 ORDER BY case_id").df()
        for name, categories in vocab.items():
            if name in frame:
                frame[name] = frame[name].astype(object).astype(K.pd.CategoricalDtype(categories=categories, ordered=False))
        seconds[stem] = round(time.perf_counter() - start, 2)
        if len(ids) == EXPECTED_ROWS[stem] and not (frame["case_id"].to_numpy() == ids).all():
            raise SystemExit(f"{source}/{stem}: case order differs from the scaffold")
        del frame  # the parquet copy below must not stack on top of the loaded frame in the peak
        if source == "view":
            con.execute(f"COPY (SELECT * FROM comp106 ORDER BY case_id) TO {q(out / f'comp106_{stem}.parquet')} (FORMAT PARQUET)")
        else:
            pq.write_table(table, out / f"comp106_{stem}.parquet")
    return {"columns": len(cols), "read_seconds": seconds, "total_read_seconds": round(sum(seconds.values()), 2), "casts": casts}


def arm_bundle(con, source, out, cases) -> dict:
    """P0.2 parity: bundle the serving model (`source` = WEB_PROTO_B), reload it and score the whole VALIDATION matrix."""
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from credit_risk.mlops.bundle import load_model_bundle, save_model_bundle
    models = ROOT / "models/challenger_v5"
    served = models / "pit_remediation/B"
    inputs = {"model": served / "model.txt", "calibrator": served / "calibrator_params.json",
              "predictions": served / "predictions_validation.parquet",
              "vocabulary": models / "categorical_vocabulary_v2.json",
              "matrix": DATA / "03_gold/model_matrices/v5_rev1/X_validation_v2.parquet"}
    booster = lgb.Booster(model_str=inputs["model"].read_text(encoding="utf-8"))
    order = booster.feature_name()
    vocabulary = json.loads(inputs["vocabulary"].read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        save_model_bundle(Path(tmp) / "bundle", booster, feature_order=order,
                          vocabulary={k: v for k, v in vocabulary.items() if k in order}, preprocessing={},
                          calibrator=json.loads(inputs["calibrator"].read_text(encoding="utf-8")),
                          metadata={"model_id": source, "purpose": "parity check, not a release"})
        bundle = load_model_bundle(Path(tmp) / "bundle")
    x = pd.read_parquet(inputs["matrix"], columns=["case_id", *order])
    ref = pd.read_parquet(inputs["predictions"]).set_index("case_id")
    if len(x) != EXPECTED_ROWS["validation"] or len(ref) != len(x) or not ref.index.is_unique or set(x["case_id"]) != set(ref.index):
        raise SystemExit("matrix and reference predictions are not the VALIDATION cohort")
    ref = ref.loc[x["case_id"]]
    return {"rows": len(x), "features": len(order), "categorical_features": len(bundle.vocabulary),
            "max_abs_diff": {"raw": float(np.abs(bundle.predict_raw(x) - ref["raw_pd"].to_numpy()).max()),
                             "calibrated": float(np.abs(bundle.predict_pd(x) - ref["calibrated_pd"].to_numpy()).max())},
            "bundle_manifest_sha256": bundle.manifest_sha256,
            "input_sha256": {k: file_sha256(p) for k, p in inputs.items()}}


ARMS = {"bundle": arm_bundle, "fingerprint": arm_fingerprint, "p2": arm_p2, "d01": arm_d01, "applprev": arm_applprev, "cba": arm_cba,
        "read": arm_read, "comp106": arm_comp106}


def child(arm: str, source: str, rep: str, smoke: int) -> None:
    out = WORK / f"{arm}_{source}{rep}"
    shutil.rmtree(out, ignore_errors=True)
    spill = out / "spill"
    spill.mkdir(parents=True, exist_ok=True)  # Windows may refuse to delete a leftover directory
    cases = scaffold(smoke)
    monitor = Monitor(spill)
    threads = {"threads": 1} if rep == "_t1" else {}  # one thread makes floating-point sums deterministic
    con = duckdb.connect(config={**CONFIG, **threads, "temp_directory": str(spill)})
    start = time.perf_counter()
    try:
        result = ARMS[arm](con, source, out, cases)
        result["seconds"] = round(time.perf_counter() - start, 1)
        result.update(monitor.stop())
    finally:
        con.close()
        shutil.rmtree(spill, ignore_errors=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------- parent
def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def preflight() -> dict:
    """Bronze shards match the locked ingestion manifest; Silver quarantined nothing from the benchmarked tables."""
    lock = json.loads((ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))["bronze"]
    path = ROOT / lock["manifest_path"]
    if file_sha256(path) != lock["manifest_sha256"]:
        raise SystemExit("Bronze manifest differs from DATA_LOCK")
    files = {Path(v["bronze_path"]).name: v for v in json.loads(path.read_text(encoding="utf-8"))["files"].values()}
    for names in BRONZE_SHARDS.values():
        for name in names:
            pinned = files.get(name)
            if pinned is None or file_sha256(BRONZE / name) != pinned["sha256"]:
                raise SystemExit(f"Bronze shard not pinned or changed: {name}")
    counts = {}
    for manifest in SILVER.glob("batches/*/batch_manifest.json"):
        counts.update(json.loads(manifest.read_text(encoding="utf-8"))["row_counts"])
    for table in BRONZE_SHARDS:
        if counts[table]["quarantined"] != 0:
            raise SystemExit(f"{table} has quarantined rows: the Bronze view is not equivalent")
    silver_files = [p for t in BRONZE_SHARDS for p in SILVER.glob(f"batches/*/tables/{t}/*.parquet")]
    return {"silver_source_rows": {t: counts[t] for t in BRONZE_SHARDS},
            "bronze_input_mb": round(sum((BRONZE / n).stat().st_size for v in BRONZE_SHARDS.values() for n in v) / 1024**2, 1),
            "silver_input_mb": round(sum(p.stat().st_size for p in silver_files) / 1024**2, 1),
            "silver_release_total_mb": round(sum(p.stat().st_size for p in SILVER.rglob("*") if p.is_file()) / 1024**2, 1),
            "bronze_total_mb": round(sum(p.stat().st_size for p in BRONZE.rglob("*") if p.is_file()) / 1024**2, 1)}


def run(arm: str, source: str, rep: str, smoke: int, results: dict) -> None:
    key = f"{arm}_{source}{rep}"
    print(f"[{time.strftime('%H:%M:%S')}] {key} ...", flush=True)
    done = subprocess.run([sys.executable, __file__, "--arm", arm, "--source", source, "--rep", rep, "--smoke", str(smoke)], cwd=ROOT)
    if done.returncode:
        raise SystemExit(f"{key} failed with exit code {done.returncode}")
    results["arms"][key] = json.loads((WORK / key / "metrics.json").read_text(encoding="utf-8"))
    print(f"    {({k: v for k, v in results['arms'][key].items() if isinstance(v, (int, float))})}", flush=True)


def equivalence(smoke: int) -> dict:
    p = lambda *parts: str(WORK.joinpath(*parts))  # noqa: E731
    out = {"p2_bronze_vs_silver": compare(p("p2_silver_r1", "p2.parquet"), p("p2_bronze_r1", "p2.parquet"), ["case_id"]),
           "p2_silver_repeat_control": compare(p("p2_silver_r1", "p2.parquet"), p("p2_silver_r2", "p2.parquet"), ["case_id"]),
           "p2_bronze_repeat_control": compare(p("p2_bronze_r1", "p2.parquet"), p("p2_bronze_r2", "p2.parquet"), ["case_id"]),
           "applprev_t0_bronze_vs_silver": compare(p("applprev_silver", "applprev_t0.parquet"), p("applprev_bronze", "applprev_t0.parquet"), ["case_id", "num_group1"]),
           "cba_contract_t0_bronze_vs_silver": compare(p("cba_silver", "cba_contract_t0.parquet"), p("cba_bronze", "cba_contract_t0.parquet"), ["case_id", "rn"]),
           "cba_static_t0_bronze_vs_silver": compare(p("cba_silver", "cba_static_t0.parquet"), p("cba_bronze", "cba_static_t0.parquet"), ["case_id"])}
    for stem in STEMS:
        out[f"d01_{stem}_bronze_vs_silver"] = compare(p("d01_silver_r1", f"d01_{stem}.parquet"), p("d01_bronze_r1", f"d01_{stem}.parquet"), ["case_id"])
        out[f"comp106_{stem}_view_vs_matrix"] = compare(p("comp106_matrix_r1", f"comp106_{stem}.parquet"), p("comp106_view_r1", f"comp106_{stem}.parquet"), ["case_id"])
        d01 = lambda name: p(name, f"d01_{stem}.parquet")  # noqa: E731
        out[f"d01_{stem}_float32_bronze_vs_silver"] = compare(d01("d01_silver_r1"), d01("d01_bronze_r1"), ["case_id"], as_float32=True)
        out[f"d01_{stem}_1thread_bronze_vs_silver"] = compare(d01("d01_silver_t1"), d01("d01_bronze_t1"), ["case_id"])
        out[f"d01_{stem}_silver_repeat_control"] = compare(d01("d01_silver_r1"), d01("d01_silver_r2"), ["case_id"])
        if not smoke:  # controls against artifacts that already exist
            out[f"d01_{stem}_bronze_vs_gold_release"] = compare(str(GOLD / "feature_tables/d01_applprev" / f"{stem}.parquet"), p("d01_bronze_r1", f"d01_{stem}.parquet"), ["case_id"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=int, default=0, help="cases per split; 0 = full cohorts")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--source", default="")
    parser.add_argument("--rep", default="")
    parser.add_argument("--resume", action="store_true", help="keep arms already recorded in the results file")
    args = parser.parse_args()
    if args.arm:
        return child(args.arm, args.source, args.rep, args.smoke)

    target = WORK / "smoke_results.json" if args.smoke else REPORT
    WORK.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    results = {"smoke": args.smoke, "duckdb": duckdb.__version__, "config": CONFIG, "preflight": preflight(), "arms": {}}
    plan = [("fingerprint", "silver", ""), ("fingerprint", "bronze", "")]
    plan += [(arm, source, rep) for arm in ("p2", "d01") for rep in ("_r1", "_r2") for source in ("silver", "bronze")]
    plan += [("d01", source, "_t1") for source in ("silver", "bronze")]
    plan += [("comp106", source, rep) for rep, order in (("_r1", ("matrix", "view")), ("_r2", ("view", "matrix"))) for source in order]
    plan += [("applprev", "silver", ""), ("applprev", "bronze", ""), ("read", "applprev", ""),
             ("cba", "silver", ""), ("cba", "bronze", ""), ("read", "cba", ""), ("bundle", "web_proto_b", "")]
    if args.resume and target.exists():
        previous = json.loads(target.read_text(encoding="utf-8"))
        if previous["smoke"] != args.smoke:
            raise SystemExit("cannot resume across smoke and full runs")
        results["arms"] = previous["arms"]
    for arm, source, rep in plan:
        if f"{arm}_{source}{rep}" in results["arms"]:
            continue
        run(arm, source, rep, args.smoke, results)
        target.write_text(json.dumps(results, indent=2), encoding="utf-8")
    silver, bronze = (results["arms"][f"fingerprint_{s}"] for s in ("silver", "bronze"))
    results["source_rows_identical"] = {t: {k: silver[t][k] == bronze[t][k] for k in ("rows", "hash_sum", "schema", "null_counts")}
                                        for t in BRONZE_SHARDS}
    results["equivalence"] = equivalence(args.smoke)
    target.write_text(json.dumps(results, indent=2), encoding="utf-8")
    parity = results["arms"]["bundle_web_proto_b"]
    target.with_name(("smoke_" if args.smoke else "") + "bundle_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print(f"written {target}")


if __name__ == "__main__":
    main()
