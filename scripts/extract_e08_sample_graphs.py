"""Extract 4 VALIDATION ego-graphs for the research UI (SPEC-UI-POLISH-AUTH-GRAPH-V1.1, WS-GRAPH 3.1, M2-M4).

    .venv\\Scripts\\python.exe scripts/extract_e08_sample_graphs.py

Read-only and VALIDATION-only: the scaffold is y_validation_v2.parquet, so TEST / the quarantined holdout are never queried. The E08 preprocessing is
replayed exactly with the FROZEN artifacts (no refit): E06 sequence meta, the TRAIN_FIT cba / case scalers stored in the E08 audit, cap_last_k(20), and the
fold-0 supervised GNN. Fail-closed checks: (1) re-exporting case 42347 reproduces the locked sample_case_property_graph.json (< 1e-6), (2) k_prev / k_cba
of every extracted case equal the E08 diagnostics, (3) every non-null days_before_t0 is > 0 (strictly before T0), (4) the locked file is not modified.
Output: models/challenger_v5/hetero_gnn/ui_sample_graphs.json (deterministic bytes: no timestamps).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(REPO_ROOT / "scripts" / "experiments"))

import run_e06_e07_sequence as e67  # noqa: E402  (SILVER_RELEASE shared with the E08 run)
from credit_risk.models import hetero_gnn_e08 as G  # noqa: E402
from credit_risk.models import sequence_e06_e07 as S  # noqa: E402
from credit_risk.silver.reader import read_silver_table  # noqa: E402

SPEC_ID = "SPEC-UI-POLISH-AUTH-GRAPH-V1.1"
HG = REPO_ROOT / "models" / "challenger_v5" / "hetero_gnn"
LOCKED = HG / "sample_case_property_graph.json"
OUT = HG / "ui_sample_graphs.json"
META = HG / "sequence_preprocessor_meta_e08.json"
MODEL = HG / "e08_sup_fold0.pt"
DIAG = HG / "diagnostics_validation_e08_hetero_gnn.parquet"
AUDIT = REPO_ROOT / "reports" / "experiments" / "e08_hetero_gnn_audit.json"
ROUTING = REPO_ROOT / "models" / "challenger_v5" / "e10_routing"
PRED = ROUTING / "predictions_validation_ens_e10_gated_lr.parquet"
POLICY = ROUTING / "routing_policy_e10.json"
MATRIX_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1"
ORIGINAL_CASE, N_CANDIDATES, PARITY_TOL = 42347, 25, 1e-6
PREV_DECLINED = S.FEATURE_NAMES.index("status_declined")
CBA_WARN = [G.CBA_FEATURE_NAMES.index(c) for c in ("has_any_overdue", "has_recent_6m_dpd_gt0")]


def fail(msg: str) -> None:
    raise SystemExit(f"EXTRACT FAIL-CLOSED: {msg}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def zone(pd_: float, z: dict[str, Any]) -> str:
    if pd_ < z["AUTO_APPROVE"]["pd_lt"]:
        return "AUTO_APPROVE"
    return "AUTO_REJECT" if pd_ > z["AUTO_REJECT"]["pd_gt"] else "MAKER_CHECKER_REVIEW"


def select_candidates(v: pd.DataFrame, zones: dict[str, Any]) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Deterministic candidate lists (final picks are made after extraction, see `pick`)."""
    rev = [zones[c]["MAKER_CHECKER_REVIEW"] for c in ("capacity_10pct", "capacity_20pct")]
    lo, hi = max(r["pd_ge"] for r in rev), min(r["pd_le"] for r in rev)  # grey zone of BOTH capacities (M3)
    reject_gt = max(zones[c]["AUTO_REJECT"]["pd_gt"] for c in ("capacity_10pct", "capacity_20pct"))
    both = (v["e08_k_prev"] >= 2) & (v["e08_k_cba"] >= 2)
    grey = v[both & v["pd"].between(lo, hi)].assign(dist=lambda d: (d["pd"] - (lo + hi) / 2).abs()).sort_values(["dist", "case_id"])
    high = v[both & (v["target"] == 1) & (v["pd"] > reject_gt)].sort_values(["pd", "case_id"], ascending=[False, True])
    empty = v[(v["e08_k_prev"] == 0) & (v["e08_k_cba"] == 0)].sort_values("case_id")
    cands = {"e08_original": [ORIGINAL_CASE], "grey_zone": grey["case_id"].head(N_CANDIDATES).tolist(),
             "high_risk_default": high["case_id"].head(N_CANDIDATES).tolist(), "no_history": empty["case_id"].head(1).tolist()}
    if not all(cands.values()):
        fail(f"no candidate for {[k for k, c in cands.items() if not c]}")
    rules = {"grey_zone": f"pd in [{lo:.6f}, {hi:.6f}] (grey zone at both 10% and 20% capacity), k_prev >= 2 and k_cba >= 2, closest to the window midpoint",
             "high_risk_default": f"target == 1, pd > {reject_gt:.6f}, k_prev >= 2 and k_cba >= 2, highest pd that shows a declined / overdue signal",
             "no_history": "k_prev == 0 and k_cba == 0, smallest case_id", "e08_original": "the locked E08 sample case (zone taken from its pd, not assumed)",
             "score_source": "ens_e10_gated_lr (VALIDATION, SIMULATION_ONLY routing policy)"}
    return cands, rules


def extract(cases: pd.DataFrame, audit: dict[str, Any]) -> tuple[G.RaggedHeteroGraph, np.ndarray, np.ndarray]:
    """Replay the E08 phase-1 / phase-2 preprocessing for `cases` only (case_id, date_decision). Returns graph + raw days per prev / cba node."""
    spill = REPO_ROOT / ".tmp" / "extract_e08_sample_graphs_spill"
    con = G.make_connection(spill)
    try:
        read_silver_table("applprev_1", release_id=e67.SILVER_RELEASE, con=con).create_view("applprev_src")
        ev = S.query_pit_events(con, "applprev_src", cases)
        if (ev["cdays"] >= ev["t0days"]).any():
            fail("an applprev event is not strictly before T0")
        read_silver_table("credit_bureau_a_1", release_id=e67.SILVER_RELEASE, con=con).create_view("cba1_src")
        read_silver_table("credit_bureau_a_2", release_id=e67.SILVER_RELEASE, con=con, value_mode="raw_exact").create_view("cba2_src")
        chunks: list[pd.DataFrame] = []
        G.extract_cba(con, "cba1_src", "cba2_src", cases, 1, sink=lambda k, df: chunks.append(df))
    finally:
        con.close()
        shutil.rmtree(spill, ignore_errors=True)
    cid = cases["case_id"].to_numpy(np.int64)
    t0 = pd.to_datetime(cases["date_decision"]).to_numpy().astype("datetime64[D]").astype(np.int64).astype(np.int32)

    # previous applications: frozen E06 meta, full sequence first (inter-event gaps), then the 20 events closest to T0
    store = S.build_ragged(ev, cid, t0, S.load_meta(META))
    off_prev, pos = G.cap_last_k(store.offsets, G.K_MAX)
    prev_days = (np.repeat(store.t0days, store.n_ev) - store.cdays)[pos].astype(np.int64)

    # bureau contracts: raw log1p nodes in E08 priority order, z-scored with the TRAIN_FIT scaler of the E08 run
    nodes = pd.concat(chunks, ignore_index=True)
    nodes = nodes.assign(o=pd.Index(cid).get_indexer(nodes["case_id"])).sort_values(["o", "rn"]).reset_index(drop=True)
    if (nodes["o"] < 0).any():
        fail("a bureau node belongs to a case outside the scaffold")
    counts = np.bincount(nodes["o"], minlength=len(cid))
    if counts.max(initial=0) > G.K_MAX or not all(np.array_equal(g["rn"].to_numpy(), np.arange(1, len(g) + 1)) for _, g in nodes.groupby("o")):
        fail("bureau node ranks are not 1..k per case")
    raw = nodes[[f"x{i}" for i in range(G.D_CBA)]].to_numpy(np.float32)
    x_cba = raw.copy()
    x_cba[:, :G.N_CBA_CONT] = G.apply_cba_scaler(raw[:, :G.N_CBA_CONT], audit["cba_scaler"])
    days = np.expm1(raw[:, 0].astype(np.float64))  # x0 = ln(1 + date_diff('day', start_d, t0)); NaN when the start date is unknown
    cba_days = np.where(np.isfinite(days), np.round(days), np.nan)
    if np.nanmax(np.abs(days - cba_days), initial=0.0) > 0.05:
        fail("bureau day counts do not invert to whole days")

    frame = pq.read_table(MATRIX_DIR / "X_validation_v2.parquet", columns=["case_id"] + G.CASE_COLS, filters=[("case_id", "in", cid.tolist())]).to_pandas()
    frame = frame.set_index("case_id").loc[cid].reset_index()
    k_prev, k_cba = np.diff(off_prev), counts
    graph = G.RaggedHeteroGraph(
        case_id=cid, case_x=G.build_case_matrix(G.case_transform(frame), audit["case_scaler"], k_prev, k_cba),
        offsets_prev=off_prev, x_prev=np.ascontiguousarray(store.x[pos]), obs_prev=G.prev_observed_mask(store)[pos],
        offsets_cba=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64), x_cba=x_cba, obs_cba=np.isfinite(raw[:, :G.N_CBA_CONT]).astype(np.uint8))
    return graph, prev_days, cba_days


def max_diff(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Structural equality of nodes + relationships (ids, labels, keys) and the max absolute numeric difference."""
    worst = 0.0
    for key in ("nodes", "relationships"):
        if len(a[key]) != len(b[key]):
            fail(f"parity: {key} count {len(a[key])} != {len(b[key])}")
        for x, y in zip(a[key], b[key]):
            if {k: v for k, v in x.items() if k != "properties"} != {k: v for k, v in y.items() if k != "properties"} or x["properties"].keys() != y["properties"].keys():
                fail(f"parity: {x.get('id')} differs structurally")
            worst = max([worst] + [abs(float(x["properties"][k]) - float(y["properties"][k])) for k in x["properties"]])
    return worst


def warning_signal(graph: G.RaggedHeteroGraph, r: int) -> bool:
    p0, p1 = graph.offsets_prev[r], graph.offsets_prev[r + 1]
    c0, c1 = graph.offsets_cba[r], graph.offsets_cba[r + 1]
    return bool((graph.x_prev[p0:p1, PREV_DECLINED] == 1).any() or (graph.x_cba[c0:c1][:, CBA_WARN] == 1).any())


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    locked_sha = sha256(LOCKED)
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))["phase2"]
    if (len(audit["cba_scaler"]["mean"]), len(audit["case_scaler"]["mean"])) != (G.N_CBA_CONT, 8):
        fail("unexpected scaler dimensions in the E08 audit")
    zones = json.loads(POLICY.read_text(encoding="utf-8"))["zones_by_capacity"]

    y = pd.read_parquet(MATRIX_DIR / "y_validation_v2.parquet")
    pred = pd.read_parquet(PRED, columns=["case_id", "y_score"]).rename(columns={"y_score": "pd"})
    diag = pd.read_parquet(DIAG, columns=["case_id", "e08_k_prev", "e08_k_cba"])
    if not (len(y) == len(pred) == len(diag) == 226_794 and np.array_equal(y["case_id"], pred["case_id"]) and np.array_equal(y["case_id"], diag["case_id"])):
        fail("VALIDATION scaffold, E10 predictions and E08 diagnostics are not 1:1")
    v = pd.concat([y, pred[["pd"]], diag[["e08_k_prev", "e08_k_cba"]]], axis=1)
    cands, rules = select_candidates(v, zones)
    order = list(dict.fromkeys(c for lst in cands.values() for c in lst))
    cases = v.set_index("case_id").loc[order, ["date_decision"]].reset_index()
    cases["date_decision"] = pd.to_datetime(cases["date_decision"]).dt.strftime("%Y-%m-%d")
    print(f"[1/4] {len(order)} VALIDATION candidates: " + ", ".join(f"{k}={len(c)}" for k, c in cands.items()), flush=True)

    graph, prev_days, cba_days = extract(cases, audit)
    want = v.set_index("case_id").loc[order]
    if not (np.array_equal(graph.k_prev, want["e08_k_prev"].to_numpy()) and np.array_equal(graph.k_cba, want["e08_k_cba"].to_numpy())):
        fail("extracted k_prev / k_cba differ from the E08 diagnostics")
    print(f"[2/4] graph rebuilt: {int(graph.k_prev.sum())} prev + {int(graph.k_cba.sum())} bureau nodes, k matches E08 diagnostics", flush=True)

    model = G.HeteroEgoGNN()
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    locked = json.loads(LOCKED.read_text(encoding="utf-8"))
    original = G.export_case_property_graph(graph, model, ORIGINAL_CASE)
    diff = max_diff(original, locked)
    if not diff < PARITY_TOL:
        fail(f"parity: case {ORIGINAL_CASE} max |diff| {diff:.3g} >= {PARITY_TOL}")
    print(f"[3/4] parity {ORIGINAL_CASE}: {len(original['nodes'])} nodes / {len(original['relationships'])} relationships, max |diff| = {diff:.3g} < {PARITY_TOL}", flush=True)

    row = {c: i for i, c in enumerate(order)}
    picks = {"e08_original": ORIGINAL_CASE, "grey_zone": cands["grey_zone"][0],
             "high_risk_default": next((c for c in cands["high_risk_default"] if warning_signal(graph, row[c])), None), "no_history": cands["no_history"][0]}
    if picks["high_risk_default"] is None:
        fail("no high-risk defaulted candidate shows a declined / overdue signal")
    out_cases = []
    for key, cid in picks.items():
        r = row[cid]
        g = G.export_case_property_graph(graph, model, cid)
        p_days = prev_days[graph.offsets_prev[r]:graph.offsets_prev[r + 1]]
        c_days = cba_days[graph.offsets_cba[r]:graph.offsets_cba[r + 1]]
        for node in g["nodes"][1:]:  # node order = export order: prev ranks then bureau ranks
            j = node["properties"]["rank"]
            d = p_days[j] if node["labels"] == ["PrevApplication"] else c_days[j]
            node["days_before_t0"] = None if not np.isfinite(d) else int(d)
        info = want.loc[cid]
        pd_ = float(info["pd"])
        out_cases.append({"key": key, "case_id": int(cid), "date_decision": str(pd.Timestamp(info["date_decision"]).date()), "target": int(info["target"]),
                          "pd": round(pd_, 6), "zone_by_capacity": {c: zone(pd_, z) for c, z in zones.items()}, "k_prev": int(graph.k_prev[r]), "k_cba": int(graph.k_cba[r]),
                          "graph": {k: g[k] for k in ("schema", "spec_id", "case_id", "nodes", "relationships", "cypher_preview")}})
    days = [n["days_before_t0"] for c in out_cases for n in c["graph"]["nodes"][1:]]
    if any(d is not None and d <= 0 for d in days):
        fail("a node has days_before_t0 <= 0")
    if out_cases[3]["k_prev"] or out_cases[3]["k_cba"] or len(out_cases[3]["graph"]["nodes"]) != 1:
        fail("the no-history case is not an empty graph")

    doc = {"schema": "ui-sample-graphs/v1", "spec_id": SPEC_ID, "source_spec_id": G.SPEC_ID, "split": "validation", "status": "RESEARCH_ONLY",
           "serving_api_bound": False, "model": "models/challenger_v5/hetero_gnn/e08_sup_fold0.pt", "selection_rules": rules,
           "days_before_t0": "raw days between the event / contract start and T0 (prev: T0 - creation date; bureau: date_diff('day', start, T0)); null = date unknown",
           "parity": {"case_id": ORIGINAL_CASE, "reference": "models/challenger_v5/hetero_gnn/sample_case_property_graph.json", "reference_sha256": locked_sha,
                      "max_abs_diff": diff, "tolerance": PARITY_TOL},
           "cases": out_cases}
    OUT.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if sha256(LOCKED) != locked_sha:
        fail("the locked sample_case_property_graph.json changed")
    print(f"[4/4] wrote {OUT.relative_to(REPO_ROOT).as_posix()} sha256={sha256(OUT)}; non-null days_before_t0 {sum(d is not None for d in days)}/{len(days)} all > 0", flush=True)
    for c in out_cases:
        print(f"  {c['key']:<18} case {c['case_id']:>8} pd {c['pd']:.4f} target {c['target']} k_prev {c['k_prev']:>2} k_cba {c['k_cba']:>2} zones {c['zone_by_capacity']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
