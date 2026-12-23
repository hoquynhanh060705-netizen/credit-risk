"""AC-UI-03 (SPEC-UI-E08-E10-WORKFLOW-V1.2, U7): the frontend research snapshot is a byte-exact, SHA-verified build of the pinned sources."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_ui_research_snapshot", REPO_ROOT / "scripts" / "build_ui_research_snapshot.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


@pytest.fixture(scope="module")
def snap() -> dict:
    return B.build_snapshot(REPO_ROOT)


def test_committed_snapshot_is_byte_exact_with_a_fresh_build(snap: dict) -> None:
    committed = (REPO_ROOT / B.OUT).read_bytes().decode("utf-8")
    assert committed == B.render(snap), "frontend/src/data/researchSnapshot.ts is stale: re-run scripts/build_ui_research_snapshot.py"


def test_every_source_sha_is_verified_and_a_changed_byte_fails_closed(tmp_path: Path) -> None:
    for rel, (_, manifest) in B.SOURCES.items():
        for f in (rel, manifest):
            if f:
                (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPO_ROOT / f, tmp_path / f)
    assert set(B.verify_sources(tmp_path)) == set(B.SOURCES)
    target = tmp_path / "reports/experiments/e10_skew_fix_and_routing_audit.json"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="SHA-256"):
        B.verify_sources(tmp_path)


def test_ladder_has_uniform_metrics_and_the_required_numbers(snap: dict) -> None:
    lad = {m["id"]: m for m in snap["ladder"]}
    assert all({"roc_auc", "pr_auc", "log_loss", "status", "family"} <= m.keys() and m["pr_auc"] is not None for m in lad.values())
    assert round(lad["e07_coles"]["roc_auc"], 4) == 0.7788 and round(lad["ens_seq_tabm"]["roc_auc"], 4) == 0.7852  # E07 CoLES != ens_seq_tabm
    assert round(lad["e10_gated"]["roc_auc"], 4) == 0.8242 and round(lad["e10_gated"]["pr_auc"], 4) == 0.1991
    assert lad["e10_gated"]["status"] == "POST_PROBE" and lad["v5_platt"]["status"] == "LIVE_SERVING"
    assert [m["id"] for m in snap["ladder"] if m["status"] == "LIVE_SERVING"] == ["v5_platt"]
    assert {m["family"] for m in lad.values()} == {"GBDT", "Deep Tabular", "Sequence", "Graph", "Ensemble"}


def test_lockbox_block_mirrors_the_sealed_one_shot_report(snap: dict) -> None:
    lb = snap["lockbox_test"]
    assert (lb["decision"], lb["rows"], lb["n_pos"], lb["family_size"]) == ("DEC-FINAL-TEST-001", 229_103, 5_033, 2)
    q1, q2 = lb["confirmatory"]["Q1"], lb["confirmatory"]["Q2"]
    assert round(q1["auc_a"], 6) == 0.8546 and round(q1["auc_b"], 6) == 0.805574 and q1["reject_h0"] and 0 < q1["p_holm"] < 1e-100  # never rounded to 0
    assert round(q2["auc_diff"], 6) == -0.000206 and q2["margin"] == 0.005 and q2["reject_h0"]
    assert (lb["q2_gate"]["monotonicity_violations"], lb["q2_gate"]["monotonicity_pairs"]) == (0, 133_168)
    assert lb["q2_gate"]["ci_95_low"] >= lb["q2_gate"]["margin"] and lb["q2_gate"]["ci_95_high"] < 0  # passes the gate, yet PR-AUC is lower
    assert [s["id"] for s in lb["streams"]] == ["v5_clean_platt", "v5_sr11_7_clean_platt", "p2_e09_ens_p2_tabm", "e08_ens_p2_gnn_tabm",
                                               "e10_ens_e10_static", "e10_ens_e10_gated_lr"]
    lad = {m["id"]: m for m in snap["ladder"]}
    assert lb["streams"][3]["validation"]["roc_auc"] == lad["e08_ens"]["roc_auc"] and lb["streams"][1]["validation"]["pr_auc"] is None
    assert "champion_a" not in {s["id"] for s in lb["streams"]} and lb["champion_a"]["test_roc_auc"] == 0.771332  # historical reference kept apart
    assert round(lb["shift"]["composition_pct"]["v5"] + lb["shift"]["rate_pct"]["v5"], 4) == 1.0


def test_lockbox_pins_hold_for_lf_and_crlf_checkouts(tmp_path: Path) -> None:
    rel = B.LOCKBOX_REPORT
    raw = (REPO_ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    for data in (raw, raw.replace(b"\n", b"\r\n")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
        assert B.sha256(tmp_path / rel, eol_normalized=True) == B.SOURCES[rel][0]


def test_routing_and_graph_blocks_match_the_e08_e10_artifacts(snap: dict) -> None:
    r = snap["routing"]
    assert (r["status"], r["score_source"], r["serving_api_bound"], r["n_mature"]) == ("SIMULATION_ONLY", "ens_e10_gated_lr", False, 222_681)
    assert round(r["zones"]["capacity_10pct"]["approve_below"], 4) == 0.0657 and round(r["zones"]["capacity_20pct"]["reject_above"], 4) == 0.1387
    grey20 = next(x for x in r["routers"] if x["router"] == "grey_zone_pd" and x["capacity"] == 0.2)
    assert grey20["routed"] == 44_536 and round(grey20["wrong_decision_rate"], 4) == 0.0764
    g = snap["graph"]
    assert g["case_id"] == 42347 and len(g["nodes"]) == 10 and len(g["relationships"]) == 9
    for rel_type in ("HAS_PREV_APPLICATION", "HAS_BUREAU_CONTRACT"):
        assert abs(sum(e["properties"]["gat_attention_weight"] for e in g["relationships"] if e["type"] == rel_type) - 1.0) < 1e-6
