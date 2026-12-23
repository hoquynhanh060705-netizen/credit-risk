"""DEC-EXP-020 runner: pure functions and the execution gate. No fit, no data load."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "experiments" / "run_d126_decision_stability.py"
_spec = importlib.util.spec_from_file_location("run_d126_decision_stability", _PATH)
M = importlib.util.module_from_spec(_spec)
sys.modules["run_d126_decision_stability"] = M
_spec.loader.exec_module(M)


def _P(cols: list[list[float]]) -> np.ndarray:
    """Cases as columns of 5 seeds: P[s, i]."""
    return np.array(cols, dtype=np.float64).T


def test_action_boundaries_are_half_open():
    a = M.action_codes(np.array([0.0299999, 0.03, 0.1499999, 0.15]))
    assert a.tolist() == [M.APPROVE, M.REVIEW, M.REVIEW, M.DECLINE]


def test_tier_boundaries_match_serving_cuts():
    assert M.tier_codes(np.array([0.0299, 0.03, 0.0799, 0.08, 0.1499, 0.15])).tolist() == [0, 1, 1, 2, 2, 3]


def test_flip_indicator_two_implementations_agree_and_action_subset_of_tier():
    rng = np.random.default_rng(0)
    P = np.clip(rng.normal(0.08, 0.05, size=(5, 5000)), 1e-4, 0.9)
    st = M.flip_stats(P)
    assert all(st["checks"].values())
    assert st["action_flips"] <= st["risk_flips"]
    assert st["action_flips"] == (st["action_flip_only_0.03"] + st["action_flip_only_0.15"] + st["action_flip_both_0.03_and_0.15"])


def test_crossing_only_the_tier_cut_0_08_changes_tier_not_action():
    P = _P([[0.07, 0.07, 0.09, 0.09, 0.07]])
    st = M.flip_stats(P)
    assert (st["risk_flips"], st["action_flips"], st["risk_flip_only_0.08"]) == (1, 0, 1)


def test_crossed_requires_min_below_tau_and_tau_le_max():
    P = _P([[0.0299, 0.03, 0.0301, 0.04, 0.05], [0.03, 0.03, 0.03, 0.03, 0.03], [0.01, 0.01, 0.01, 0.01, 0.0299]])
    assert M.crossed(P, 0.03).tolist() == [True, False, False]   # all-equal-to-tau is not a crossing: min < tau fails


def test_case_that_crosses_both_thresholds_is_reported_as_both():
    P = _P([[0.02, 0.10, 0.16, 0.10, 0.10]])
    ex = M.case_example(P, np.array([7]), 0)
    assert ex["thresholds_crossed"] == [0.03, 0.15] and ex["multiple_thresholds_crossed"]


def test_select_case_is_deterministic_closest_to_threshold_then_smallest_case_id():
    P = _P([[0.020, 0.040, 0.020, 0.040, 0.030],      # median 0.030 -> distance 0
            [0.029, 0.031, 0.029, 0.031, 0.030],      # median 0.030 -> distance 0 (tie)
            [0.010, 0.012, 0.011, 0.012, 0.010],      # no action flip
            [0.12, 0.18, 0.12, 0.18, 0.16]])          # flips at 0.15, farther median
    ids = np.array([50, 20, 1, 5])
    assert M.select_case(P, ids) == 1                 # tie between index 0 and 1 -> smaller case_id (20)
    assert M.select_case(P[:, [2]], ids[[2]]) is None


def test_no_flip_case_reports_truthfully_without_inventing_an_example():
    ex = M.case_example(_P([[0.01] * 5]), np.array([1]), None)
    assert ex["status"] == "NO_ACTION_FLIP_CASE" and "per_seed" not in ex


def test_auc_summary_and_rank_auc_match_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 400), rng.random(400)
    assert abs(M.auc_rank(y, s) - roc_auc_score(y, s)) < 1e-12
    r = M.summarize_auc([0.77, 0.78, 0.775, 0.7765, 0.7745])
    assert r["range"] == pytest.approx(0.01) and r["sd_ddof1"] == pytest.approx(np.std([0.77, 0.78, 0.775, 0.7765, 0.7745], ddof=1))


def test_labels_and_scope_are_declared():
    assert "test_rows = 0" in M.LABELS and "promotion: NONE" in M.LABELS and "policy_change: NONE" in M.LABELS
    assert "không phải tỷ lệ quyết định sai" in M.SCOPE


def test_gate_refuses_when_dec_is_missing(tmp_path):
    (tmp_path / "DECISIONS.md").write_text("## DEC-EXP-019 - other\n- Status: ACCEPTED\n", encoding="utf-8")
    (tmp_path / "docs" / "plans").mkdir(parents=True)
    (tmp_path / M.PLAN_REL).write_text("plan", encoding="utf-8")
    with pytest.raises(M.Blocked, match="not recorded"):
        M.check_dec(tmp_path)


def test_gate_refuses_wrong_plan_sha_or_scope(tmp_path):
    (tmp_path / "docs" / "plans").mkdir(parents=True)
    (tmp_path / M.PLAN_REL).write_text("plan", encoding="utf-8")
    sha = M.plan_canonical_sha(tmp_path)
    ok = (f"## DEC-EXP-020 - x\n- Plan SHA-256: `{sha}`\n- Choice: exactly 4 fits, seeds 43, 44, 45, 46; TRAIN_FIT, TRAIN_STOP, VALIDATION only\n"
          "- Status: ACCEPTED\n- Approval evidence: Human\n")
    (tmp_path / "DECISIONS.md").write_text(ok, encoding="utf-8")
    assert M.check_dec(tmp_path)["plan_sha256"] == sha
    for bad in (ok.replace(sha, "0" * 64), ok.replace("Status: ACCEPTED", "Status: DRAFT"), ok.replace("exactly 4", "5"), ok.replace("43, 44, 45, 46", "43, 44")):
        (tmp_path / "DECISIONS.md").write_text(bad, encoding="utf-8")
        with pytest.raises(M.Blocked):
            M.check_dec(tmp_path)


def test_plan_sha_is_line_ending_independent(tmp_path):
    (tmp_path / "docs" / "plans").mkdir(parents=True)
    (tmp_path / M.PLAN_REL).write_bytes(b"a\r\nb\r\n")
    crlf = M.plan_canonical_sha(tmp_path)
    (tmp_path / M.PLAN_REL).write_bytes(b"a\nb\n")
    assert crlf == M.plan_canonical_sha(tmp_path)


def test_protected_snapshot_detects_a_change(tmp_path):
    for d in ("models/challenger_v5/gold_pit1", "reports/experiments/gold_pit1", "reports/experiments/task03d", "models/challenger_v5/task03d"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "f.txt").write_text(d, encoding="utf-8")
    (tmp_path / "DATA_LOCK.json").write_text("{}", encoding="utf-8")
    before = M.protected_snapshot(tmp_path)
    (tmp_path / "reports/experiments/gold_pit1/f.txt").write_text("changed", encoding="utf-8")
    assert before != M.protected_snapshot(tmp_path)


def test_runner_never_reads_test_split_or_mlflow():
    src = _PATH.read_text(encoding="utf-8")
    assert "mlflow" not in src.lower() and "QUARANTINED_INTERNAL_TEST" not in src and "train_test_split" not in src


# ============================================================================ F1: per-path preservation against pre-experiment pins
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fixture(tmp_path):
    files = {"models/challenger_v5/gold_pit1/D126/model.txt": b"model", "reports/experiments/task03d/report.md": b"report",
             "DATA_LOCK.json": b"{}", "docs/handoffs/gold_pit1_lock.json": b"lock"}
    for rel, data in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
    ev = {rel: ("C4_CANDIDATE", _sha(data), False) for rel, data in files.items()}
    return files, ev


def test_preservation_passes_only_when_every_path_is_pinned_and_matches(tmp_path):
    files, ev = _fixture(tmp_path)
    r = M.verify_preservation(tmp_path, ev, list(files))
    assert r["status"] == "PASS" and r["counts"] == {"MATCH": 4}


def test_preservation_rejects_changed_content_with_same_file_count(tmp_path):
    files, ev = _fixture(tmp_path)
    (tmp_path / "DATA_LOCK.json").write_bytes(b'{"x": 1}')                      # same number of files, different content
    r = M.verify_preservation(tmp_path, ev, list(files))
    assert r["status"] == "FAIL" and r["per_file"]["DATA_LOCK.json"]["verdict"] == "MISMATCH" and r["counts"]["MATCH"] == 3


def test_preservation_rejects_missing_file(tmp_path):
    files, ev = _fixture(tmp_path)
    (tmp_path / "reports/experiments/task03d/report.md").unlink()
    r = M.verify_preservation(tmp_path, ev, [f for f in files if f != "reports/experiments/task03d/report.md"])
    assert r["status"] == "FAIL" and r["per_file"]["reports/experiments/task03d/report.md"]["verdict"] == "MISSING"


def test_preservation_rejects_checksum_that_does_not_match_the_pin(tmp_path):
    files, ev = _fixture(tmp_path)
    ev["docs/handoffs/gold_pit1_lock.json"] = ("C4_CANDIDATE", "0" * 64, False)
    r = M.verify_preservation(tmp_path, ev, list(files))
    assert r["status"] == "FAIL" and r["per_file"]["docs/handoffs/gold_pit1_lock.json"]["verdict"] == "MISMATCH"


def test_preservation_incomplete_table_is_never_pass(tmp_path):
    files, ev = _fixture(tmp_path)
    del ev["DATA_LOCK.json"]                                                     # no pre-experiment pin for one file
    r = M.verify_preservation(tmp_path, ev, list(files))
    assert r["status"] == "PARTIAL" and r["per_file"]["DATA_LOCK.json"]["verdict"] == "EVIDENCE_NOT_AVAILABLE"
    assert r["per_file"]["DATA_LOCK.json"]["pinned_sha256"] is None                # current hash is never presented as the 'before' value
    assert M.verify_preservation(tmp_path, {}, list(files))["status"] == "PARTIAL"


def test_preservation_eol_tolerance_only_for_git_tier_and_text(tmp_path):
    rel = "docs/handoffs/gold_pit1_a.md"
    (tmp_path / "docs/handoffs").mkdir(parents=True)
    (tmp_path / rel).write_bytes(b"a\r\nb\r\n")
    lf = _sha(b"a\nb\n")
    assert M.verify_preservation(tmp_path, {rel: ("GIT_BASELINE_COMMIT", lf, True)}, [rel])["per_file"][rel]["note"] == "eol_normalized"
    assert M.verify_preservation(tmp_path, {rel: ("C4_CANDIDATE", lf, False)}, [rel])["status"] == "FAIL"
    (tmp_path / rel).write_bytes(b"\x00a\r\n")
    assert M.verify_preservation(tmp_path, {rel: ("GIT_BASELINE_COMMIT", _sha(b"\x00a\n"), True)}, [rel])["status"] == "FAIL"


def test_git_baseline_tier_uses_the_committed_blob_not_the_current_file(tmp_path, monkeypatch):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "DATA_LOCK.json").write_text("committed", encoding="utf-8")
    git("add", "DATA_LOCK.json")
    git("commit", "-q", "-m", "baseline")
    commit = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    monkeypatch.setattr(M, "BASELINE_COMMIT", commit)
    (tmp_path / "DATA_LOCK.json").write_text("tampered after the baseline", encoding="utf-8")
    ev: dict = {}
    M.add_git_baseline(tmp_path, ev, ["DATA_LOCK.json", "models/challenger_v5/untracked.txt"])
    assert ev["DATA_LOCK.json"][1] == _sha(b"committed") and "models/challenger_v5/untracked.txt" not in ev
    assert M.verify_preservation(tmp_path, ev, ["DATA_LOCK.json"])["status"] == "FAIL"


def test_collect_evidence_without_sources_yields_no_pins_and_notes(tmp_path):
    (tmp_path / "DECISIONS.md").write_text("## DEC-EXP-019 - x\n", encoding="utf-8")
    ev, notes = M.collect_evidence(tmp_path)
    assert ev == {} and {"C4_CANDIDATE", "TASK03D_CANDIDATE", "G0_MANIFEST"} <= set(notes)


def test_scope_covers_the_protected_set_only():
    assert M.in_scope("DATA_LOCK.json") and M.in_scope("models/challenger_v5/model.txt") and M.in_scope("docs/handoffs/gold_pit1_lock.json")
    assert M.in_scope("reports/experiments/task03d/tables/f1_metrics.csv")
    assert not M.in_scope("reports/experiments/d126_decision_stability/summary.json") and not M.in_scope("models/challenger_v5/gold_pit1_stability/seed43/model.txt")
    assert not M.in_scope("models/challenger_v5/hetero_gnn/x.txt")


# ============================================================================ F2: labels and scope in every standalone artifact (AC-8, plan 11.5)
def _artifacts(tmp_path):
    seeds = M.SEEDS
    P = np.vstack([[0.02999996, 0.20, 0.01], [0.028, 0.21, 0.011], [0.0347, 0.19, 0.012], [0.0268, 0.205, 0.0105], [0.0329, 0.2, 0.0102]]).astype(float)
    P = np.hstack([P, np.full((5, 3), 0.05)])
    ids = np.arange(P.shape[1]) + 100
    y = np.array([0, 1, 0, 1, 0, 0])
    raw = P * 0.9
    df = M.build_case_level(ids, y, raw, P)
    m = M.metrics_from_case_level(df)
    st = m["flips"]
    summary = {"decision": M.DEC_ID, "labels": M.LABELS, "scope": M.SCOPE, "roc_auc_raw_validation": m["roc_auc_raw_validation"], "flips": st,
               "historical_context_v5_134": {"status": "UNVERIFIED"}, "run": {"new_fits": 4, "new_platt": 4, "peak_uss_gb": 1.0, "runtime_seconds": 1.0}}
    ex = M.case_example(P, ids, M.select_case(P, ids))
    out = tmp_path / "rep"
    out.mkdir()
    M.write_artifacts(out, df, summary, ex, st)
    return out, df, summary, ex


def test_fmt_pd_never_rounds_onto_a_threshold_it_does_not_reach():
    assert M.fmt_pd(0.02999996210142722) == "0.02999996 (<0.03)"
    assert M.fmt_pd(0.03) == "0.030000" and M.fmt_pd(0.028614603795642093) == "0.028615" and M.fmt_pd(0.15000004).endswith("(>0.15)")


def test_case_example_keeps_numbers_and_marks_the_seed_just_below_the_threshold():
    P = _P([[0.028614603795642093, 0.02999996210142722, 0.03472688215106016, 0.02683784139740363, 0.032922618209578175]])
    ex = M.case_example(P, np.array([1759749]), 0)
    s43 = ex["per_seed"][1]
    assert s43["calibrated_pd"] == 0.02999996210142722 and s43["calibrated_pd_display"] == "0.02999996 (<0.03)" and s43["action"] == "APPROVE"
    assert "dưới ngưỡng" in ex["display_note"] and "0.02999996210142722" in ex["display_note"]
    assert ex["pd_median"] == 0.02999996210142722 and ex["thresholds_crossed"] == [0.03]


def test_all_artifacts_carry_scope_and_labels(tmp_path):
    out, *_ = _artifacts(tmp_path)
    assert M.check_artifact_labels(out) == []
    for token in M.REQUIRED_TOKENS:
        assert token in M.SCOPE_LINE
    assert M.ARTIFACT_SCOPE["n_features"] == 126 and M.ARTIFACT_SCOPE["n_cases"] == 226_794 and M.ARTIFACT_SCOPE["seeds"] == [42, 43, 44, 45, 46]


def test_label_check_rejects_each_missing_label(tmp_path):
    out, df, *_ = _artifacts(tmp_path)
    pd_ = __import__("pandas")
    good = {p.name: p.read_bytes() for p in out.iterdir()}

    def broken(name, writer):
        for n, b in good.items():
            (out / n).write_bytes(b)
        writer()
        return M.check_artifact_labels(out)

    assert any("parquet" in p for p in broken("p", lambda: df.to_parquet(out / "case_level_validation.parquet", index=False)))
    assert any("summary.csv" in p for p in broken("c", lambda: pd_.read_csv(out / "summary.csv").drop(columns=["scope"]).to_csv(out / "summary.csv", index=False)))
    assert any("case_example.csv" in p for p in broken("c2", lambda: pd_.read_csv(out / "case_example.csv").drop(columns=["labels"]).to_csv(out / "case_example.csv", index=False)))

    def strip_json(name):
        j = json.loads((out / name).read_text(encoding="utf-8"))
        j.pop("artifact_scope")
        (out / name).write_text(json.dumps(j), encoding="utf-8")
    assert any("summary.json" in p for p in broken("j", lambda: strip_json("summary.json")))
    assert any("case_example.json" in p for p in broken("j2", lambda: strip_json("case_example.json")))

    def plain_png():
        from PIL import Image
        Image.open(out / "fig2_flip_rates.png").save(out / "fig2_flip_rates.png")   # re-save drops the text chunks
    assert any("fig2_flip_rates.png" in p for p in broken("png", plain_png))
    assert any("svg caption" in p for p in broken("svg", lambda: (out / "fig1_case_pd_vs_threshold.svg").write_text((out / "fig1_case_pd_vs_threshold.svg").read_text(encoding="utf-8").replace("promotion=NONE", "x"), encoding="utf-8")))
    assert any("report.md" in p for p in broken("md", lambda: (out / "report.md").write_text("# x", encoding="utf-8")))
    assert broken("ok", lambda: None) == []                      # restoring the originals passes again


def test_relabel_does_not_change_numbers(tmp_path):
    out, df, summary, ex = _artifacts(tmp_path)
    rows = M.summary_rows(summary)
    import pandas as pd
    t = pd.read_csv(out / "summary.csv", float_precision="round_trip")
    assert [(r.block, str(r.metric)) for r in t.itertuples()] == [(a, str(b)) for a, b, _ in rows]
    assert [float(r.value) for r in t.itertuples()] == [float(c) for _, _, c in rows]
    pd.testing.assert_frame_equal(df, pd.read_parquet(out / "case_level_validation.parquet"), check_exact=True)
    assert json.loads((out / "case_example.json").read_text(encoding="utf-8"))["per_seed"][1]["calibrated_pd"] == ex["per_seed"][1]["calibrated_pd"]


def test_preservation_report_fails_when_a_path_pinned_only_by_the_git_baseline_is_missing(tmp_path, monkeypatch):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    git("init", "-q")
    kept, gone = "docs/handoffs/gold_pit1_a.md", "docs/handoffs/gold_pit1_b.md"      # only the baseline commit pins these (no candidate/G0 pin)
    (tmp_path / "docs/handoffs").mkdir(parents=True)
    for rel in (kept, gone):
        (tmp_path / rel).write_text(rel, encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "baseline")
    monkeypatch.setattr(M, "BASELINE_COMMIT", subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip())
    monkeypatch.setattr(M, "collect_evidence", lambda root: ({}, {}))
    assert M.preservation_report(tmp_path)["status"] == "PASS"
    (tmp_path / gone).unlink()                                                     # missing from the filesystem, still expected by the baseline
    r = M.preservation_report(tmp_path)
    assert r["status"] == "FAIL" and r["per_file"][gone]["verdict"] == "MISSING" and r["per_file"][kept]["verdict"] == "MATCH"
