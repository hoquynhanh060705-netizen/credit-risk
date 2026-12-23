"""R05 V2.1 §16.3 test specs (T-F1a..T-F5b, SA-8) plus self-checks of the selection rule. Synthetic data only."""

from __future__ import annotations

import ast
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "scripts" / "experiments"))

from credit_risk.evaluation import decision_analysis as DA  # noqa: E402
from credit_risk.evaluation import multimodel_diagnostics as D  # noqa: E402
from credit_risk.evaluation import web_selection as W  # noqa: E402
from run_task04_decision_analysis import volume_metrics, volumes  # noqa: E402

PLATT_A, PLATT_B = 0.988944472223199, 0.03309362619309572  # artifact B
SIM_N, SIM_SEED, SE = 1_000_000, 20261211, 1e-4


# ---------------------------------------------------------------- F1: family-wise error
def _fwer(truth: dict[str, tuple[float, float]], alpha_prime: float) -> float:
    """Share of draws in which some candidate that is truly inferior (by > delta) still enters S."""
    rng = np.random.default_rng(SIM_SEED)
    names = list(truth)
    deltas = (W.DELTA["RANK"], W.DELTA["PROB"])
    est = {}
    for i, m in enumerate(names):
        for j in names[i + 1:]:
            for f in range(2):
                e = truth[m][f] - truth[j][f] + rng.normal(0.0, SE, SIM_N)
                est[m, j, f], est[j, m, f] = e, -e
    error = np.zeros(SIM_N, dtype=bool)
    for m in names:
        in_s = np.ones(SIM_N, dtype=bool)
        for j in names:
            if j == m:
                continue
            for f in range(2):
                low, high = W.normal_bounds(est[m, j, f], SE, alpha_prime)
                in_s &= W.classify(low, high, deltas[f]) == "NI"
        if any(truth[m][f] - truth[j][f] < -deltas[f] for j in names for f in range(2) if j != m):
            error |= in_s
    return float(error.mean())


def _mc_se(p: float) -> float:
    return float(np.sqrt(p * (1 - p) / SIM_N))


def test_t_f1a_codex_counterexample():
    truth = {"A": (0.005000001, -0.002000001), "B": (0.0, 0.0)}
    v1 = _fwer(truth, W.ALPHA)
    v2 = _fwer(truth, W.alpha_levels(k0=2)["alpha_prime"])
    assert v1 > W.ALPHA  # documents the V1 defect
    assert v2 <= W.ALPHA + 3 * _mc_se(v2)


def test_t_f1b_three_candidates_all_truly_inferior():
    truth = {"A": (0.010000002, 0.0), "B": (0.005000001, 0.002000001), "C": (0.0, 0.004000002)}
    v2 = _fwer(truth, W.alpha_levels(k0=3)["alpha_prime"])
    assert v2 <= W.ALPHA + 3 * _mc_se(v2)


# ---------------------------------------------------------------- F2: PSI column
def _platt(p: np.ndarray) -> np.ndarray:
    z = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-(PLATT_A * z + PLATT_B)))


def test_t_f2a_psi_is_not_invariant_to_platt():
    ref, cur = np.array([0.01, 0.99]), np.array([0.104, 0.5, 0.5, 0.95])
    raw, _ = W.psi_score(ref, cur)
    cal, _ = W.psi_score(_platt(ref), _platt(cur))
    assert raw == pytest.approx(4.600569, abs=1e-6)
    assert cal == pytest.approx(10.635038, abs=1e-6)


def test_t_f2b_psi_column_is_locked():
    x = np.linspace(0.01, 0.5, 1000)
    with pytest.raises(ValueError, match="PSI_COLUMN_NOT_LOCKED"):
        W.psi_gate(x, x, "raw_pd", expected=(1000, 1000))
    out = W.psi_gate(x, x, "calibrated_pd", expected=(1000, 1000))
    assert (out["status"], out["column"], out["quantile_method"], out["epsilon"]) == ("PASS", "calibrated_pd", "linear", 1e-4)
    assert len(out["edges"]) == 11 and len(out["edges_sha256"]) == 64


def test_psi_gate_fails_closed():
    x = np.linspace(0.01, 0.5, 1000)
    bad = x.copy()
    bad[3] = np.nan
    assert W.psi_gate(x, bad, "calibrated_pd", expected=(1000, 1000))["reason"] == "PRED_NONFINITE"
    assert W.psi_gate(x, x[:-1], "calibrated_pd", expected=(1000, 1000))["reason"] == "ROWCOUNT_MISMATCH"
    assert W.psi_gate(x, bad, "calibrated_pd", expected=(1000, 1000))["status"] == "FAIL"


def test_t_f2c_sensitivity_flag_does_not_change_the_gate():
    assert W.psi_column_sensitive("PASS", "WARN") is True
    assert W.psi_column_sensitive("PASS", "PASS") is False
    assert [W.psi_status(v) for v in (0.0999, 0.10, 0.2499, 0.25)] == ["PASS", "WARN", "WARN", "FAIL"]


def test_monthly_gate_excludes_low_n_month_and_applies_tolerance():
    months = np.repeat(["2020-01", "2020-02", "2020-04"], [20_000, 20_000, 1_000])
    y = np.zeros(len(months), dtype=int)
    for m, bad in (("2020-01", 1000), ("2020-02", 1000), ("2020-04", 20)):
        y[np.flatnonzero(months == m)[:bad]] = 1
    p = np.where(months == "2020-04", 0.10, np.where(months == "2020-01", 0.04, 0.05))
    out = W.monthly_gate(y, p, months)
    assert out["t_star"] == ["2020-01", "2020-02"]
    assert out["r_max"] == pytest.approx(0.2) and out["status"] == "PASS"
    assert W.monthly_gate(y, p, months, include_low_n=True)["status"] == "FAIL"
    assert W.monthly_gate(y[-1000:], p[-1000:], months[-1000:])["status"] == "MISSING"


# ---------------------------------------------------------------- F3: Mode R volumes
def test_t_f3a_review_020_is_the_review_share():
    _, d, r = volumes(226_794)[1]
    assert (d, r, 226_794 - d - r) == (7_487, 45_358, 173_949)
    assert 226_794 - d - r != int(0.20 * 226_794)  # "20% safest approved" would be wrong


def test_t_f3b_ties_break_by_case_id():
    actions, tied = DA.equal_volume_actions(np.array([0.5] * 5), np.array([5, 4, 3, 2, 1]), 1, 2)
    a, r, dd = DA.APPROVE, DA.REVIEW, DA.DECLINE
    assert actions.tolist() == [a, a, r, r, dd] and tied == 5


def test_bootstrap_fast_metrics_match_reference_on_each_replicate():
    rng = np.random.default_rng(1)
    n = 4000
    p = np.round(rng.beta(1, 15, n), 3)  # rounding creates ties
    y = (rng.random(n) < p).astype(np.int64)
    case_id = rng.permutation(n)
    months = rng.choice(["2020-01", "2020-02"], n)
    d, r = 130, 800
    out = W.bootstrap_draws(y, {"m": p}, case_id, months, (d, r), volume_metrics, 5, seed=7, extra=True)
    again = W.bootstrap_draws(y, {"m": p}, case_id, months, (d, r), volume_metrics, 5, seed=7, extra=True)
    actions, _ = DA.equal_volume_actions(p, case_id, d, r)
    assert out["point"]["m"]["bad_rate"] == pytest.approx(y[actions == DA.APPROVE].mean(), abs=1e-15)
    gen = np.random.default_rng(7)
    for b in range(5):
        idx = W.resample_indices(W.month_groups(months), n, gen, stratified=True)
        assert all((months[idx] == m).sum() == (months == m).sum() for m in ("2020-01", "2020-02"))
        yy, pp = y[idx], D.clip_prob(p[idx])
        acts, _ = DA.equal_volume_actions(p[idx], case_id[idx], d, r)
        got = {k: v[b] for k, v in out["draws"]["m"].items()}
        assert got["ece"] == pytest.approx(D.ece_safe(yy, pp), abs=1e-12)
        assert got["ece20"] == pytest.approx(D.ece_safe(yy, pp, 20), abs=1e-12)
        assert got["ap"] == pytest.approx(average_precision_score(yy, p[idx]), abs=1e-12)
        assert got["brier"] == pytest.approx(np.mean((pp - yy) ** 2), abs=1e-12)
        assert got["bad_rate"] == pytest.approx(yy[acts == DA.APPROVE].mean(), abs=1e-12)
    for k, v in out["draws"]["m"].items():
        assert np.array_equal(v, again["draws"]["m"][k]), k


# ---------------------------------------------------------------- F4: reconstructed predictor
def test_t_f4c_coverage_check():
    ids = np.arange(10)
    ok = W.coverage_check(ids, np.zeros(10), ids[::-1])
    assert ok["pass"] and ok["covered"] == 10
    assert W.coverage_check(ids[:-1], np.zeros(9), ids)["missing"] == 1
    assert W.coverage_check(np.append(ids, 0), np.zeros(11), ids)["duplicates"] == 1
    nan = np.zeros(10)
    nan[2] = np.nan
    assert not W.coverage_check(ids, nan, ids)["pass"]


def test_t_f4d_gold_nan_keeps_its_source_reason_code():
    """Executes only `reason_code_of` from the API source, so credit_risk.api is not imported."""
    tree = ast.parse((ROOT / "src/credit_risk/api/service.py").read_text(encoding="utf-8"))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "reason_code_of")
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "_RATIO_NAN_CODE")]
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "service.py", "exec"), ns)
    assert ns["reason_code_of"]("bureau_total_debt", True) == "NO_BUREAU_RECORD"


def test_vocab_check():
    vocab = {"a": ["x", "y"], "b": []}
    assert W.vocab_check(["n", "b", "a"], [[], ["x", "y"]], vocab)["equal"]
    assert not W.vocab_check(["n", "b", "a"], [[], ["y", "x"]], vocab)["equal"]
    assert not W.vocab_check(["n", "a"], [[], ["x", "y"]], vocab)["mapped"]


# ---------------------------------------------------------------- F5: Monte Carlo error, budget
def test_t_f5a_order_statistic_interval_covers_the_true_quantile():
    q, b = 0.05 / 12, 12_000
    draw = lambda s: np.sort(np.random.default_rng(s).standard_normal(b))
    assert W.mc_interval(draw(3), q) == W.mc_interval(draw(3), q)
    bounds = [W.mc_interval(draw(s), q) for s in range(400)]
    assert len({lo for lo, _ in bounds}) > 1
    truth = norm.ppf(q)
    assert np.mean([lo <= truth <= hi for lo, hi in bounds]) >= 0.93


def test_t_f5b_bootstrap_size_and_budget_stop():
    levels = W.alpha_levels()
    assert (levels["N_H"], levels["alpha_prime"], levels["alpha_nh"]) == (12, 0.05 / 12, 0.05 / 6)
    assert W.bootstrap_b(Fraction(5, 100) / 12) == 12_000
    assert W.bootstrap_b(Fraction(5, 100) / 312) == 312_000
    assert W.bootstrap_b(Fraction(5, 100)) == 2_000
    W.check_budget(60.0, 1.0)
    for seconds, uss in ((W.WALL_CAP_S + 1, 1.0), (1.0, W.USS_CAP_GB + 0.1)):
        with pytest.raises(RuntimeError, match="BOOTSTRAP_BUDGET_EXCEEDED"):
            W.check_budget(seconds, uss)


# ---------------------------------------------------------------- selection rule
def _cand(unresolved=18, tax=5, n_features=130, **gates) -> dict:
    return {"gates": {**{g: "PASS" for g in W.GATES}, **gates}, "unresolved": unresolved, "tax": tax,
            "n_features": n_features, "effort": "FEASIBLE_WITH_ADAPTER"}


def _cell(low: float, high: float) -> dict:
    return {"delta_hat": (low + high) / 2, "low": low, "high": high, "mc_low": (low, low), "mc_high": (high, high)}


def _bounds(names, rank=None, prob=None, bus=None) -> dict:
    """Every pair non-inferior and harmless unless overridden."""
    pairs = [(m, j) for m in names for j in names if m != j]
    over = {"RANK": rank or {}, "PROB": prob or {}, "BUS": bus or {}}
    return {f: {p: over[f].get(p, _cell(-0.0001, 0.0001)) for p in pairs} for f in ("RANK", "PROB", "BUS")}


WORSE, BETTER, WIDE = _cell(-0.02, -0.01), _cell(0.01, 0.02), _cell(-0.02, 0.02)


def _three() -> dict:
    return {"B": _cand(n_features=130), "B_R": _cand(n_features=131), "C": _cand(unresolved=0, n_features=113)}


def test_selected_by_tie_break_and_inferior_candidate_is_excluded():
    b = _bounds("B B_R C".split(), rank={("C", "B"): WORSE, ("C", "B_R"): WORSE, ("B", "C"): BETTER, ("B_R", "C"): BETTER})
    res = W.select_web(_three(), b)
    assert (res["outcome"], res["selected"], res["S"]) == ("SELECTED", "B", ["B", "B_R"])


def test_gate_failure_and_missing_are_fail_closed():
    cands = _three()
    cands["B"]["gates"]["H-STAB-1"] = "FAIL"
    del cands["B_R"]["gates"]["H-WEB-S"]
    res = W.select_web(cands, _bounds("B B_R C".split()))
    assert (res["outcome"], res["E"], res["selected"]) == ("SOLE_ELIGIBLE_HUMAN_CONFIRM", ["C"], None)
    cands["C"]["gates"]["H-STAB-2"] = "MISSING"
    assert W.select_web(cands, _bounds("B B_R C".split()))["outcome"] == "NONE_NO_ELIGIBLE"


def test_inconclusive_missing_or_unstable_cells_never_select():
    names = ["B", "B_R"]
    cands = {k: _three()[k] for k in names}
    wide = _bounds(names, prob={("B", "B_R"): WIDE, ("B_R", "B"): WIDE})
    assert W.select_web(cands, wide)["outcome"] == "INSUFFICIENT_EVIDENCE"
    missing = _bounds(names)
    del missing["BUS"][("B", "B_R")], missing["BUS"][("B_R", "B")]
    assert W.select_web(cands, missing)["outcome"] == "INSUFFICIENT_EVIDENCE"
    unstable = {**_cell(-0.001, 0.001), "mc_low": (-0.003, -0.001)}  # straddles -delta_PROB
    res = W.select_web(cands, _bounds(names, prob={("B", "B_R"): unstable, ("B_R", "B"): unstable}))
    assert res["outcome"] == "INSUFFICIENT_EVIDENCE" and res["classes"]["PROB"]["B|B_R"] == "INCONCLUSIVE_MC"


def test_real_tradeoff_goes_to_human_and_so_does_a_tie():
    names = ["B", "B_R"]
    cands = {k: _three()[k] for k in names}
    trade = _bounds(names, rank={("B", "B_R"): WORSE, ("B_R", "B"): BETTER}, prob={("B", "B_R"): BETTER, ("B_R", "B"): WORSE})
    res = W.select_web(cands, trade)
    assert (res["outcome"], res["candidates"]) == ("HUMAN_TRADEOFF_REQUIRED", ["B", "B_R"])
    twins = {"B": _cand(), "B_R": _cand()}
    assert W.select_web(twins, _bounds(names))["reason"] == "TIE_AFTER_T3"


def test_sa8_result_is_invariant_to_order_and_names():
    b = _bounds("B B_R C".split(), rank={("C", "B"): WORSE, ("B", "C"): BETTER})
    assert W.permutation_invariant(_three(), b)


def test_tipping_interval():
    assert W.tipping_interval(lambda d: d >= 0.002, [0.002, 0.009], 0.005) == (0.002, None)
    assert W.tipping_interval(lambda d: 0.002 <= d < 0.009, [0.002, 0.009], 0.005) == (0.002, 0.009)
