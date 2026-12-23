"""DEC-EXP-021 runner: pure functions only. No data load, no fit."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "experiments" / "run_d126_threshold_analysis.py"
_spec = importlib.util.spec_from_file_location("run_d126_threshold_analysis", _PATH)
M = importlib.util.module_from_spec(_spec)
sys.modules["run_d126_threshold_analysis"] = M
_spec.loader.exec_module(M)


def _synthetic(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = np.clip(rng.lognormal(-2.8, 0.7, n), 1e-4, 0.9)
    P = np.clip(base[None, :] * rng.lognormal(0, 0.15, (5, n)), 1e-5, 0.99)
    return P, (rng.random(n) < base).astype(np.int64)


def test_pair_row_matches_bruteforce_flips_and_rates():
    P, y = _synthetic()
    ta, td = 0.05, 0.15
    r = M.pair_row(P, y, ta, td, "grid", "t", "NA")
    acts = np.where(P < ta, 0, np.where(P >= td, 2, 1))
    flips = sum(len({acts[s, i] for s in range(5)}) > 1 for i in range(P.shape[1]))
    assert r["n_flip"] == flips and r["flip_rate"] == pytest.approx(flips / P.shape[1])
    assert r["review_rate_s42"] == pytest.approx((acts[0] == 1).mean())
    assert r["n_flip"] == r["n_flip_only_tau_a"] + r["n_flip_only_tau_d"] + r["n_flip_both"]
    assert r["bad_rate_approved_s42"] == pytest.approx(y[acts[0] == 0].mean())
    assert r["review_rate_min"] <= r["review_rate_s42"] <= r["review_rate_max"]


def test_empty_approve_group_is_na_with_reason_not_zero():
    P, y = _synthetic()
    r = M.pair_row(P, y, 1e-9, 0.15, "grid", "t", "NA")  # nothing is below 1e-9
    assert r["bad_rate_approved_s42"] is None and r["bad_rate_approved_min"] is None
    assert "EMPTY_APPROVE_GROUP_RATE_NA" in r["reason_code"]


def test_infinite_tau_d_means_no_decline_and_is_flagged():
    P, y = _synthetic()
    r = M.pair_row(P, y, 0.05, float("inf"), "analytic", "t", "1.0")
    assert r["decline_rate_s42"] == 0 and r["tau_d"] is None and "TAU_INF" in r["reason_code"]


def test_boundary_value_belongs_to_the_higher_action():
    P = np.array([[0.03, 0.15, 0.0299999]] * 5)
    y = np.array([0, 1, 0])
    r = M.pair_row(P, y, 0.03, 0.15, "grid", "t", "NA")
    assert (r["approve_rate_s42"], r["review_rate_s42"], r["decline_rate_s42"]) == pytest.approx((1 / 3, 1 / 3, 1 / 3))


def test_aligned_joins_by_case_id_not_by_position_and_rejects_gaps():
    df = pd.DataFrame({"case_id": [3, 1, 2], "p": [0.3, 0.1, 0.2]})
    assert M.aligned(df, np.array([1, 2, 3]), "p", "t").tolist() == [0.1, 0.2, 0.3]
    with pytest.raises(M.Blocked):
        M.aligned(df, np.array([1, 2, 9]), "p", "t")
    with pytest.raises(M.Blocked):
        M.aligned(pd.concat([df, df.iloc[:1]]), np.array([1, 2, 3]), "p", "t")
    with pytest.raises(M.Blocked):
        M.aligned(pd.DataFrame({"case_id": [1], "p": [1.5]}), np.array([1]), "p", "t")


def test_runner_has_no_fit_like_call_and_current_pair_is_exact():
    assert M.forbidden_calls() == []
    assert M.T4.CURRENT == (0.03, 0.15)
