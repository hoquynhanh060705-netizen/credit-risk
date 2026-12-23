"""TASK 04 (SPEC-TASK04-DECISION-THRESHOLD-V4) §9.1: unit tests on synthetic data only."""

from fractions import Fraction

import numpy as np
import pytest

from credit_risk.evaluation import decision_analysis as DA

BASE = DA.Scenario(m=0.05, lgd=0.45, rho=0.5, phi=0.05, kappa=0.002)
B1 = DA.Scenario(m=0.05, lgd=0.45, rho=0.5, phi=0.05, kappa=0.0)  # counter-example parameters


def _groups(spec):
    """spec = [(p, n, bad)] -> (Groups, p per case, y per case)."""
    p = np.concatenate([np.full(n, v) for v, n, _ in spec])
    y = np.concatenate([np.r_[np.ones(b), np.zeros(n - b)] for _, n, b in spec]).astype(int)
    return DA.make_groups(p, y), p, y


def _random_scenarios(k, seed):
    rng = np.random.default_rng(seed)
    pick = lambda v: float(rng.choice(v))
    return [DA.Scenario(m=pick([0.01, 0.02, 0.05, 0.1, 0.2]), lgd=pick([0.3, 0.45, 0.6]), rho=pick([0.3, 0.5, 0.7]),
                        phi=pick([0.05, 0.15]), kappa=pick([0.0, 0.002, 0.005, 0.01])) for _ in range(k)]


def test_binary_bayes_threshold():
    t = DA.bayes_thresholds(BASE)["t_star"]
    assert t == pytest.approx(0.1, abs=1e-15)
    ua, _ = DA.utilities(np.array([t]), BASE)
    assert abs(ua[0]) < 1e-15
    assert DA.argmax_actions(np.array([t]), DA.Scenario(0.05, 0.45, 0.5, 0.05, 1.0))[0] == DA.DECLINE


def test_implied_cost_ratio():
    assert DA.implied_cost_ratio(0.03) == pytest.approx(97 / 3)
    assert DA.implied_cost_ratio(0.15) == pytest.approx(85 / 15)
    assert DA.implied_margin(0.03, 0.45) == pytest.approx(0.45 * 3 / 97)
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            DA.implied_cost_ratio(bad)


def test_intersections_outside_unit_interval():
    dear = DA.Scenario(0.01, 0.45, 0.5, 0.05, 0.02)  # kappa > (1 - phi) m
    t = DA.bayes_thresholds(dear)
    assert t["t_rd"] < 0 and t["reason"] == "EMPTY_BAND"
    p = np.linspace(0, 1, 101)
    assert np.array_equal(DA.three_action_policy(p, dear), np.where(p < t["t_star"], DA.APPROVE, DA.DECLINE))
    paid = DA.bayes_thresholds(DA.Scenario(0.05, 0.45, 0.5, 0.05, -0.01))  # synthetic subsidy: t_ar < 0
    assert paid["t_ar"] < 0 and paid["lo"] == 0.0 and paid["reason"] is None


def test_band_nonempty_contains_tstar():
    seen = 0
    for s in _random_scenarios(600, seed=1):
        t = DA.bayes_thresholds(s)
        if t["reason"] is None:
            assert t["t_ar"] < t["t_star"] < t["t_rd"]
            seen += 1
    assert seen >= 200


def test_three_action_matches_argmax_at_breakpoints():
    for s in _random_scenarios(200, seed=2):
        p = DA.check_points(s)
        assert np.array_equal(DA.three_action_policy(p, s), DA.argmax_actions(p, s))


def test_capacity_whole_tie_groups_contiguous():
    g, _, _ = _groups([(0.01, 5, 0), (0.08, 4, 0), (0.10, 6, 1), (0.12, 3, 1), (0.16, 8, 2), (0.50, 5, 3)])
    a = DA.capacity_allocate_groups(g, B1, capacity=14)
    assert a["reason"] is None and a["n_review"] == 13  # 0.10 (6), 0.08 (4), 0.12 (3); the next group (0.16, 8) does not fit
    assert list(g.values[a["i"]:a["j"]]) == [0.08, 0.10, 0.12]
    assert a["next_group_n"] == 8
    assert DA.check_capacity_allocation(g, B1, 14, a)
    full = DA.capacity_allocate_groups(g, B1, capacity=g.total)
    assert full["n_review"] == 21 and DA.check_capacity_allocation(g, B1, g.total, full)


def test_capacity_empty_when_first_group_exceeds():
    g, p, _ = _groups([(0.01, 5, 0), (0.10, 30, 3), (0.12, 3, 0), (0.50, 5, 2)])
    a = DA.capacity_allocate_groups(g, B1, capacity=10)
    assert a["n_review"] == 0 and a["reason"] == "CAPACITY_BELOW_FIRST_GROUP" and a["shadow_price"] is None
    act = DA.apply_thresholds(p, a["tau_a"], a["tau_d"])
    expect = np.select([p == 0.01, p == 0.10, p == 0.12], [DA.APPROVE, DA.DECLINE, DA.DECLINE], DA.DECLINE)
    assert np.array_equal(act, expect)  # the 3-case group at 0.12 is NOT taken instead
    assert DA.check_capacity_allocation(g, B1, 10, a)


def test_no_eligible_cases_in_nonempty_band():
    g, p, _ = _groups([(0.005, 4, 0), (0.30, 6, 2)])
    assert DA.bayes_thresholds(B1)["reason"] is None
    a = DA.capacity_allocate_groups(g, B1, capacity=10)
    assert a["n_review"] == 0 and a["reason"] == "NO_ELIGIBLE_CASES" and a["shadow_price"] is None
    assert a["tau_a"] == a["tau_d"] == 0.30
    assert np.array_equal(DA.apply_thresholds(p, a["tau_a"], a["tau_d"]), np.where(p == 0.005, DA.APPROVE, DA.DECLINE))
    assert DA.check_capacity_allocation(g, B1, 10, a)


def test_binary_at_tstar_tie_break():
    t = DA.bayes_thresholds(B1)["t_star"]
    below = np.nextafter(t, 0)
    g, p, _ = _groups([(below, 4, 0), (t, 4, 1)])
    a = DA.capacity_allocate_groups(g, B1, capacity=0)
    assert a["n_review"] == 0 and a["tau_a"] == a["tau_d"] == t
    assert np.array_equal(DA.apply_thresholds(p, a["tau_a"], a["tau_d"]), np.where(p < t, DA.APPROVE, DA.DECLINE))


def test_hindsight_matches_bruteforce():
    rng = np.random.default_rng(3)
    for s in _random_scenarios(40, seed=4):
        n = int(rng.integers(20, 301))
        p = rng.choice(np.round(np.linspace(0.005, 0.6, 25), 3), n)
        y = (rng.random(n) < p).astype(int)
        g = DA.make_groups(p, y)
        cap = int(rng.integers(0, n + 1))
        u = lambda x: Fraction(str(round(x, 6)))
        a_good, a_bad = u(s.m), -u(s.lgd)
        r_good, r_bad = u((1 - s.phi) * s.m) - u(s.kappa), -u((1 - s.rho) * s.lgd) - u(s.kappa)
        cn = np.concatenate([[0], np.cumsum(g.n)]).tolist()
        cb = np.concatenate([[0], np.cumsum(g.bad)]).tolist()
        sa = [a_good * (n_ - b) + a_bad * b for n_, b in zip(cn, cb)]
        sr = [r_good * (n_ - b) + r_bad * b for n_, b in zip(cn, cb)]
        best = None
        for i in range(len(cn)):  # smallest i first, then smallest j: strict ">" keeps the tie-break
            for j in range(i, len(cn)):
                if cn[j] - cn[i] > cap:
                    break
                val = sa[i] + sr[j] - sr[i]
                if best is None or val > best[0]:
                    best = (val, i, j)
        h = DA.hindsight_policy(g, s, cap)
        assert (h["i"], h["j"]) == best[1:]
        assert h["utility_micro"] == int(best[0] * 1_000_000)
        assert h["n_review"] <= cap


def test_regret_nonnegative_and_overload_null():
    g, _, _ = _groups([(0.01, 20, 0), (0.05, 20, 1), (0.10, 20, 2), (0.30, 20, 8)])
    best = DA.hindsight_policy(g, BASE, 30)
    for i, j in ((1, 2), (0, 1), (2, 2)):
        r = DA.regret(g, BASE, 30, i, j, best["utility_micro"])
        assert r["regret"] >= 0 and r["overload"] == 0 and r["reason_code"] is None
    over = DA.regret(g, BASE, 30, 0, 3, best["utility_micro"])
    assert over["regret"] is None and over["reason_code"] == "INFEASIBLE_OVERLOAD" and over["overload"] == 30


def test_amount_cancels_in_normalized_variant():
    rng = np.random.default_rng(5)
    p = rng.random(200) * 0.4
    amount = rng.random(200) * 1e5 + 1.0
    w = DA.capacity_allocate_weighted(p, amount, np.arange(200), B1, c_abs=0.0, k=Fraction(1))
    assert np.array_equal(w["actions"], DA.three_action_policy(p, B1))


def test_amount_validity_reasons():
    a = np.array([100.0, np.nan, np.inf, -np.inf, 0.0, -5.0, 7.0])
    valid, counts = DA.amount_validity(a)
    assert counts == {"NULL": 1, "NON_FINITE": 2, "NON_POSITIVE": 2}
    assert valid.tolist() == [True, False, False, False, False, False, True]
    w = DA.capacity_allocate_weighted(np.full(7, 0.1), a, np.arange(7), B1, c_abs=0.0, k=Fraction(1))
    assert w["n_valid"] == 2 and (w["actions"][~valid] == DA.EXCLUDED).all()
    total = DA.realized_utility(w["actions"], np.zeros(7, int), B1, amount=a, c_abs=0.0)
    assert total == pytest.approx((1 - B1.phi) * B1.m * 107.0)


def test_weighted_capacity_counts_cases():
    p = np.array([0.10, 0.10, 0.10, 0.10, 0.08, 0.90])
    amount = np.array([10.0, 50.0, 50.0, 30.0, 40.0, 99.0])
    ids = np.array([6, 5, 4, 3, 2, 1])
    w = DA.capacity_allocate_weighted(p, amount, ids, B1, c_abs=0.0, k=Fraction(1, 2))
    assert w["capacity"] == 3 and w["n_review"] == 3
    # gains: 50*g(0.10) twice (tie: case_id 4 before 5), then 40*g(0.08)=0.628 > 30*g(0.10)=0.6075
    assert sorted(ids[w["actions"] == DA.REVIEW].tolist()) == [2, 4, 5]


def test_realized_utility_known_case():
    act = np.array([DA.APPROVE, DA.APPROVE, DA.REVIEW, DA.REVIEW, DA.DECLINE])
    y = np.array([0, 1, 0, 1, 1])
    expected = 0.05 - 0.45 + (0.95 * 0.05 - 0.002) + (-0.5 * 0.45 - 0.002) + 0.0
    assert DA.realized_utility(act, y, BASE) == pytest.approx(expected, abs=1e-12)


def test_equal_volume_actions():
    score = np.r_[np.full(8, 0.9), np.full(10, 0.5), np.full(32, 0.1)]
    ids = np.arange(50)[::-1]
    act, tied = DA.equal_volume_actions(score, ids, d_cnt=5, r_cnt=10)
    assert [(act == k).sum() for k in (DA.DECLINE, DA.REVIEW, DA.APPROVE)] == [5, 10, 35]
    assert sorted(ids[act == DA.DECLINE].tolist()) == sorted(np.sort(ids[:8])[:5].tolist())
    assert tied == 8 + 10  # both boundaries cut a tie group
    dup_score, dup_ids = np.array([0.5, 0.5, 0.5]), np.array([7, 7, 7])  # bootstrap duplicates
    act, _ = DA.equal_volume_actions(dup_score, dup_ids, 1, 1)
    assert act.tolist() == [DA.DECLINE, DA.REVIEW, DA.APPROVE]


def test_statistical_thresholds():
    # Youden tie: tau = 0.2 and tau = 0.4 give the same J -> the smaller one
    g, _, _ = _groups([(0.1, 2, 0), (0.2, 2, 1), (0.4, 2, 2)])
    g2 = DA.make_groups(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0, 1, 0, 1]))
    assert DA.select_threshold(g2, "youden")["tau"] == 0.2
    perfect, _, _ = _groups([(0.1, 5, 0), (0.9, 5, 5)])
    assert DA.select_threshold(perfect, "youden")["tau"] == 0.9
    assert DA.binary_metrics(perfect, 0.9)["youden_j"] == 1.0
    allbad, _, _ = _groups([(0.1, 4, 4), (0.9, 4, 4)])
    r = DA.select_threshold(allbad, "sla", Fraction(2, 100))
    assert r["tau"] is None and r["reason_code"] == "SLA_INFEASIBLE"
    # b(t) is not monotone: 1/1 bad first, then diluted below s -> take the largest feasible t overall
    wavy, _, _ = _groups([(0.01, 1, 1), (0.02, 99, 0), (0.03, 10, 10)])
    assert DA.select_threshold(wavy, "sla", Fraction(2, 100))["tau"] == 0.03
    ties, p, _ = _groups([(0.1, 3, 0), (0.2, 4, 0), (0.3, 3, 1)])
    r = DA.select_threshold(ties, "approval_rate", Fraction(1, 2))  # q = p_(5) = 0.2
    assert r["quantile"] == 0.2 and r["tau"] == 0.3 and r["n_tied_at_cutoff"] == 4
    assert r["realized_rate"] == pytest.approx(0.7) and (p < r["tau"]).mean() == pytest.approx(0.7)
    assert DA.select_threshold(g, "f1")["tau"] is not None


def test_report_guard_with_limits_block():
    limits = "1. Không kết luận về tối ưu kinh tế thực tế."
    block = f"{DA.LIMITS_BEGIN}\n{limits}\n{DA.LIMITS_END}"
    assert DA.check_report(f"# Báo cáo\n\n{block}\n\nTiện ích mô phỏng. promotion: NONE", limits)["pass"]
    assert not DA.check_report(f"# Báo cáo\n\n{block.replace('thực tế', 'thực tê')}\n", limits)["pass"]
    assert not DA.check_report(f"{block}\nĐây không phải tối ưu kinh tế.", limits)["pass"]
    assert not DA.check_report(f"{block}\nKết quả PIT-clean.", limits)["pass"]
    assert not DA.check_report("# Báo cáo không có khối giới hạn", limits)["pass"]
    assert not DA.check_report(f"{block}\n{block}", limits)["pass"]
    assert DA.check_report(f"{block}\nV5 Clean đang phục vụ.", limits)["pass"]


def test_path_guard_rejects_r_set():
    for rel in ("reports/lockbox/x.json", "a/predictions_test.parquet", "data/quarantine/x", "mlflow.db", "05_artifacts/a.db"):
        with pytest.raises(PermissionError):
            DA.guard_path(rel)
    assert DA.guard_path("models/challenger_v5/predictions_validation_clean_3way.parquet")
