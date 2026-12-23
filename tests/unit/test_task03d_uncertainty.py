"""TASK 03D (SPEC-TASK03D-PARAM-UNCERTAINTY-V3): unit tests on synthetic data only (PLAN §11)."""

from __future__ import annotations

import json
import sys
import types
from decimal import Decimal, localcontext
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from credit_risk.evaluation import parameter_uncertainty as P

REPO = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO / "scripts" / "experiments"))
import run_task03d_uncertainty as RUN  # noqa: E402


def logistic_data(n: int, theta: list[float], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.standard_normal((n, len(theta) - 1))])
    y = (rng.random(n) < expit(X @ np.asarray(theta))).astype(np.float64)
    return X, y


# ---------------------------------------------------------------- tree arms
def test_best_iter_within():
    L = np.full(600, 1.0)
    L[392] = L[394] = 0.5
    assert P.best_iter_within(L, 400) == 393
    L[511] = 0.4
    assert (P.best_iter_within(L, 400), P.best_iter_within(L, 2000)) == (393, 512)
    short = np.linspace(1.0, 0.5, 380)
    assert P.best_iter_within(short, 400) == P.best_iter_within(short, 2000) == 380


def _lgb_data():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((20_000, 6))
    y = (rng.random(20_000) < expit(X[:, 0] - X[:, 1] * X[:, 2] - 2)).astype(int)
    return X[:15_000], y[:15_000], X[15_000:], y[15_000:]


def _lgb_fit(cap: int, extra: list | None = None):
    xf, yf, xs, ys = _lgb_data()
    clf = lgb.LGBMClassifier(n_estimators=cap, learning_rate=0.1, num_leaves=15, random_state=7, n_jobs=2, deterministic=True,
                             force_col_wise=True, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbosity=-1)
    clf.fit(xf, yf, eval_set=[(xs, ys)], eval_names=["train_stop"], eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0), *(extra or [])])
    return clf, xs


def test_lightgbm_prefix_parity():
    small, xs = _lgb_fit(60)
    big, _ = _lgb_fit(200)
    L_small, L_big = small.evals_result_["train_stop"]["binary_logloss"], big.evals_result_["train_stop"]["binary_logloss"]
    k = P.best_iter_within(L_big, 60)
    assert k == P.best_iter_within(L_small, 60)
    assert np.max(np.abs(small.predict_proba(xs, num_iteration=k) - big.predict_proba(xs, num_iteration=k))) <= 1e-12
    assert P.best_iter_within(L_big, 200) == big.best_iteration_


def test_guard_callback_raises_and_is_inert():
    with pytest.raises(P.Blocked):
        _lgb_fit(50, [P.guard_callback(lambda: 9.9, lambda: 0.0, cap_gb=3.3, runtime_s=100)])
    with pytest.raises(P.Blocked):
        _lgb_fit(50, [P.guard_callback(lambda: 0.1, lambda: 101.0, cap_gb=3.3, runtime_s=100)])
    guard = P.guard_callback(lambda: 0.1, lambda: 0.0, cap_gb=3.3, runtime_s=100)
    assert guard.order > 30
    a, xs = _lgb_fit(50, [guard])
    b, _ = _lgb_fit(50)
    assert np.array_equal(a.predict_proba(xs), b.predict_proba(xs))


# ---------------------------------------------------------------- Newton, Fisher, sandwich
def test_newton_matches_sklearn():
    X, y = logistic_data(5000, [-1.0, 0.8, -0.5, 0.3])
    fit = P.logistic_newton(X, y)
    sk = LogisticRegression(penalty=None, tol=1e-12, max_iter=10_000).fit(X[:, 1:], y)
    assert np.max(np.abs(fit["theta"] - np.r_[sk.intercept_, sk.coef_[0]])) <= 1e-6
    assert fit["converged"] and fit["grad_inf_over_n"] <= 1e-9


def test_chunked_equals_full():
    X, y = logistic_data(200, [-1.0, 0.8, -0.5])
    theta = np.array([-0.5, 0.2, 0.1])
    a, b = P.grad_hess(X, y, theta, chunk=7), P.grad_hess(X, y, theta, chunk=10_000)
    assert np.max(np.abs(a[1] - b[1])) <= 1e-10 and np.max(np.abs(a[2] - b[2])) <= 1e-10


def test_sandwich_close_to_fisher_when_well_specified():
    X, y = logistic_data(50_000, [-1.0, 0.8, -0.5, 0.3], seed=1)
    res = P.logistic_mle(X, y)
    ratio = np.asarray(res["se_sandwich"]) / np.asarray(res["se_fisher"])
    assert res["status"] == "IDENTIFIABLE" and np.all((ratio >= 0.9) & (ratio <= 1.1))


def test_sandwich_matches_explicit_loop():
    X = np.array([[1, 0.0], [1, 1.0], [1, 2.0], [1, -1.0], [1, 0.5], [1, -0.5]])
    y = np.array([0, 1, 1, 0, 0, 1.0])
    theta = np.array([0.2, 0.7])
    info, meat = np.zeros((2, 2)), np.zeros((2, 2))
    for xi, yi in zip(X, y):
        q = expit(xi @ theta)
        info += q * (1 - q) * np.outer(xi, xi)
        meat += (yi - q) ** 2 * np.outer(xi, xi)
    inv = np.linalg.inv(info)
    out = P.fisher_and_sandwich(X, y, theta, chunk=4)
    assert np.max(np.abs(out["cov_fisher"] - inv)) <= 1e-8
    assert np.max(np.abs(out["cov_sandwich"] - inv @ meat @ inv)) <= 1e-8


# ---------------------------------------------------------------- backtracking gain (Codex implementation review R1, 03D-B1)
def _gain(eta: float, y: int, d: float) -> float:
    return P.log_likelihood_gain(np.array([[1.0]]), np.array([float(y)]), np.array([eta]), np.array([d]))


@pytest.mark.parametrize("eta,y,d,want", [(100, 1, -200, -100), (-100, 0, 200, -100), (-100, 1, 200, 100), (100, 0, -200, 100)])
def test_gain_codex_counterexample_both_tails(eta, y, d, want):
    assert _gain(eta, y, d) == pytest.approx(want, abs=1e-9)


def test_gain_matches_high_precision_reference():
    def reference(eta: float, y: int, d: float) -> float:
        with localcontext() as ctx:
            ctx.prec = 220  # resolves 1 + exp(-300)
            def loss(t: Decimal) -> Decimal:
                return (1 + (-(2 * y - 1) * t).exp()).ln()
            return float(loss(Decimal(eta)) - loss(Decimal(eta) + Decimal(d)))

    for eta in (-100.0, -40.0, -5.0, 0.0, 5.0, 40.0, 100.0):
        for d in (-200.0, -40.0, -1.5, -1.0, -1e-9, 1e-9, 1.0, 1.5, 40.0, 200.0):
            for y in (0, 1):
                assert _gain(eta, y, d) == pytest.approx(reference(eta, y, d), rel=1e-12, abs=0), (eta, y, d)


@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_newton_rejects_non_finite_gain(monkeypatch, bad):
    X, y = logistic_data(500, [-1.0, 0.8])
    monkeypatch.setattr(P, "log_likelihood_gain", lambda *a, **k: bad)
    fit = P.logistic_newton(X, y)
    assert fit["iterations"] == 0 and fit["theta"][1] == 0.0 and not fit["converged"]


# ---------------------------------------------------------------- VALIDATION curve points (03D-B2)
def test_curve_points_never_exceed_the_trees_in_the_booster():
    booster = types.SimpleNamespace(num_trees=lambda: 687)  # seed 46: 717 rounds ran, 687 trees kept
    assert RUN.curve_points(booster, [397, 687]) == [100, 200, 300, 397, 400, 500, 600, 687]
    clf, _ = _lgb_fit(200)  # early stopping truncates the sklearn booster to best_iteration_
    assert clf.booster_.num_trees() == clf.best_iteration_ < len(clf.evals_result_["train_stop"]["binary_logloss"])
    assert max(RUN.curve_points(clf.booster_, [clf.best_iteration_])) == clf.booster_.num_trees()


# ---------------------------------------------------------------- separation (PLAN §4.6, B1)
def _assert_not_identifiable(res: dict) -> None:
    assert res["status"] == "NOT_IDENTIFIABLE"
    assert not {"theta", "se_fisher", "se_sandwich", "cov_fisher", "cov_sandwich"} & set(res)


def test_complete_separation():
    x = np.linspace(-1, 1, 400)
    X = np.column_stack([np.ones(400), x])
    _assert_not_identifiable(P.logistic_mle(X, (x > 0).astype(float)))


def _codex_counterexample() -> tuple[np.ndarray, np.ndarray]:
    """Codex Round 1, verbatim (given by Human): groups 00, 10, 01, 11 of 2,000 rows with P(y=1) = 0, 0.5, 0.5, 1."""
    rows, y = [], []
    for (x1, x2), ones in (((0, 0), 0), ((1, 0), 1000), ((0, 1), 1000), ((1, 1), 2000)):
        rows += [(1.0, x1, x2)] * 2000
        y += [1.0] * ones + [0.0] * (2000 - ones)
    return np.asarray(rows), np.asarray(y)


def test_b1_codex_counterexample_passes_convergence_but_has_no_mle():
    X, y = _codex_counterexample()
    theta = np.array([-27.0, 27.0, 27.0])
    res = P.assess(X, y, theta)
    # every numeric criterion of §4.4 (a)-(d) is satisfied at this point ...
    assert res["grad_inf_over_n"] == pytest.approx(4.70e-13, rel=0.01)
    assert res["decrement_over_2n"] == pytest.approx(4.70e-13, rel=0.01)
    assert res["converged"] and res["reasons"] == ["e_SEPARATION_NOT_EXCLUDED"]
    # ... and only the certificate refuses to publish a standard error
    assert res["certificate"]["status"] == "SEPARATION_NOT_EXCLUDED"
    _assert_not_identifiable(res)
    _assert_not_identifiable(P.logistic_mle(X, y))


@pytest.mark.parametrize("with_boundary", [True, False])
def test_b1_multivariate_separation(with_boundary):
    rng = np.random.default_rng(5)
    x = rng.standard_normal((3000, 2))
    if with_boundary:
        t = rng.standard_normal(40)
        x = np.vstack([x, np.column_stack([t, -t])])
    s = x.sum(axis=1)
    y = (s > 0).astype(float)
    if with_boundary:
        y[-40:] = np.arange(40) % 2
    for j in range(2):  # each column alone overlaps: the per-column check of V2 cannot see this
        assert x[y == 0, j].max() > x[y == 1, j].min() and x[y == 1, j].max() > x[y == 0, j].min()
    res = P.logistic_mle(np.column_stack([np.ones(len(y)), x]), y)
    assert res["certificate"]["status"] == "SEPARATION_NOT_EXCLUDED"
    _assert_not_identifiable(res)


def test_b1_overlap_is_certified_and_chunk_invariant():
    X, y = logistic_data(5000, [-1.0, 0.8, -0.5], seed=2)
    theta = P.logistic_newton(X, y)["theta"]
    a, b = P.overlap_certificate(X, y, theta, chunk=7), P.overlap_certificate(X, y, theta)
    assert a["status"] == b["status"] == "CERTIFIED"
    assert b["m"] > 0 and b["b"] <= b["m"] / 2
    assert abs(a["m"] - b["m"]) <= 1e-12 and abs(a["rho_norm"] - b["rho_norm"]) <= 1e-12


def test_b1_r2_two_parameters():
    z = np.linspace(-3, 3, 500)
    X = np.column_stack([np.ones(500), z])
    _assert_not_identifiable(P.logistic_mle(X, (z > 0.5).astype(float)))
    y = (np.random.default_rng(0).random(500) < expit(z)).astype(float)
    assert P.logistic_mle(X, y)["certificate"]["status"] == "CERTIFIED"


def test_singular_design_is_fail_closed():
    X, y = logistic_data(500, [0.0, 1.0])
    X = np.column_stack([X, X[:, 1]])
    _assert_not_identifiable(P.logistic_mle(X, y))


# ---------------------------------------------------------------- design matrix (§4.4)
def _frame(n: int = 5000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    miss = rng.random(n) < 0.3
    d, e = rng.standard_normal(n), rng.standard_normal(n)
    d[miss], e[miss] = np.nan, np.nan
    rare = rng.standard_normal(n)
    rare[:10] = np.nan
    cat = rng.choice(["u", "v", "w"], n, p=[0.2, 0.5, 0.3]).astype(object)
    return pd.DataFrame({"a": a, "b": b, "c": a + b, "d": d, "e": e, "rare": rare, "const": np.ones(n),
                         "cat": pd.Categorical(cat, categories=["u", "v", "w"]), "empty": pd.Categorical([None] * n, categories=[])})


def test_lr_design_rules():
    x = _frame()
    X, spec = P.fit_design(x, min_count=100, winsor=(0.0, 1.0))  # no winsorising, so c = a + b stays exact
    assert spec["columns"][0] == "intercept" and X.dtype == np.float32 and X.shape == (len(x), len(spec["columns"]))
    dropped = spec["dropped"]
    assert "c" in dropped and "d__missing" in spec["columns"] and "e__missing" in dropped and "rare__missing" in dropped
    assert "const" in dropped and "empty" in dropped
    assert spec["categorical"]["cat"]["reference"] == "v" and "cat=v" not in spec["columns"]
    assert np.max(np.abs(P.transform(x, spec) - X)) == 0


def test_lr_design_learns_only_from_fit_x():
    x = _frame()
    _, spec = P.fit_design(x, min_count=100)
    before = json.dumps(spec, sort_keys=True)
    other = _frame(seed=9)
    P.transform(other, spec)
    assert json.dumps(spec, sort_keys=True) == before
    assert "y" not in P.fit_design.__code__.co_varnames


# ---------------------------------------------------------------- bands, tiers
def test_delta_logit_band_by_hand():
    X = np.array([[1.0, 2.0], [1.0, -1.0]])
    theta = np.array([-1.0, 0.5])
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    eta, se = P.delta_logit_band(X, theta, cov, chunk=1)
    assert np.max(np.abs(eta - [0.0, -1.5])) <= 1e-8
    assert np.max(np.abs(se - [np.sqrt(0.04 + 4 * 0.09 + 4 * 0.01), np.sqrt(0.04 + 0.09 - 2 * 0.01)])) <= 1e-8


def test_tier_flip_share():
    seeds = [np.array([0.01, 0.02, 0.10, 0.20]), np.array([0.02, 0.04, 0.10, 0.20]), np.array([0.01, 0.02, 0.16, 0.20])]
    assert P.tier_flip_share(seeds, (0.03, 0.08, 0.15)) == 0.5


# ---------------------------------------------------------------- DEC gate and order (B2)
SHA = "a" * 64
GOOD = f"## DEC-EXP-013 - x\n\n- plan `{SHA}`\n- Status: ACCEPTED (Human)\n\n## DEC-OTHER - y\n"
BAD = {"no_entry": "## DEC-EXP-012 - x\n- Status: ACCEPTED\n", "proposed": GOOD.replace("ACCEPTED", "PROPOSED"),
       "wrong_sha": GOOD.replace(SHA, "b" * 64), "no_backtick": GOOD.replace(f"`{SHA}`", SHA)}


def test_check_dec():
    P.check_dec(GOOD, "DEC-EXP-013", SHA)
    for text in BAD.values():
        with pytest.raises(ValueError):
            P.check_dec(text, "DEC-EXP-013", SHA)


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """The real `main` and stage order with fake data; every fit entry point is a spy."""
    log: list[str] = []
    calls = {"cox": 0, "fit_platt": 0, "lgbm_fit": 0, "newton": 0}

    def spy(name):
        def inner(*a, **k):
            calls[name] += 1
        return inner

    monkeypatch.setattr(RUN, "cox_fit", spy("cox"))
    monkeypatch.setattr(RUN.S, "fit_platt", spy("fit_platt"))
    monkeypatch.setattr(lgb.LGBMClassifier, "fit", spy("lgbm_fit"))
    monkeypatch.setattr(RUN.P, "logistic_newton", spy("newton"))
    monkeypatch.setattr(RUN, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(RUN, "preflight", lambda: log.append("AC-0") or {})
    monkeypatch.setattr(RUN, "take_snapshot", lambda: [])
    monkeypatch.setattr(RUN, "worktree_status", lambda: set())
    monkeypatch.setattr(RUN, "input_mismatches", lambda: [])
    monkeypatch.setattr(RUN, "stage_r1", lambda ctx: log.append("R1") or {"fake_r1": True})
    monkeypatch.setattr(RUN, "stage_r2", lambda ctx: log.append("R2") or RUN.cox_fit() or {})

    def f1(ctx):
        log.append("F1")
        lgb.LGBMClassifier().fit()
        RUN.S.fit_platt()
        return {}

    monkeypatch.setattr(RUN, "stage_f1", f1)
    monkeypatch.setattr(RUN, "stage_f2", lambda ctx: log.append("F2") or RUN.P.logistic_newton() or {})
    monkeypatch.setattr(RUN, "finalize", lambda ctx: log.append("FINAL"))
    real_check = RUN.P.check_dec
    monkeypatch.setattr(RUN.P, "check_dec", lambda *a: log.append("DEC") or real_check(*a))
    return tmp_path, log, calls


@pytest.mark.parametrize("case", list(BAD))
def test_dec_gate_blocks_every_fit(fake_run, case):
    root, log, calls = fake_run
    (root / "DECISIONS.md").write_text(BAD[case].replace(SHA, RUN.APPROVED_PLAN_SHA256).replace("b" * 64, "c" * 64), encoding="utf-8")
    assert RUN.main() == 1
    assert log == ["AC-0", "R1", "DEC"] and set(calls.values()) == {0}
    blocked = json.loads((root / RUN.OUT / "run_blocked.json").read_text(encoding="utf-8"))
    assert blocked["blocked"].startswith("DEC_GATE_BLOCKED") and blocked["r1"] == {"fake_r1": True}
    assert json.loads((root / RUN.OUT / "results_r1.json").read_text(encoding="utf-8")) == {"fake_r1": True}


def test_stage_order(fake_run):
    root, log, calls = fake_run
    (root / "DECISIONS.md").write_text(GOOD.replace(SHA, RUN.APPROVED_PLAN_SHA256), encoding="utf-8")
    RUN.main()
    assert log[:7] == ["AC-0", "R1", "DEC", "R2", "F1", "F2", "FINAL"] and calls["cox"] == 1


# ---------------------------------------------------------------- B3 modules and code pins
def test_foreign_repo_module_fails_ac0b(tmp_path):
    def mod(rel: str) -> types.ModuleType:
        m = types.ModuleType(rel)
        m.__file__ = str(tmp_path / rel)
        return m

    mods = {"ok": mod("src/ok.py"), "site": mod(".venv/Lib/x.py"), "builtin": types.ModuleType("b")}
    assert RUN.foreign_modules(mods, tmp_path, ["src/ok.py"]) == []
    mods["bad"] = mod("src/extra.py")
    assert RUN.foreign_modules(mods, tmp_path, ["src/ok.py"]) == ["src/extra.py"]


def test_wrong_code_sha_fails_ac0b(tmp_path):
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")
    good = RUN.file_sha256(tmp_path / "f.py")
    assert RUN.sha_mismatches(tmp_path, {"C1": ("f.py", good)}) == []
    assert RUN.sha_mismatches(tmp_path, {"C1": ("f.py", "0" * 64)}) == ["C1"]


def test_registered_allowlist_matches_plan_and_excludes_set_r():
    text = (REPO / RUN.PLAN).read_text(encoding="utf-8")
    assert len(RUN.INPUTS) == 53
    for rel, sha in RUN.INPUTS.values():
        assert f"`{rel}`" in text and f"`{sha}`" in text
    assert not [rel for rel, _ in RUN.INPUTS.values() if RUN.D.is_restricted(rel)]
    assert RUN.plan_sha256((REPO / RUN.PLAN).read_bytes()) == RUN.APPROVED_PLAN_SHA256


def test_report_guard_keeps_mandatory_sentences():
    assert RUN.guard_report("\n".join(RUN.MANDATORY_NOTES))["pass"]
    assert not RUN.guard_report("Seed 43 nên thay V5.")["pass"]
