"""AC-E10-07: the 7 deterministic tests of SPEC-E10-SKEW-FIX-AND-ROUTING-V1 on tiny synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

from credit_risk.models import e10_skew_fix_and_routing as E

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sha_mismatch_fails_closed(tmp_path: Path) -> None:
    f = tmp_path / "a.parquet"
    f.write_bytes(b"locked")
    good = E.sha256_file(f)
    assert E.verify_pins(tmp_path, {"a.parquet": good}) == [{"path": "a.parquet", "sha256": good}]
    f.write_bytes(b"lockeD")  # one byte changed
    with pytest.raises(RuntimeError, match="SHA-256"):
        E.verify_pins(tmp_path, {"a.parquet": good})
    with pytest.raises(RuntimeError, match="missing"):
        E.verify_pins(tmp_path, {"b.parquet": good})


def test_skew_audit_selects_exactly_the_averaged_embedding_columns() -> None:
    """OOF rows keep one fold's latent axes; held-out rows get the mean of 5 unaligned folds -> std collapses. Logits are aligned and stay put."""
    rng = np.random.default_rng(0)
    n = 20_000

    def split(oof: bool) -> pd.DataFrame:
        logit = rng.normal(0, 1, n)
        cols = {}
        for c in E.AVERAGED_SUP_COLS:
            if c in E.SKEWED_E08_COLS:  # 5 folds whose latent axis flips sign between fits: the mean cancels, one fold does not
                folds = np.stack([sign * 3 * logit + rng.normal(0, 0.1, n) for sign in (1, -1, 1, -1, -1)])
                cols[c] = folds[0] if oof else folds.mean(0)
            else:
                cols[c] = logit + rng.normal(0, 0.1, n)
        return pd.DataFrame(cols)

    tf, ts, va = split(True), split(False), split(False)
    audit = E.skew_audit(tf, ts, va, E.AVERAGED_SUP_COLS)
    assert E.select_skewed(audit) == E.SKEWED_E08_COLS
    assert all(audit[c]["psi_ts_val"] < 0.05 for c in E.AVERAGED_SUP_COLS)  # TS and VAL are scored the same way
    assert len(E.CLEAN_SUP_COLS) == 6 and not set(E.CLEAN_SUP_COLS) & set(E.SKEWED_E08_COLS)


def test_gated_design_has_20_parameters_and_json_inference_matches_sklearn() -> None:
    rng = np.random.default_rng(1)
    n = 4_000
    p = [np.clip(rng.beta(1, 20, n), 0, 1) for _ in range(3)]
    p[0][:3] = [0.0, 1.0, 0.5]  # clipping keeps the logits finite
    regime = rng.choice(E.REGIMES, n)
    x = E.gated_design(*p, regime)
    assert x.shape == (n, 19) and np.isfinite(x).all() and len(E.DESIGN_NAMES) == 19
    y = (rng.random(n) < p[1]).astype(int)
    y[:2] = [0, 1]
    st = E.GatedLRStacker().fit(x, y)
    assert st.params["n_params"] == 20 and st.params["C"] == 0.3
    ref = LogisticRegression(C=0.3, max_iter=1000).fit((x - x.mean(0)) / x.std(0), y).predict_proba((x - x.mean(0)) / x.std(0))[:, 1]
    restored = E.GatedLRStacker()
    restored.params = json.loads(json.dumps(st.params))  # JSON round trip, no pickle
    assert np.allclose(restored.predict_proba(x), np.clip(ref, E.PROB_EPS, 1 - E.PROB_EPS), atol=1e-9)


def test_routers_route_exactly_the_same_workload() -> None:
    rng = np.random.default_rng(2)
    n = 1_001
    signals = {"grey": -np.abs(rng.random(n) - 0.1), "ties": np.repeat([0.0, 1.0], [600, 401]), "const": np.zeros(n), "rand": rng.random(n)}
    for cap in (0.10, 0.20):
        counts = {k: int(E.route_top(s, cap).sum()) for k, s in signals.items()}
        assert set(counts.values()) == {round(cap * n)}
    r = E.route_top(signals["ties"], 0.2)
    assert r[600:].sum() == 200  # the highest signal is routed first


def test_clopper_pearson_and_sla_violation_rule() -> None:
    for k, n in ((0, 50), (3, 120), (50, 50), (33, 1_700)):
        ci = binomtest(k, n).proportion_ci(method="exact")
        assert np.allclose(E.clopper_pearson(k, n), (ci.low, ci.high), atol=1e-10)
    y = np.r_[np.zeros(970), np.ones(30)].astype(int)  # 3.0 % bad, n = 1000 -> CI low ~2.03 % > 2 %
    s = np.linspace(0, 1, 1000)
    assert E.sla_audit(y, s, 1.0)["violation"] is True
    assert E.sla_audit(y[:900], s[:900], 1.0)["violation"] is False  # 0 % bad
    small = E.sla_audit(np.r_[np.zeros(97), np.ones(3)].astype(int), s[:100], 1.0)  # 3 % but n = 100: CI low < 2 %
    assert small["bad_rate"] == 0.03 and small["violation"] is False
    cut = E.sla_threshold(np.arange(10.0), np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), target=0.2)
    assert cut == 9.0  # 2/10 = 20 % is still within target at the very end


def test_mature_mask_drops_april_and_thin_months() -> None:
    dates = np.r_[np.repeat("2020-01-15", 12_000), np.repeat("2020-03-31", 10_000), np.repeat("2020-04-01", 15_000), np.repeat("2020-02-10", 50)]
    m = E.mature_mask(dates)
    assert m[:22_000].all() and not m[22_000:].any()
    assert E.mature_mask(dates, min_month_rows=1)[-50:].all()  # smoke mode keeps small months, never April


def test_routing_policy_is_simulation_only_and_api_never_reads_it(tmp_path: Path) -> None:
    pol = E.build_routing_policy("ens_e10_gated_lr", 0.09, {"capacity_10pct": 0.02}, {"rows": []})
    assert pol["status"] == "SIMULATION_ONLY" and pol["serving_api_bound"] is False
    assert pol["score_source"] == "ens_e10_gated_lr" and pol["model_id"] == "CR_E10_SKEW_FIX_ROUTING"
    z = pol["zones_by_capacity"]["capacity_10pct"]
    assert z["AUTO_APPROVE"]["pd_lt"] == pytest.approx(0.07) and z["AUTO_REJECT"]["pd_gt"] == pytest.approx(0.11)
    assert E.find_policy_consumers(REPO_ROOT / "src" / "credit_risk" / "api") == []  # G12 on the real API package
    (tmp_path / "service.py").write_text("POLICY = 'models/challenger_v5/e10_routing/routing_policy_e10.json'\n", encoding="utf-8")
    assert len(E.find_policy_consumers(tmp_path)) == 1  # the guard does fire
