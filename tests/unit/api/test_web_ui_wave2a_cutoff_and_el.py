"""Wave 2A (SPEC-WEB-UI-WAVE2-PA-A V3 §1): monthly loss-rate trend and the read-only cut-off simulator (V5 vs Champion A)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.service import DecisionSupportService

PASSWORD = "demo@2026"
N, DEFAULTS = 222_681, 9_829  # 01-03/2020 VALIDATION


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> DecisionSupportService:
    return DecisionSupportService(APIConfig(audit_db_path=tmp_path_factory.mktemp("wave2a") / "audit.db"))


@pytest.fixture(scope="module")
def sim(service):
    return service.get_cutoff_simulation()


# ---------------------------------------------------------------------------------------------------------------- monthly loss trend
def test_monthly_loss_trend_has_4_months_and_only_april_is_partial(service: DecisionSupportService) -> None:
    ins = service.get_portfolio_insights()
    trend = {p.month: p for p in ins.monthly_loss_trend}
    assert list(trend) == ["2020-01", "2020-02", "2020-03", "2020-04"]
    assert [m for m, p in trend.items() if not p.is_full_month] == ["2020-04"]
    assert (trend["2020-04"].rows, trend["2020-04"].defaults) == (4_113, 84)
    assert sum(p.rows for p in trend.values()) == 226_794
    assert len(ins.spline_trend) >= 4  # legacy field kept (test_api_v1.py)


def test_monthly_loss_rates_are_lgd1_and_match_the_measured_45pct_values(service: DecisionSupportService) -> None:
    ins = service.get_portfolio_insights()
    trend = {p.month: p for p in ins.monthly_loss_trend}
    jan, apr = trend["2020-01"], trend["2020-04"]
    assert (jan.expected_loss_rate_pct, jan.actual_loss_rate_pct) == (4.0, 4.99)  # SUM(amt*pd)/SUM(amt), LGD = 1
    assert ins.assumed_lgd == 0.45

    def at_lgd(p, lgd=ins.assumed_lgd):  # what the chart plots: amount-based rate x assumed LGD (no double rounding)
        return (round(p.expected_loss_million_at_lgd1 / (p.disbursed_billion * 1e3) * 100 * lgd, 2),
                round(p.actual_loss_million_at_lgd1 / (p.disbursed_billion * 1e3) * 100 * lgd, 2))

    # exact for model B: Jan 1.80 / 2.24; Apr 1.57 / 1.12 (actual-loss side is model independent)
    assert at_lgd(jan) == (1.80, 2.24) and at_lgd(apr) == (1.57, 1.12)
    assert all(at_lgd(p)[0] < at_lgd(p)[1] for p in trend.values() if p.is_full_month)  # model EL below realized loss on 01-03/2020
    for p in trend.values():
        assert p.expected_loss_rate_pct == pytest.approx(p.expected_loss_million_at_lgd1 / (p.disbursed_billion * 1e3) * 100, abs=0.01)


# ---------------------------------------------------------------------------------------------------------------- cut-off simulator
def test_population_and_100_monotonic_points(sim) -> None:
    assert (sim.total_cases, sim.total_defaults) == (N, DEFAULTS) and sim.months == ["2020-01", "2020-02", "2020-03"]
    for curve in (sim.challenger, sim.champion):
        assert [p.retention_pct for p in curve] == list(range(1, 101))
        assert all(b.kept_cases > a.kept_cases and b.pd_cutoff >= a.pd_cutoff and b.caught_defaults <= a.caught_defaults
                   for a, b in zip(curve, curve[1:]))
        assert all(p.kept_cases + p.rejected_cases == N and p.kept_defaults + p.caught_defaults == DEFAULTS for p in curve)
        last = curve[-1]
        assert (last.kept_cases, last.caught_defaults, last.avoided_actual_loss_lgd1, last.rejected_exposure) == (N, 0, 0.0, 0.0)
        assert last.kept_exposure == pytest.approx(sim.total_exposure, abs=0.05)


def test_integer_half_up_retention_count_locks_r50(sim) -> None:
    assert sim.challenger[49].kept_cases == sim.champion[49].kept_cases == 111_341  # (N*50 + 50) // 100; Python round() gives 111_340
    assert all(p.kept_cases == (N * p.retention_pct + 50) // 100 for p in sim.challenger)


def test_at_85pct_v5_beats_champion_on_realized_metrics_while_champion_el_looks_lower(sim) -> None:
    v5, ch = sim.challenger[84], sim.champion[84]
    assert (round(v5.bad_capture_rate_pct, 2), round(ch.bad_capture_rate_pct, 2)) == (47.32, 45.43)
    assert v5.avoided_actual_loss_lgd1 > ch.avoided_actual_loss_lgd1 and v5.kept_actual_loss_lgd1 < ch.kept_actual_loss_lgd1
    assert v5.kept_el_lgd1 > ch.kept_el_lgd1  # EL ranking points the wrong way: never rank models by it (review B1)
    assert (round(0.45 * v5.avoided_actual_loss_lgd1 / 1e6, 2), round(0.45 * ch.avoided_actual_loss_lgd1 / 1e6, 2)) == (153.85, 149.76)
    assert "không dùng để xếp hạng" in sim.ranking_note_vi and sim.selection_bias_note_vi and "DEC-FINAL-TEST-001" in sim.readonly_policy_note_vi


def test_response_has_no_per_case_labels(sim) -> None:
    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys(v)

    assert not {"case_id", "actual_default", "y_true"} & set(keys(sim.model_dump()))
    assert all(p.kept_cases >= 2_227 for p in sim.challenger)  # smallest group is 1% of the book, never one case


def test_concurrent_first_calls_share_one_result(tmp_path) -> None:
    svc = DecisionSupportService(APIConfig(audit_db_path=tmp_path / "audit.db"))
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: svc.get_cutoff_simulation(), range(32)))
    assert all(r is results[0] for r in results)
    svc.case_repo.invalidate_cache()
    assert svc.get_cutoff_simulation().model_dump() == results[0].model_dump()


# ---------------------------------------------------------------------------------------------------------------- RBAC
def test_cutoff_endpoint_is_risk_manager_only_when_auth_is_required(tmp_path) -> None:
    app = create_app(APIConfig(audit_db_path=tmp_path / "audit.db", auth_required=True))
    anon = TestClient(app)
    assert (anon.get("/api/v1/analytics/cutoff-simulation").status_code, anon.get("/api/v1/analytics/cutoff-simulation").json()["detail"]) == (401, "AUTH_REQUIRED")
    for user, code in (("maker_01", 403), ("checker_a", 403), ("risk_manager", 200)):
        c = TestClient(app)
        assert c.post("/api/v1/auth/login", json={"username": user, "password": PASSWORD}).status_code == 200
        res = c.get("/api/v1/analytics/cutoff-simulation")
        assert res.status_code == code, user
        if code == 403:
            assert res.json()["detail"] == "ROLE_FORBIDDEN"
        else:
            assert res.json()["total_cases"] == N
    assert "cutoff" not in TestClient(app).get("/api/v1/analytics/portfolio-insights").text.lower()


def test_cutoff_endpoint_is_open_in_legacy_mode(tmp_path) -> None:
    res = TestClient(create_app(APIConfig(audit_db_path=tmp_path / "audit.db"))).get("/api/v1/analytics/cutoff-simulation")
    assert res.status_code == 200 and len(res.json()["challenger"]) == 100
