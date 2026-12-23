"""T1: column-level PIT contract, lineage validation, hard-block propagation, profiles and Strict eligibility (PLAN V3 §2.2-2.4)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from credit_risk.gold import feature_contract as fc
from credit_risk.gold.feature_contract import (CONTRACT, FeatureContract, FeatureContractError, PITStatus, TimeControl, ValueNature,
                                               assert_profile_allowed, blocked_source, hard_blocked, is_strict_eligible, risk_label,
                                               strict_features, validate_lineage)

REPO = Path(__file__).resolve().parents[3]
EV = "code:src/credit_risk/gold/feature_wave2.py:141"
COUNT_EV = "code:src/credit_risk/gold/aggregator.py:106"
EXC, DER = TimeControl.EVENT_LT_T0_NULL_EXCLUDED, TimeControl.DERIVED


def rec(name: str, **kw) -> FeatureContract:
    base = dict(group="t", time_control=TimeControl.NO_TIME_ANCHOR, evidence=EV)
    base.update(kw)
    return FeatureContract(name=name, **base)


def der(name: str, deps: tuple[str, ...], **kw) -> FeatureContract:
    return rec(name, time_control=DER, derived_from=deps, **kw)


def literal_assignment(path: str, name: str):
    tree = ast.parse((REPO / path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value.args[0] if isinstance(node.value, ast.Call) else node.value)
    raise AssertionError(f"{name} not found in {path}")


# ------------------------------------------------------------------------------------------------ real contract
def test_contract_covers_w4_exactly():
    from credit_risk.models.dataset import get_feature_metadata
    assert list(fc.V5_ORDER) == get_feature_metadata(wave=4).all_feature_columns
    assert len(CONTRACT) == 135 and CONTRACT[-1].name == fc.RECON


def test_legacy_lists_match_contract():
    from credit_risk.models import v5_pit_remediation as R
    from credit_risk.models import v5_sr11_7_clean as S
    assert fc.CONFIRMED4 == frozenset(R.CONFIRMED4)
    assert fc.UNRESOLVED18 == frozenset(R.UNRESOLVED18)
    assert fc.AVAILABLE10 == frozenset(R.AVAILABLE10)
    assert fc.TAX5 == frozenset(S.DROPPED_TAX5)
    assert fc.TAX5 == frozenset(literal_assignment("src/credit_risk/api/service.py", "EXTINCT_TAX_FEATURES"))


def test_profile_sizes():
    p = fc.PROFILES
    assert (len(p["CONTROL_C125"]), len(p["REMEDIATED_126"]), len(p["CONSERVATIVE_108"])) == (125, 126, 108)
    assert p["REMEDIATED_126"][-1] == fc.RECON and p["REMEDIATED_126"][:-1] == p["CONTROL_C125"]
    assert list(p["CONTROL_C125"]) == [c for c in fc.V5_ORDER if c not in fc.CONFIRMED4 | fc.TAX5]  # V5 order kept
    assert list(p["CONSERVATIVE_108"]) == [c for c in p["REMEDIATED_126"] if c not in fc.UNRESOLVED18]


def test_no_hard_block_in_any_new_profile():
    assert len(fc.HARD_BLOCKED) == 9 and fc.HARD_BLOCKED == fc.CONFIRMED4 | fc.TAX5
    for name in fc.TRAINABLE_PROFILES:
        assert not set(assert_profile_allowed(name)) & fc.HARD_BLOCKED


def test_conservative_has_no_derived_dependency_on_unresolved():
    by_name = {c.name: c for c in CONTRACT}

    def ancestors(n: str) -> set[str]:
        out = set()
        for d in by_name[n].derived_from:
            out |= {d} | ancestors(d)
        return out

    for n in fc.PROFILES["CONSERVATIVE_108"]:
        assert not ancestors(n) & (fc.UNRESOLVED18 | fc.HARD_BLOCKED), n


def test_unknown_or_original_profile_rejected():
    for bad in ("ORIGINAL_134", "STRICT", "X", ""):
        with pytest.raises(FeatureContractError):
            assert_profile_allowed(bad)


def test_code_evidence_points_at_real_lines():
    for c in CONTRACT:
        for token, is_nature in ((c.evidence, False), (c.nature_evidence, True)):
            m = re.match(r"^code:(.+):(\d+)$", token or "")
            if not m:
                continue
            lines = (REPO / m.group(1)).read_text(encoding="utf-8").splitlines()
            line = lines[int(m.group(2)) - 1]
            if is_nature:
                assert "count" in line.lower(), (c.name, line)
            else:
                needles = {c.name} | {s.split(".", 1)[1] for s in c.source}
                assert any(n in line for n in needles), (c.name, line)


def test_contract_sha_is_stable_and_profiles_hashed():
    assert fc.contract_sha256() == fc.contract_sha256() and len(fc.contract_sha256()) == 64
    assert set(fc.profile_sha256s()) == set(fc.PROFILES)


# ------------------------------------------------------------------------------------------------ lineage (R02)
def test_lineage_missing_dependency_raises():
    with pytest.raises(FeatureContractError, match="not a contract column"):
        validate_lineage([rec("a"), der("c", ("tax_employer_pmt_meen",))])


def test_lineage_self_reference_raises():
    with pytest.raises(FeatureContractError, match="itself"):
        validate_lineage([der("a", ("a",))])


def test_lineage_two_cycle_raises():
    with pytest.raises(FeatureContractError, match="cycle"):
        validate_lineage([der("a", ("b",)), der("b", ("a",))])


def test_lineage_three_cycle_raises():
    with pytest.raises(FeatureContractError, match="cycle"):
        validate_lineage([der("a", ("c",)), der("b", ("a",)), der("c", ("b",)), rec("ok")])


def test_hard_block_propagates_three_levels():
    a = rec("a", status=PITStatus.TIME_EXTINCT)
    assert hard_blocked([a, der("b", ("a",)), der("c", ("b",)), rec("free")]) == {"a", "b", "c"}


def test_derived_requires_derived_time_control():
    with pytest.raises(FeatureContractError, match="DERIVED"):
        validate_lineage([rec("a"), rec("b", derived_from=("a",))])
    with pytest.raises(FeatureContractError, match="DERIVED"):
        validate_lineage([rec("a"), der("b", ())])


def test_source_unknown_table_or_column_raises():
    for bad in ("nope_table.x", "static_0.nope_column", "static_0", ".x", "static_0."):
        with pytest.raises(FeatureContractError):
            validate_lineage([rec("a", source=(bad,))])


def test_wildcard_matches_exact_table_only():
    assert blocked_source("tax_registry_c_1.pmtamount_36A")
    assert not blocked_source("tax_registry_c_10.x") and not blocked_source("tax_registry_a_1.amount_4527230A")
    assert blocked_source("static_0.numrejects9m_859L") and not blocked_source("static_0.numrejects9m_8590L")


def test_alias_by_source_is_blocked():
    assert hard_blocked([rec("mystery_alias", source=("static_0.applications30d_658L",))]) == {"mystery_alias"}


# ------------------------------------------------------------------------------------------ source wildcard (R2-02)
def test_source_wildcard_rejected():
    with pytest.raises(FeatureContractError, match="wildcard"):
        validate_lineage([rec("a", source=("static_0.*",))])


def test_source_wildcard_alias_cannot_bypass():
    alias = rec("alias_of_applications30d", source=("static_0.*",), status=PITStatus.UNVERIFIED)
    with pytest.raises(FeatureContractError):
        hard_blocked([alias])
    with pytest.raises(FeatureContractError):
        strict_features([alias])


@pytest.mark.parametrize("bad", ["static_0.applications*", "static_0.?", "static_0.[a]", "static_0.applications30d_658L extra"])
def test_source_glob_characters_rejected(bad):
    with pytest.raises(FeatureContractError):
        validate_lineage([rec("a", source=(bad,))])


def test_blocked_sources_entries_validated(monkeypatch):
    for bad in (("nope_table.*",), ("static_0.nonexistent_col",)):
        monkeypatch.setattr(fc, "BLOCKED_SOURCES", bad)
        with pytest.raises(FeatureContractError, match="BLOCKED_SOURCES"):
            validate_lineage([rec("a")])


def test_hard_block_propagates_multi_level_from_source_alias():
    a = rec("a", source=("static_0.applications30d_658L",))
    assert hard_blocked([a, der("b", ("a",)), der("c", ("b",))]) == {"a", "b", "c"}


def test_hard_block_propagates_multi_level_from_wildcard_blocked_table():
    a = rec("a", source=("tax_registry_c_1.pmtamount_36A",), time_control=EXC)
    assert hard_blocked([a, der("b", ("a",)), der("c", ("b",))]) == {"a", "b", "c"}


# -------------------------------------------------------------------------------------------- Strict (R01, D-4)
def test_snapshot_with_valid_event_date_but_no_nature_evidence_not_strict():
    c = [rec("s", time_control=EXC, source=("applprev_1.currdebt_94A",))]
    assert strict_features(c) == () and risk_label("s", c) == "NOT_PIT_CERTIFIED"


def test_snapshot_value_with_event_date_not_strict():
    c = [rec("s", time_control=EXC, value_nature=ValueNature.SNAPSHOT_VALUE, nature_evidence=COUNT_EV)]
    assert not is_strict_eligible("s", c)


def test_empty_caution_alone_not_sufficient():
    assert strict_features([rec("s", time_control=EXC, caution=())]) == ()


def test_unverified_event_count_with_code_evidence_is_strict():
    c = [rec("s", time_control=EXC, value_nature=ValueNature.EVENT_COUNT, nature_evidence=COUNT_EV, status=PITStatus.UNVERIFIED)]
    assert strict_features(c) == ("s",) and risk_label("s", c) == "STRUCTURAL_PIT_ONLY"


def test_caution_blocks_strict():
    c = [rec("s", time_control=EXC, value_nature=ValueNature.EVENT_COUNT, nature_evidence=COUNT_EV, caution=("SUSPECTED",))]
    assert strict_features(c) == ()


def test_available_by_semantics_not_strict():
    c = [rec("s", time_control=EXC, value_nature=ValueNature.STATIC_DECLARED_AT_T0, nature_evidence="audit:R-P0-02",
             status=PITStatus.AVAILABLE_BY_SEMANTICS)]
    assert strict_features(c) == ()
    c = [rec("t", time_control=EXC, value_nature=ValueNature.EVENT_COUNT, nature_evidence=COUNT_EV, status=PITStatus.AVAILABLE_BY_SEMANTICS)]
    assert strict_features(c) == ()


def test_r1_only_evidence_rejected():
    for bad in ("registry:R1", "audit:R1", "audit:X0", "code:file:notanumber", ""):
        with pytest.raises(FeatureContractError):
            validate_lineage([rec("s", evidence=bad)])
        with pytest.raises(FeatureContractError):
            validate_lineage([rec("s", value_nature=ValueNature.EVENT_COUNT, nature_evidence=bad)])
    with pytest.raises(FeatureContractError, match="needs code evidence"):
        validate_lineage([rec("s", value_nature=ValueNature.EVENT_COUNT, nature_evidence="audit:R-P0-02")])
    with pytest.raises(FeatureContractError, match="empty nature_evidence"):
        validate_lineage([rec("s", nature_evidence=COUNT_EV)])


def test_risk_label_equals_strict_predicate():
    eligible = set(strict_features())
    for c in CONTRACT:
        assert (risk_label(c.name) == "STRUCTURAL_PIT_ONLY") == (c.name in eligible) == is_strict_eligible(c.name)


def test_strict_is_subset_and_reported():
    s = strict_features()
    assert set(s) <= set(fc.PROFILES["REMEDIATED_126"]) and not set(s) & fc.HARD_BLOCKED
    assert set(s) == {"has_d01_applprev_records", "d01_applprev_record_count", fc.RECON}
    for c in CONTRACT:
        if c.name in s:
            assert not c.caution and c.time_control in fc.STRICT_TIME_CONTROLS and c.status is not PITStatus.AVAILABLE_BY_SEMANTICS
