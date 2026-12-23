"""Column-level PIT contract for the Gold `pit1` release (PLAN SPEC-GOLD-PIT1-V1 V3, §2.2-2.4).

Single authority for: per-column PIT status, lineage, hard-block, profiles, Strict eligibility and the risk label.
Nothing here proves PIT safety (no availability timestamp exists: limits I1-I7). The legacy lists in
`v5_pit_remediation` / `v5_sr11_7_clean` / `api.service` stay frozen history; tests keep them in sync with this contract.
PIT Registry R1 / X0 (PENDING_REVIEW) may only *lower* a column (`caution`); they are never accepted evidence.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Mapping, Sequence

RECON = "pit_applprev_applications_30d"


class FeatureContractError(ValueError):
    """The contract, a lineage edge, a source, an evidence token or a profile request is invalid (fail-closed)."""


class TimeControl(str, Enum):
    EVENT_LT_T0_NULL_EXCLUDED = "EVENT_LT_T0_NULL_EXCLUDED"
    EVENT_LT_T0_NULL_KEPT = "EVENT_LT_T0_NULL_KEPT"
    NO_TIME_ANCHOR = "NO_TIME_ANCHOR"
    RECONSTRUCTED_LT_T0 = "RECONSTRUCTED_LT_T0"
    DERIVED = "DERIVED"


class ValueNature(str, Enum):
    EVENT_COUNT = "EVENT_COUNT"
    EVENT_TERM_AT_EVENT = "EVENT_TERM_AT_EVENT"
    STATIC_DECLARED_AT_T0 = "STATIC_DECLARED_AT_T0"
    SNAPSHOT_VALUE = "SNAPSHOT_VALUE"
    UNKNOWN = "UNKNOWN"


class PITStatus(str, Enum):
    CONFIRMED_LEAK = "CONFIRMED_LEAK"
    TIME_EXTINCT = "TIME_EXTINCT"
    AVAILABLE_BY_SEMANTICS = "AVAILABLE_BY_SEMANTICS"
    RECONSTRUCTED_EVENT_LT_T0 = "RECONSTRUCTED_EVENT_LT_T0"
    UNVERIFIED = "UNVERIFIED"


CAUTIONS = frozenset({"SUSPECTED", "UNTESTED", "SNAPSHOT_AFTER_T0_OBSERVED", "SNAPSHOT_UNKNOWN", "NULL_DATE_KEPT",
                      "AVAILABILITY_UNKNOWN", "R_P0_02_UNRESOLVED"})
ACCEPTED_AUDITS = frozenset({"R-P0-02", "R-P0-01", "TASK-02C"})  # R1 / X0 / X0.1 are PENDING_REVIEW: never accepted
BLOCKED_SOURCES = ("static_0.applications30d_658L", "static_0.numrejects9m_859L", "static_0.lastrejectcredamount_222A", "tax_registry_c_1.*")
STRICT_TIME_CONTROLS = frozenset({TimeControl.EVENT_LT_T0_NULL_EXCLUDED, TimeControl.RECONSTRUCTED_LT_T0})
STRICT_NATURES = frozenset({ValueNature.EVENT_COUNT, ValueNature.EVENT_TERM_AT_EVENT})
TRAINABLE_PROFILES = ("CONTROL_C125", "REMEDIATED_126", "CONSERVATIVE_108")

_CODE_RE = re.compile(r"^code:([A-Za-z0-9_./\-]+):(\d+)$")
_SOURCE_BAD_CHARS = re.compile(r"[*?\[\]\s]")


@dataclass(frozen=True)
class FeatureContract:
    name: str
    group: str
    source: tuple[str, ...] = ()           # "<silver table>.<column>", no wildcard
    derived_from: tuple[str, ...] = ()     # Gold column names
    time_control: TimeControl = TimeControl.NO_TIME_ANCHOR
    value_nature: ValueNature = ValueNature.UNKNOWN
    nature_evidence: str = ""              # "" when UNKNOWN
    status: PITStatus = PITStatus.UNVERIFIED
    caution: tuple[str, ...] = ()
    evidence: str = ""                     # "code:<file>:<line>" or "audit:<id>" for time_control / status


# ------------------------------------------------------------------------------------------------ validation
def _silver_schemas() -> Mapping[str, Mapping[str, str]]:
    from credit_risk.silver.contracts import _CANONICAL_SCHEMAS
    return _CANONICAL_SCHEMAS


def _split_source(source: str) -> tuple[str, str]:
    table, dot, column = source.partition(".")
    if not dot or not table or not column:
        raise FeatureContractError(f"source {source!r} must be '<table>.<column>'")
    return table, column


def _check_token(token: str, what: str, name: str) -> str:
    """Return 'code' or 'audit'; anything else (including R1/X0 registry references) is rejected."""
    m = _CODE_RE.match(token)
    if m:
        return "code"
    if token.startswith("audit:") and token[len("audit:"):] in ACCEPTED_AUDITS:
        return "audit"
    raise FeatureContractError(f"{name}: {what} {token!r} is not accepted evidence (code:<file>:<line> or audit:{sorted(ACCEPTED_AUDITS)})")


def blocked_source(source: str) -> bool:
    """One-way match: a concrete column source against BLOCKED_SOURCES; `<table>.*` matches the exact table name only."""
    table, column = _split_source(source)
    for entry in BLOCKED_SOURCES:
        b_table, b_col = _split_source(entry)
        if table == b_table and (b_col == "*" or column == b_col):
            return True
    return False


def _topological_order(contract: Sequence[FeatureContract]) -> list[str]:
    """Kahn's algorithm; raises with the nodes left over when the graph has a cycle."""
    indeg = {c.name: len(set(c.derived_from)) for c in contract}
    children: dict[str, list[str]] = {c.name: [] for c in contract}
    for c in contract:
        for d in set(c.derived_from):
            children[d].append(c.name)
    ready = [n for n, k in indeg.items() if k == 0]
    order: list[str] = []
    while ready:
        n = ready.pop()
        order.append(n)
        for ch in children[n]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                ready.append(ch)
    if len(order) != len(contract):
        raise FeatureContractError(f"lineage cycle among: {sorted(set(indeg) - set(order))}")
    return order


def validate_lineage(contract: Sequence[FeatureContract], schemas: Mapping[str, Mapping[str, str]] | None = None) -> list[str]:
    """Validate the whole graph before anything is derived from it; returns the topological order of column names."""
    schemas = _silver_schemas() if schemas is None else schemas
    names = [c.name for c in contract]
    if len(set(names)) != len(names):
        raise FeatureContractError(f"duplicate column names: {sorted({n for n in names if names.count(n) > 1})}")
    known = set(names)
    for entry in BLOCKED_SOURCES:  # the only place a wildcard is allowed
        table, column = _split_source(entry)
        if table not in schemas or (column != "*" and column not in schemas[table]):
            raise FeatureContractError(f"BLOCKED_SOURCES entry {entry!r} is not in the Silver schema")
    for c in contract:
        for d in c.derived_from:
            if d == c.name:
                raise FeatureContractError(f"{c.name}: derives from itself")
            if d not in known:
                raise FeatureContractError(f"{c.name}: derived_from {d!r} is not a contract column")
        if (c.time_control is TimeControl.DERIVED) != bool(c.derived_from):
            raise FeatureContractError(f"{c.name}: time_control DERIVED if and only if derived_from is set")
        for s in c.source:
            if _SOURCE_BAD_CHARS.search(s):
                raise FeatureContractError(f"{c.name}: wildcard or glob character in source {s!r} (sources must be exact columns)")
            table, column = _split_source(s)
            if table not in schemas or column not in schemas[table]:
                raise FeatureContractError(f"{c.name}: source {s!r} is not in the Silver schema")
        for k in c.caution:
            if k not in CAUTIONS:
                raise FeatureContractError(f"{c.name}: unknown caution {k!r}")
        _check_token(c.evidence, "evidence", c.name)
        if c.value_nature is ValueNature.UNKNOWN:
            if c.nature_evidence:
                raise FeatureContractError(f"{c.name}: UNKNOWN value_nature must have empty nature_evidence")
        else:
            kind = _check_token(c.nature_evidence, "nature_evidence", c.name)
            need = {ValueNature.EVENT_COUNT: "code", ValueNature.EVENT_TERM_AT_EVENT: "audit", ValueNature.STATIC_DECLARED_AT_T0: "audit"}.get(c.value_nature)
            if need and kind != need:
                raise FeatureContractError(f"{c.name}: {c.value_nature.value} needs {need} evidence, got {kind}")
    return _topological_order(contract)


# ---------------------------------------------------------------------------------- hard block and Strict
def hard_blocked(contract: Sequence[FeatureContract]) -> frozenset[str]:
    """blocked(c) = CONFIRMED_LEAK / TIME_EXTINCT status, or a blocked source, or any blocked dependency (all levels)."""
    order = validate_lineage(contract)
    by_name = {c.name: c for c in contract}
    blocked: set[str] = set()
    for n in order:
        c = by_name[n]
        if (c.status in (PITStatus.CONFIRMED_LEAK, PITStatus.TIME_EXTINCT) or any(blocked_source(s) for s in c.source)
                or any(d in blocked for d in c.derived_from)):
            blocked.add(n)
    return frozenset(blocked)


def _eligible_set(contract: Sequence[FeatureContract]) -> frozenset[str]:
    blocked = hard_blocked(contract)
    out: set[str] = set()
    for n in validate_lineage(contract):
        c = next(x for x in contract if x.name == n)
        if (n not in blocked and c.time_control in STRICT_TIME_CONTROLS and c.value_nature in STRICT_NATURES
                and c.nature_evidence and c.status is not PITStatus.AVAILABLE_BY_SEMANTICS and not c.caution
                and all(d in out for d in c.derived_from)):
            out.add(n)
    return frozenset(out)


def is_strict_eligible(name: str, contract: Sequence[FeatureContract] | None = None) -> bool:
    return name in _eligible_set(CONTRACT if contract is None else contract)


def strict_features(contract: Sequence[FeatureContract] | None = None) -> tuple[str, ...]:
    contract = CONTRACT if contract is None else contract
    ok = _eligible_set(contract)
    return tuple(c.name for c in contract if c.name in ok)


def risk_label(name: str, contract: Sequence[FeatureContract] | None = None) -> str:
    return "STRUCTURAL_PIT_ONLY" if is_strict_eligible(name, contract) else "NOT_PIT_CERTIFIED"


# ---------------------------------------------------------------------------------------- the contract data
_W1, _W2, _W3, _W4 = (f"src/credit_risk/gold/feature_wave{i}.py" for i in range(1, 5))
_COUNT_EV = "code:src/credit_risk/gold/aggregator.py:106"          # COUNT(*) AS _child_record_count
_RECON_COUNT_EV = "code:src/credit_risk/models/v5_pit_remediation.py:207"  # count(*) AS n over creationdate_885D in [T0-30, T0)
_R_P0_02, _R_P0_01 = "audit:R-P0-02", "audit:R-P0-01"
_NULL_KEPT = ("NULL_DATE_KEPT",)
_UNRES = ("R_P0_02_UNRESOLVED",)
_EXC, _KEPT, _NOANC, _DER = (TimeControl.EVENT_LT_T0_NULL_EXCLUDED, TimeControl.EVENT_LT_T0_NULL_KEPT,
                             TimeControl.NO_TIME_ANCHOR, TimeControl.DERIVED)
_UNV, _CONF, _AVAIL, _EXT = PITStatus.UNVERIFIED, PITStatus.CONFIRMED_LEAK, PITStatus.AVAILABLE_BY_SEMANTICS, PITStatus.TIME_EXTINCT


def _code(path: str, line: int) -> str:
    return f"code:{path}:{line}"


def _d01() -> list[FeatureContract]:
    pit = "applprev_1.creationdate_885D"
    out = [FeatureContract(n, "d01_applprev", (pit,), (), _EXC, ValueNature.EVENT_COUNT, _COUNT_EV, _UNV, (), _code(_W1, 43))
           for n in ("has_d01_applprev_records", "d01_applprev_record_count")]
    for col, line, caution in (("annuity_853A", 36, ()), ("credamount_590A", 37, ()), ("currdebt_94A", 38, ("SUSPECTED",)),
                               ("actualdpd_943P", 39, ("UNTESTED",))):
        for suffix in ("nonnull_count", "sum", "avg", "min", "max"):
            out.append(FeatureContract(f"d01_applprev_{col}_{suffix}", "d01_applprev", (f"applprev_1.{col}", pit), (), _EXC,
                                       caution=caution, evidence=_code(_W1, line)))
    return out


def _rows(group: str, path: str, lines: Mapping[str, int], spec: Sequence[tuple], time_control: TimeControl,
          caution: tuple[str, ...] = (), audit: Mapping[str, tuple[str, PITStatus, tuple[str, ...]]] | None = None) -> list[FeatureContract]:
    """spec rows: (gold name, (sources...), (derived_from...)). `audit` overrides evidence/status/caution (R-P0-02 / R-P0-01 columns)."""
    audit = audit or {}
    out = []
    for name, sources, derived in spec:
        if name in audit:
            evidence, status, extra = audit[name]
            out.append(FeatureContract(name, group, sources, derived, _DER if derived else time_control, status=status,
                                       caution=extra, evidence=evidence))
        else:
            out.append(FeatureContract(name, group, sources, derived, _DER if derived else time_control, caution=caution,
                                       evidence=_code(path, lines[name])))
    return out


def _tbl(table: str, *cols: str) -> tuple[str, ...]:
    return tuple(f"{table}.{c}" for c in cols)


def _build() -> tuple[FeatureContract, ...]:
    rows: list[FeatureContract] = _d01()
    scb, s0, p1 = "static_cb_0", "static_0", "person_1"
    # ---- d02 (static_0 debt columns are R-P0-02 UNRESOLVED; static_cb_0 columns carry the snapshot caution)
    rows += _rows("d02_bureau_summary", _W2, {"has_d02_bureau_records": 208, "bureau_total_queries": 212, "bureau_queries_past_30d": 213,
                                              "bureau_risk_score": 214}, [
        ("has_d02_bureau_records", _tbl(scb, "case_id"), ()), ("bureau_total_debt", _tbl(s0, "totaldebt_9A"), ()),
        ("bureau_current_debt", _tbl(s0, "currdebt_22A"), ()), ("bureau_active_credits_count", _tbl(s0, "numactivecreds_622L"), ()),
        ("bureau_total_queries", _tbl(scb, "numberofqueries_373L"), ()), ("bureau_queries_past_30d", _tbl(scb, "days30_165L"), ()),
        ("bureau_risk_score", _tbl(scb, "riskassesment_940T"), ())], _NOANC, ("SNAPSHOT_AFTER_T0_OBSERVED",),
        {n: (_R_P0_02, _UNV, _UNRES) for n in ("bureau_total_debt", "bureau_current_debt", "bureau_active_credits_count")})
    # ---- d03
    rows += _rows("d03_profile", _W2, {"has_d03_person_records": 129, "applicant_age": 130, "gender": 131, "education_level": 132,
                                       "marital_status": 133, "housing_type": 135, "income_source_type": 136, "main_monthly_income": 137,
                                       "employment_length": 138}, [
        ("has_d03_person_records", _tbl(p1, "case_id"), ()), ("applicant_age", _tbl(p1, "birth_259D"), ()),
        ("gender", _tbl(p1, "gender_992L"), ()), ("education_level", _tbl(p1, "education_927M"), ()),
        ("marital_status", _tbl(p1, "familystate_447L", "maritalst_703L"), ()),
        ("num_dependents", _tbl(s0, "lastdependentsnum_448L") + _tbl(p1, "childnum_185L"), ()),
        ("housing_type", _tbl(p1, "housetype_905L", "housingtype_772L"), ()), ("income_source_type", _tbl(p1, "incometype_1044T"), ()),
        ("main_monthly_income", _tbl(p1, "mainoccupationinc_384A"), ()), ("employment_length", _tbl(p1, "empl_employedtotal_800L"), ()),
        ("requested_credit_amount", _tbl(s0, "credamount_770A"), ()), ("requested_annuity", _tbl(s0, "annuity_780A"), ()),
        ("applications_past_30d", _tbl(s0, "applications30d_658L"), ()),
        ("debt_service_ratio", (), ("requested_annuity", "main_monthly_income")),
        ("credit_to_income_ratio", (), ("requested_credit_amount", "main_monthly_income"))], _NOANC, ("AVAILABILITY_UNKNOWN",),
        {"num_dependents": (_R_P0_02, _UNV, _UNRES), "applications_past_30d": (_R_P0_02, _CONF, ()),
         **{n: (_R_P0_02, _AVAIL, ()) for n in ("requested_credit_amount", "requested_annuity", "debt_service_ratio", "credit_to_income_ratio")}})
    # ---- d04 (credit_bureau_b_1; NULL contract date kept by the SQL filter)
    cb, cbd = "credit_bureau_b_1", "credit_bureau_b_1.contractdate_551D"
    d04 = [("has_credit_bureau_b", 138, ()), ("cbb_record_count", 110, ()), ("cbb_active_credit_amount_max", 111, ("amount_1115A",)),
           ("cbb_active_limit_observed_count", 112, ("credlmt_1052A",)), ("cbb_active_credit_limit_max", 113, ("credlmt_1052A",)),
           ("cbb_closed_credit_limit_max", 114, ("credlmt_228A",)), ("cbb_outstanding_debt_max", 115, ("debtvalue_227A",)),
           ("cbb_unpaid_debt_max", 116, ("debtpastduevalue_732A",)), ("cbb_active_residual_amount_max", 117, ("residualamount_3940956A",)),
           ("cbb_active_guaranteed_residual_max", 118, ("residualamount_127A",)), ("cbb_active_instalment_mean", 119, ("instlamount_892A",)),
           ("cbb_active_instalment_max", 120, ("instlamount_892A",)), ("cbb_closed_secured_instalment_mean", 121, ("installmentamount_644A",)),
           ("cbb_active_secured_total_amount_max", 122, ("totalamount_503A",)), ("cbb_closed_secured_total_amount_max", 123, ("totalamount_881A",)),
           ("cbb_active_overdue_amount_max", 124, ("overdueamountmax_950A",)), ("cbb_reported_credit_quantity_max", 125, ("credquantity_1099L",)),
           ("cbb_reported_closed_credit_quantity_max", 126, ("credquantity_984L",)), ("cbb_contract_status_distinct_count", 127, ("contractst_516M",)),
           ("cbb_active_credit_purpose_distinct_count", 128, ("purposeofcred_722M",))]
    rows += _rows("d04_bureau_b", _W3, {n: ln for n, ln, _ in d04}, [(n, (_tbl(cb, *c) if c else ()) + (cbd,), ()) for n, _, c in d04], _KEPT, _NULL_KEPT)
    # ---- d05 (credit_bureau_a_1; slot-level filter keeps NULL dates; balances are snapshot-after-T0 observed)
    ca = "credit_bureau_a_1"
    dates = _tbl(ca, "dateofcredstart_739D", "dateofcredstart_181D", "dateofrealrepmt_138D")
    d05 = [("has_credit_bureau_a", 259, ()), ("cba_record_count", 236, ()), ("cba_active_limit_observed_count", 237, ("credlmt_935A",)),
           ("cba_closed_limit_observed_count", 238, ("credlmt_230A",)), ("cba_active_credit_limit_max", 239, ("credlmt_935A",)),
           ("cba_closed_credit_limit_max", 240, ("credlmt_230A",)), ("cba_active_total_amount_max", 241, ("totalamount_996A",)),
           ("cba_closed_total_amount_max", 242, ("totalamount_6A",)), ("cba_active_outstanding_max", 243, ("totaloutstanddebtvalue_39A",)),
           ("cba_closed_outstanding_max", 244, ("totaloutstanddebtvalue_668A",)), ("cba_active_overdue_max", 245, ("totaldebtoverduevalue_178A",)),
           ("cba_closed_overdue_max", 246, ("totaldebtoverduevalue_718A",)), ("cba_active_monthly_instalment_mean", 247, ("monthlyinstlamount_332A",)),
           ("cba_active_monthly_instalment_max", 248, ("monthlyinstlamount_332A",)), ("cba_closed_monthly_instalment_mean", 249, ("monthlyinstlamount_674A",)),
           ("cba_contract_status_distinct_count", 250, ("contractst_545M",)), ("cba_closed_status_distinct_count", 251, ("contractst_964M",)),
           ("cba_active_credit_purpose_distinct_count", 252, ("purposeofcred_426M",)), ("cba_closed_credit_purpose_distinct_count", 253, ("purposeofcred_874M",))]
    rows += _rows("d05_bureau_a", _W3, {n: ln for n, ln, _ in d05}, [(n, _tbl(ca, *c) + dates, ()) for n, _, c in d05], _KEPT,
                  ("NULL_DATE_KEPT", "SNAPSHOT_AFTER_T0_OBSERVED"))
    # ---- d06 (person_1 aggregates: no event clock)
    d06 = [("person_record_count", 355, "num_group1"), ("person_main_income_mean", 356, "mainoccupationinc_384A"),
           ("person_applicant_children_max", 357, "childnum_185L"), ("person_contact_role_nunique", 358, "role_1084L"),
           ("person_relationship_415_nunique", 359, "relationshiptoclient_415T"), ("person_education_nunique", 360, "education_927M"),
           ("person_reference_contact_observed_count", 361, "isreference_387L"), ("person_remitter_observed_count", 362, "remitter_829L"),
           ("person_main_income_missing_ratio", 363, "mainoccupationinc_384A")]
    rows += _rows("d06_person", _W3, {n: ln for n, ln, _ in d06}, [(n, _tbl(p1, c), ()) for n, _, c in d06], _NOANC, ("AVAILABILITY_UNKNOWN",))
    # ---- d07 (all 18 columns are classified by the R-P0-02 audit)
    d07 = [("static_card_type", "cardtype_51L", _AVAIL, ()), ("static_credit_type", "credtype_322L", _AVAIL, ()),
           ("static_application_process_type", "twobodfilling_608L", _AVAIL, ()), ("static_cross_sell_flag", "isbidproductrequest_292L", _AVAIL, ()),
           ("static_demographic_change_flag", "equalitydataagreement_891L", _UNV, _UNRES), ("static_employment_length_change_flag", "equalityempfrom_62L", _UNV, _UNRES),
           ("static_same_email_application_count", "applicationcnt_361L", _UNV, _UNRES), ("static_client_applications_30d", "applications30d_658L", _CONF, ()),
           ("static_same_phone_application_count", "applicationscnt_1086L", _UNV, _UNRES), ("static_same_employer_applications_30d", "applicationscnt_464L", _UNV, _UNRES),
           ("static_same_employer_applications_7d", "applicationscnt_629L", _UNV, _UNRES), ("static_same_mobile_application_count", "applicationscnt_867L", _UNV, _UNRES),
           ("static_home_phone_count", "homephncnt_628L", _UNV, _UNRES), ("static_same_mobile_person_count", "mobilephncnt_593L", _UNV, _UNRES),
           ("static_previous_rejected_credit_amount", "lastrejectcredamount_222A", _CONF, ()), ("static_previous_annuity_max", "maxannuity_159A", _UNV, _UNRES),
           ("static_rejected_applications_9m", "numrejects9m_859L", _CONF, ()), ("static_historical_principal_debt_max", "maxdebt4_972A", _UNV, _UNRES)]
    rows += _rows("d07_static_app", _W3, {}, [(n, _tbl(s0, c), ()) for n, c, _, _ in d07], _NOANC, (), {n: (_R_P0_02, st, ca_) for n, _, st, ca_ in d07})
    # ---- d08
    deb, dep, tax = "debitcard_1", "deposit_1", "tax_registry_c_1"
    d08 = [("has_debitcard", 169, _tbl(deb, "openingdate_857D")), ("debitcard_record_count", 170, _tbl(deb, "openingdate_857D")),
           ("debitcard_avg_balance_180d_mean", 171, _tbl(deb, "last180dayaveragebalance_704A", "openingdate_857D")),
           ("debitcard_avg_balance_180d_max", 172, _tbl(deb, "last180dayaveragebalance_704A", "openingdate_857D")),
           ("debitcard_turnover_30d_mean", 173, _tbl(deb, "last30dayturnover_651A", "openingdate_857D")),
           ("debitcard_turnover_30d_max", 174, _tbl(deb, "last30dayturnover_651A", "openingdate_857D")),
           ("debitcard_turnover_180d_mean", 175, _tbl(deb, "last180dayturnover_1134A", "openingdate_857D")),
           ("debitcard_turnover_180d_max", 176, _tbl(deb, "last180dayturnover_1134A", "openingdate_857D")),
           ("has_deposit", 177, _tbl(dep, "openingdate_313D")), ("deposit_record_count", 178, _tbl(dep, "openingdate_313D")),
           ("deposit_amount_sum", 179, _tbl(dep, "amount_416A", "openingdate_313D")), ("deposit_amount_max", 180, _tbl(dep, "amount_416A", "openingdate_313D"))]
    tax5 = [("has_tax_records", ("processingdate_168D",)), ("tax_record_count", ("processingdate_168D",)),
            ("tax_employer_pmt_mean", ("pmtamount_36A", "processingdate_168D")), ("tax_employer_pmt_max", ("pmtamount_36A", "processingdate_168D")),
            ("tax_employer_distinct_count", ("employername_160M", "processingdate_168D"))]
    rows += _rows("d08_cashflow_liquidity", _W4, {n: ln for n, ln, _ in d08}, [(n, s, ()) for n, _, s in d08], _KEPT, _NULL_KEPT)
    rows += [FeatureContract(n, "d08_cashflow_liquidity", _tbl(tax, *c), (), _EXC, status=_EXT, evidence=_R_P0_01) for n, c in tax5]
    # ---- d09 (ratios derived from other Gold columns)
    d09 = [("ratio_overdue_to_credit_limit", ("cba_active_overdue_max", "cba_active_credit_limit_max")),
           ("ratio_total_debt_to_annual_income", ("bureau_total_debt", "requested_credit_amount", "main_monthly_income")),
           ("ratio_annuity_to_monthly_income", ("requested_annuity", "main_monthly_income")),
           ("ratio_query_intensity_30d", ("bureau_queries_past_30d", "bureau_total_queries")),
           ("ratio_current_debt_to_total_debt", ("bureau_current_debt", "bureau_total_debt")),
           ("ratio_avg_balance_to_annuity", ("debitcard_avg_balance_180d_max", "requested_annuity")),
           ("ratio_balance_to_current_debt", ("debitcard_avg_balance_180d_max", "bureau_current_debt"))]
    d09_audit = {"ratio_total_debt_to_annual_income": (_R_P0_02, _UNV, _UNRES), "ratio_current_debt_to_total_debt": (_R_P0_02, _UNV, _UNRES),
                 "ratio_balance_to_current_debt": (_R_P0_02, _UNV, _UNRES), "ratio_annuity_to_monthly_income": (_R_P0_02, _AVAIL, ()),
                 "ratio_avg_balance_to_annuity": (_R_P0_02, _AVAIL, ())}
    rows += _rows("d09_financial_ratios", _W4, {"ratio_overdue_to_credit_limit": 247, "ratio_query_intensity_30d": 250},
                  [(n, (), d) for n, d in d09], _DER, ("SNAPSHOT_AFTER_T0_OBSERVED",), d09_audit)
    # ---- reconstructed predictor of TASK 02C (appended last, as in every profile)
    rows.append(FeatureContract(RECON, "d07_static_app", ("applprev_1.creationdate_885D",), (), TimeControl.RECONSTRUCTED_LT_T0,
                                ValueNature.EVENT_COUNT, _RECON_COUNT_EV, PITStatus.RECONSTRUCTED_EVENT_LT_T0, (), "audit:TASK-02C"))
    return tuple(rows)


CONTRACT: tuple[FeatureContract, ...] = _build()
validate_lineage(CONTRACT)  # a broken contract must not even import
V5_ORDER: tuple[str, ...] = tuple(c.name for c in CONTRACT if c.name != RECON)  # group order of the Gold release = V5 column order
HARD_BLOCKED: frozenset[str] = hard_blocked(CONTRACT)
CONFIRMED4 = frozenset(c.name for c in CONTRACT if c.status is PITStatus.CONFIRMED_LEAK)
TAX5 = frozenset(c.name for c in CONTRACT if c.status is PITStatus.TIME_EXTINCT)
UNRESOLVED18 = frozenset(c.name for c in CONTRACT if "R_P0_02_UNRESOLVED" in c.caution)
AVAILABLE10 = frozenset(c.name for c in CONTRACT if c.status is PITStatus.AVAILABLE_BY_SEMANTICS)


def _profiles() -> dict[str, tuple[str, ...]]:
    c125 = tuple(n for n in V5_ORDER if n not in HARD_BLOCKED)
    d126 = c125 + (RECON,)
    return {"CONTROL_C125": c125, "REMEDIATED_126": d126, "CONSERVATIVE_108": tuple(n for n in d126 if n not in UNRESOLVED18)}


PROFILES: dict[str, tuple[str, ...]] = _profiles()
PHYSICAL_COLUMNS: tuple[str, ...] = PROFILES["REMEDIATED_126"]  # every physical column of the pit1 release


def assert_profile_allowed(profile_id: str) -> tuple[str, ...]:
    """Columns of a trainable profile. ORIGINAL_134 (historical) and STRICT (list only) are refused, as is any unknown name."""
    if profile_id not in TRAINABLE_PROFILES:
        raise FeatureContractError(f"profile {profile_id!r} is not allowed (trainable: {TRAINABLE_PROFILES})")
    return PROFILES[profile_id]


def _sha(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def contract_sha256() -> str:
    return _sha([{k: (v.value if isinstance(v, Enum) else v) for k, v in asdict(c).items()} for c in CONTRACT])


def profile_sha256s() -> dict[str, dict[str, object]]:
    return {name: {"n_columns": len(cols), "sha256": _sha(list(cols))} for name, cols in PROFILES.items()}
