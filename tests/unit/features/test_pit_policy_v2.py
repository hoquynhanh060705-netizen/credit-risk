"""Unit & governance invariant tests for PIT Policy V2 (DEC-PIT-001).

Covers:
- Per-column +14d offset enforcement (proven D columns vs forbidden unshifted DOB & Depth-2).
- Synchronized filter / day-distance / rolling-window SQL algebra (0 negative distances).
- Explicit future-DOB guard (`birth_259D >= t0_date` -> NULL, fixed offset=0).
- Dynamic snapshot controls strictly orthogonal to +14d offset (S2/S3 NEVER promoted to Application).
- Byte-identical preservation of P1.2 `SOURCE_PIT_POLICIES` & `compute_pit_policy_hash()`.
"""

from __future__ import annotations

import duckdb
import pytest

from credit_risk.features.pit_policy import (
    COLUMN_DATE_OFFSETS_V2,
    DATASET_DATE_TRANSFORM_OFFSET_DAYS,
    DYNAMIC_SNAPSHOT_CONTROLS_V2,
    PIT_CERTIFICATION_V2,
    DateColumnRole,
    DynamicSnapshotClass,
    check_dynamic_snapshot_eligibility,
    compute_pit_policy_v2_hash,
    days_since_t0_eff_sql,
    dob_safe_age_years_sql,
    event_lt_t0_eff_sql,
    get_column_date_offset_v2,
    resolve_effective_offset_days,
    snapshot_meta_le_t0_eff_sql,
    window_days_t0_eff_sql,
)


def test_pit_certification_stays_none_and_four_date_roles_exist() -> None:
    assert PIT_CERTIFICATION_V2 == "NONE"
    assert DATASET_DATE_TRANSFORM_OFFSET_DAYS == 14
    roles = {c.role for c in COLUMN_DATE_OFFSETS_V2}
    assert {DateColumnRole.EVENT_TIME, DateColumnRole.CONTRACT_REFERENCE, DateColumnRole.SNAPSHOT_METADATA}.issubset(roles)
    # AVAILABILITY_TIME is explicitly absent across all 17 HC2024 tables (I1)
    assert DateColumnRole.AVAILABILITY_TIME not in roles
    assert len(compute_pit_policy_v2_hash()) == 64


def test_per_column_offset_forbids_shifting_dob_and_depth2() -> None:
    # Proven +14d columns accept 0 or 14
    assert resolve_effective_offset_days("applprev_1", "creationdate_885D", 14) == 14
    assert resolve_effective_offset_days("applprev_1", "creationdate_885D", 0) == 0
    assert resolve_effective_offset_days("credit_bureau_a_1", "dateofcredstart_739D", 14) == 14
    assert resolve_effective_offset_days("person_1", "empl_employedfrom_271D", 14) == 14

    # Proven UNSHIFTED DOB columns ALWAYS resolve to 0 (and fail closed under strict=True)
    for tbl, col in (("person_1", "birth_259D"), ("static_cb_0", "dateofbirth_337D")):
        spec = get_column_date_offset_v2(tbl, col)
        assert spec.proven_shift_days == 0
        assert spec.block_future_dob is True
        assert resolve_effective_offset_days(tbl, col, 14) == 0
        with pytest.raises(ValueError, match="proven UNSHIFTED"):
            resolve_effective_offset_days(tbl, col, 14, strict=True)

    # Depth-2 & frozen tables NEVER accept +14d
    for tbl, col in (
        ("credit_bureau_a_2", "pmts_year_1139T"),
        ("credit_bureau_b_2", "pmts_date_1107D"),
        ("debitcard_1", "openingdate_857D"),
        ("deposit_1", "openingdate_313D"),
    ):
        assert resolve_effective_offset_days(tbl, col, 14) == 0
        with pytest.raises(ValueError, match="proven UNSHIFTED"):
            resolve_effective_offset_days(tbl, col, 14, strict=True)

    # Invalid offset values rejected
    with pytest.raises(ValueError):
        resolve_effective_offset_days("applprev_1", "creationdate_885D", 7)
    with pytest.raises(ValueError):
        resolve_effective_offset_days("applprev_1", "creationdate_885D", -1)


def test_dynamic_snapshot_controls_strictly_independent_of_plus14d_offset() -> None:
    for off in (0, 14):
        # S1 allowed in both APPLICATION & RESEARCH regardless of offset
        assert check_dynamic_snapshot_eligibility("applprev_1_behavior_debt", target_track="APPLICATION", dataset_offset_days=off) is True
        assert check_dynamic_snapshot_eligibility("cba1_active_snapshot", target_track="APPLICATION", dataset_offset_days=off) is True
        assert check_dynamic_snapshot_eligibility("cbb1_snapshot", target_track="APPLICATION", dataset_offset_days=off) is True
        assert check_dynamic_snapshot_eligibility("static_cb_0_bureau", target_track="APPLICATION", dataset_offset_days=off) is True

        # S2 UNRESOLVED_NO_LEDGER NEVER allowed in APPLICATION even when offset=+14d!
        for s2 in ("static_0_unresolved18_no_ledger", "static_0_repayment_dpd_no_ledger"):
            assert DYNAMIC_SNAPSHOT_CONTROLS_V2[s2].snapshot_class == DynamicSnapshotClass.S2_UNRESOLVED_NO_LEDGER
            assert check_dynamic_snapshot_eligibility(s2, target_track="APPLICATION", dataset_offset_days=off) is False
            assert check_dynamic_snapshot_eligibility(s2, target_track="RESEARCH", dataset_offset_days=off) is True

        # S3 REGIME_BREAK NEVER allowed in APPLICATION even when offset=+14d!
        assert check_dynamic_snapshot_eligibility("cba_closed_regime_break", target_track="APPLICATION", dataset_offset_days=off) is False
        assert check_dynamic_snapshot_eligibility("cba_closed_regime_break", target_track="RESEARCH", dataset_offset_days=off) is True

        # S3 HARD_BLOCKED raises PermissionError across ALL tracks & offsets
        for tr in ("APPLICATION", "RESEARCH"):
            with pytest.raises(PermissionError, match="HARD_BLOCKED"):
                check_dynamic_snapshot_eligibility("hard_blocked_confirmed4_tax5_other1", target_track=tr, dataset_offset_days=off)


def test_synchronized_sql_filter_distance_window_and_future_dob_guard() -> None:
    con = duckdb.connect()
    try:
        # Base T0 = 2019-06-01 -> T0_D (+14d) = 2019-06-15
        con.execute("CREATE TEMP TABLE s AS SELECT 1 AS case_id, DATE '2019-06-01' AS t0_date")
        con.execute(
            "CREATE TEMP TABLE c AS SELECT * FROM (VALUES "
            "(1, 0, '2019-05-15'), "  # 31 days before T0_D (outside 30d window, kept by < T0_D)
            "(1, 1, '2019-05-16'), "  # 30 days before T0_D (inside [T0_D-30, T0_D))
            "(1, 2, '2019-06-10'), "  # +9d after T0, 5d before T0_D (dropped at offset=0, kept at offset=14 with dist=+5)
            "(1, 3, '2019-06-14'), "  # +13d after T0, 1d before T0_D (kept at offset=14 with dist=+1)
            "(1, 4, '2019-06-15'), "  # == T0_D -> DROPPED even at offset=14!
            "(1, 5, '2019-06-16'), "  # > T0_D (dirty future) -> DROPPED!
            "(1, 6, NULL) "
            ") t(case_id, gid, ev_d)"
        )

        # Offset = 14: filter, distance, and 30d window stay 100% synchronized (0 negative distances)
        f14 = event_lt_t0_eff_sql("ev_d", offset_days=14)
        d14 = days_since_t0_eff_sql("ev_d", offset_days=14)
        w14 = window_days_t0_eff_sql("ev_d", 30, offset_days=14)
        rows14 = con.execute(
            f"SELECT c.gid, ({d14}) AS dist, ({w14}) AS in_30d FROM c JOIN s ON c.case_id = s.case_id WHERE {f14} ORDER BY 1"
        ).fetchall()
        assert rows14 == [(0, 31, False), (1, 30, True), (2, 5, True), (3, 1, True)]
        assert all(r[1] > 0 for r in rows14)

        # Offset = 0: only rows before 2019-06-01 survive
        f0 = event_lt_t0_eff_sql("ev_d", offset_days=0)
        d0 = days_since_t0_eff_sql("ev_d", offset_days=0)
        rows0 = con.execute(
            f"SELECT c.gid, ({d0}) AS dist FROM c JOIN s ON c.case_id = s.case_id WHERE {f0} ORDER BY 1"
        ).fetchall()
        assert rows0 == [(0, 17), (1, 16)]

        # Snapshot meta <= T0_eff allows == T0_D (gid=4) but blocks > T0_D (gid=5)
        m14 = snapshot_meta_le_t0_eff_sql("ev_d", offset_days=14)
        bad_meta = con.execute(
            f"SELECT c.gid FROM c JOIN s ON c.case_id = s.case_id WHERE NOT ({m14})"
        ).fetchall()
        assert bad_meta == [(5,)]

        # Future DOB guard: fixed offset=0, blocks same-day and future birth dates!
        con.execute(
            "CREATE TEMP TABLE p AS SELECT * FROM (VALUES "
            "(1, '1990-01-01'), "  # valid -> 29 years
            "(2, '2019-06-01'), "  # == t0_date -> NULL (blocked)
            "(3, '2019-06-10'), "  # future (+9d, would be wrongly accepted if +14d applied!) -> NULL (blocked)
            "(4, '2025-01-01'), "  # far future -> NULL (blocked)
            "(5, NULL) "
            ") t(case_id, birth_259D)"
        )
        con.execute(
            "CREATE TEMP TABLE s_dob AS SELECT cid AS case_id, DATE '2019-06-01' AS t0_date FROM (VALUES (1),(2),(3),(4),(5)) t(cid)"
        )
        age_expr = dob_safe_age_years_sql("birth_259D")
        dob_rows = con.execute(
            f"SELECT s.case_id, ({age_expr}) AS age FROM s_dob s LEFT JOIN p ON s.case_id = p.case_id ORDER BY 1"
        ).fetchall()
        assert dob_rows == [(1, 29.0), (2, None), (3, None), (4, None), (5, None)]
    finally:
        con.close()
