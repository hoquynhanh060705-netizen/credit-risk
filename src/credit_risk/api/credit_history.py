"""Per-case point-in-time credit history for the VALIDATION cases, served from an immutable in-memory CSR index.

The index is built offline (scripts/build_validation_credit_history_index.py): one row per record, keyed (case_id, source, num_group1), already
sorted per case in underwriting priority order. The cases file holds the full VALIDATION scaffold, so a case without any record is an empty
[start, start) range (200 + UNKNOWN), and only a case outside VALIDATION is unknown (404). The store is read-only after construction, so
lookups need no lock; one store per (file, mtime, size) is shared by every service instance of the process.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

INTERNAL, BUREAU_ACTIVE, BUREAU_CLOSED = "INTERNAL_APPL", "BUREAU_ACTIVE", "BUREAU_CLOSED"
MAX_RECORDS = 500  # largest VALIDATION case has 363 records; the guard only protects the response size
WINDOW_DAYS = 90
VELOCITY_THRESHOLD = 3
REJECTION_BURST_THRESHOLD = 2

SNAPSHOT_TIMING_NOTE_VI = (
    "Số dư, số tiền và số ngày quá hạn là ảnh chụp tại ngày cập nhật dữ liệu của nguồn (hợp đồng Bureau đang mở có thể cập nhật tới T0 + 14 ngày); "
    "không bảo đảm đúng tại thời điểm xét hồ sơ T0. Chỉ giữ các bản ghi bắt đầu trước T0."
)
RULE_SIGNAL_DISCLAIMER_VI = (
    "Tín hiệu quy tắc tham khảo cho chuyên viên — không phải đầu ra của mô hình và không cộng vào PD."
)


class CreditHistoryStore:
    """Immutable CSR index: case_id -> [start, end) rows of the records table."""

    def __init__(self, records_path: Path, cases_path: Path) -> None:
        cases = pq.read_table(cases_path, columns=["case_id", "date_decision"])
        self.case_ids = cases["case_id"].to_numpy()
        if self.case_ids.size and not np.all(np.diff(self.case_ids) > 0):
            raise ValueError("credit history cases file must hold unique case_ids in ascending order")
        self._t0 = cases["date_decision"].to_pylist()
        # Batch read + combine: RSS stays at the table size (a one-shot read_table keeps ~150 MB of decode buffers in the allocator).
        pf = pq.ParquetFile(records_path, read_dictionary=["source", "status"], pre_buffer=False)
        table = pa.Table.from_batches(list(pf.iter_batches(batch_size=200_000, use_threads=False)), schema=pf.schema_arrow).combine_chunks()
        record_cases = table["case_id"].to_numpy()
        if record_cases.size and not np.all(np.diff(record_cases) >= 0):
            raise ValueError("credit history records must be sorted by case_id")
        self.starts = np.searchsorted(record_cases, self.case_ids, side="left")
        self.ends = np.searchsorted(record_cases, self.case_ids, side="right")
        if int((self.ends - self.starts).sum()) != table.num_rows:
            raise ValueError("credit history records reference case_ids outside the cases file")
        for name in ("start_date", "end_date", "repayment_date"):  # JSON dates, not midnight timestamps
            i = table.schema.get_field_index(name)
            table = table.set_column(i, name, pc.cast(table[name], pa.date32()))
        self._table = table.drop_columns(["case_id"])
        pa.default_memory_pool().release_unused()  # hand the parquet decode buffers back to the OS

    def lookup(self, case_id: int) -> tuple[str, list[dict[str, Any]]] | None:
        """(T0 date, records in priority order) or None when the case is not a VALIDATION case."""
        i = int(np.searchsorted(self.case_ids, case_id))
        if i >= self.case_ids.size or int(self.case_ids[i]) != case_id:
            return None
        start, end = int(self.starts[i]), int(self.ends[i])
        return str(self._t0[i]), self._table.slice(start, end - start).to_pylist()


_STORES: dict[tuple[Any, ...], CreditHistoryStore] = {}
_STORES_LOCK = threading.Lock()


def get_store(records_path: Path, cases_path: Path) -> CreditHistoryStore | None:
    """Lazily load (once per process and file version) the store; None when the index has not been built."""
    try:
        r, c = records_path.stat(), cases_path.stat()
    except OSError:
        return None
    key = (str(records_path.resolve()), r.st_mtime_ns, r.st_size, str(cases_path.resolve()), c.st_mtime_ns, c.st_size)
    with _STORES_LOCK:
        store = _STORES.get(key)
        if store is None:
            store = CreditHistoryStore(records_path, cases_path)
            _STORES.clear()  # a rebuilt index replaces the old one instead of keeping both in memory
            _STORES[key] = store
        return store


def _is_active(rec: dict[str, Any]) -> bool:
    return rec["source"] == BUREAU_ACTIVE or (rec["source"] == INTERNAL and rec["status"] == "APPROVED_ACTIVE")


def _within(rec: dict[str, Any], days: int) -> bool:
    return rec["days_before_t0"] is not None and rec["days_before_t0"] <= days


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Reference rule signals over ALL records of a case (never the truncated page). Missing observations stay UNKNOWN (MNAR)."""
    active = [r for r in records if _is_active(r)]
    if not records:
        active_status = "UNKNOWN"
    elif any(r["is_currently_overdue"] is True for r in active):
        active_status = "YES"
    elif any(r["is_currently_overdue"] is None for r in active):
        active_status = "UNKNOWN"  # an active contract without any current observation cannot be called "not overdue"
    else:
        active_status = "NO"

    def past_overdue(r: dict[str, Any]) -> bool:
        return (r["historical_max_dpd"] or 0) > 0 or (r["historical_max_overdue"] or 0) > 0 or r["is_currently_overdue"] is True

    # a closed slot's "currently overdue = False" says nothing about its past, so it does not count as an observation
    observed = any(r["historical_max_dpd"] is not None or r["historical_max_overdue"] is not None
                   or (_is_active(r) and r["is_currently_overdue"] is not None) for r in records)
    historical_status = "YES" if any(past_overdue(r) for r in records) else ("NO" if observed else "UNKNOWN")

    internal = [r for r in records if r["source"] == INTERNAL]
    bureau = [r for r in records if r["source"] != INTERNAL]
    declined_90 = sum(1 for r in internal if r["status"] == "DECLINED" and _within(r, WINDOW_DAYS))
    internal_90 = sum(1 for r in internal if _within(r, WINDOW_DAYS))
    bureau_90 = sum(1 for r in bureau if _within(r, WINDOW_DAYS))  # contracts with an unknown start date cannot be dated, so they are not counted
    return {
        "total_records": len(records),
        "internal_count": len(internal),
        "bureau_active_slots": sum(1 for r in bureau if r["source"] == BUREAU_ACTIVE),
        "bureau_closed_slots": sum(1 for r in bureau if r["source"] == BUREAU_CLOSED),
        "d1_merged_slot_count": sum(1 for r in bureau if (r["d1_merged_rows"] or 0) > 1),
        "unknown_start_count": sum(1 for r in records if r["days_before_t0"] is None),
        "active_overdue_status": active_status,
        "has_historical_overdue": historical_status,
        "recent_internal_rejections_90d": declined_90,
        "recent_internal_rejection_burst": declined_90 >= REJECTION_BURST_THRESHOLD,
        "recent_internal_velocity_90d": internal_90,
        "recent_bureau_velocity_90d": bureau_90,
        "high_recent_internal_velocity": internal_90 >= VELOCITY_THRESHOLD,
        "high_recent_bureau_velocity": bureau_90 >= VELOCITY_THRESHOLD,
    }
