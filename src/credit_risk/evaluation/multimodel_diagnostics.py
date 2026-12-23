"""TASK 03B-EXT (SPEC-TASK03B-EXT-MULTIMODEL-V3): multi-model error analysis on STORED predictions.

Thin layer over `fundamentals_diagnostics` (03B), `benchmark.delong_paired_test` and `ensemble.holm_bonferroni_correction`.
Nothing here fits, refits or scores a model. POST-LOCKBOX EXPLORATORY, promotion: NONE.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from credit_risk.evaluation import fundamentals_diagnostics as F
from credit_risk.models.benchmark import delong_paired_test
from credit_risk.models.calibration import PROB_MAX, PROB_MIN, compute_brier_score, compute_log_loss
from credit_risk.models.ensemble import holm_bonferroni_correction

LABEL = "POST-LOCKBOX EXPLORATORY"
TOP_Q: tuple[float, ...] = (0.05, 0.10, 0.20)
LOW_N_ROWS, LOW_N_DEFAULTS = 10_000, 200
CI_ANTISYM_TOL = 1e-12
DELONG_PUBLISHED_TOL = 5e-7 + 1e-12  # helper rounds to 6 digits; 1e-12 covers rank-algorithm differences
PARITY_F64_TOL, PARITY_NUM_TOL = 1e-12, 1e-9

# ---- mandatory notes: registered constants, stripped from text before `report_guard` scans (§7.2)
NOTE_THRESHOLD = ("Ngưỡng 0.03 / 0.08 / 0.15 là ngưỡng chính sách hiện có, thiết kế cho PD V5 sau Platt; không phải ngưỡng tối ưu. "
                  "Với mô hình raw hoặc stacker, kết quả tại ngưỡng chỉ mô tả và không so sánh được trực tiếp giữa các mô hình có mức calibration khác nhau.")
NOTE_NOT_SELECT = "Không dùng để chọn mô hình."
NOTE_PROMOTION = "promotion: NONE"
NOTE_SEED = "Độ dao động theo seed không phải phép đo trực tiếp sai số của toàn bộ tham số mô hình."
NOTE_FISHER = "Fisher information và delta method chỉ áp dụng cho Platt của V5 (trích từ TASK 03B); không áp dụng cho LightGBM, TabM, GNN hay stacker."
NOTE_LEGACY32 = "Khớp theo L32 cho thấy số legacy đã công bố tương thích với phép tính trên float32; không chứng minh dtype lịch sử của run legacy."
NOTE_PAIRED = ("CI ghép cặp đo bất định lấy mẫu của chênh lệch trên cùng tập hồ sơ VALIDATION; "
               "không phải bất định của việc huấn luyện lại hay của dữ liệu tương lai.")
REGISTERED_NOTES: tuple[str, ...] = (NOTE_THRESHOLD, NOTE_NOT_SELECT, NOTE_SEED, NOTE_FISHER, NOTE_LEGACY32, NOTE_PAIRED)


# ================================================================ §4.0 precision, ECE, Murphy
def clip_prob(s: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(s, dtype=np.float64), PROB_MIN, PROB_MAX)


def clip_counts(s: np.ndarray) -> tuple[int, int]:
    s = np.asarray(s, dtype=np.float64)
    return int((s < PROB_MIN).sum()), int((s > PROB_MAX).sum())


def ece_safe(y: np.ndarray, p_c: np.ndarray, n_bins: int = 10) -> float:
    """Unrounded ECE; a constant forecast is ONE bin holding the whole population (`compute_ece` returns 0 there)."""
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p_c, dtype=np.float64)
    if len(p) == 0:
        raise ValueError("EMPTY_GROUP")
    if np.ptp(p) == 0:
        return float(abs(p.mean() - y.mean()))
    return F.ece_from_bins(y, p, n_bins)


def murphy_safe(y: np.ndarray, p_c: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p_c, dtype=np.float64)
    if np.ptp(p) != 0:
        return F.murphy_decomposition(y, p, n_bins)
    base = float(y.mean())
    rel, unc = float((p.mean() - base) ** 2), base * (1 - base)
    brier = float(np.mean((p - y) ** 2))
    return {"brier": brier, "reliability": rel, "resolution": 0.0, "uncertainty": unc, "residual": brier - (rel - 0.0 + unc), "n_bins": 1}


# ================================================================ §4.3 top-q with registered tie rule
def group_ids(s: np.ndarray) -> tuple[np.ndarray, int]:
    """Dense rank of the raw score, 0 = highest. Computed once per model and reused by every bootstrap replicate."""
    u, inv = np.unique(np.asarray(s), return_inverse=True)
    return (len(u) - 1 - inv).astype(np.int64), len(u)


def topq_from_groups(n_g: np.ndarray, pos_g: np.ndarray, q: float) -> dict[str, Any]:
    n, total_pos = float(n_g.sum()), float(pos_g.sum())
    if n == 0:
        return {"reason_code": "EMPTY_GROUP"}
    if total_pos == 0:
        return {"reason_code": "NO_POSITIVES"}
    k = q * n
    cum = np.cumsum(n_g)
    j = int(np.searchsorted(cum, k, side="left"))
    before = float(cum[j] - n_g[j])
    w = (k - before) / float(n_g[j])
    captured = float(pos_g[:j].sum()) + w * float(pos_g[j])
    return {"q": q, "k": k, "captured": captured, "capture": captured / total_pos, "precision": captured / k,
            "lift": captured / total_pos / q, "n_tied_at_cutoff": int(n_g[j]), "weight_sum": before + w * float(n_g[j]), "reason_code": None}


def topq_capture(y: np.ndarray, s: np.ndarray, q: float) -> dict[str, Any]:
    """Capture / Precision / Lift at top-q on the RAW score; ties at the cutoff share the remaining weight equally."""
    y = np.asarray(y, dtype=np.float64)
    g, n_groups = group_ids(s)
    return topq_from_groups(np.bincount(g, minlength=n_groups).astype(np.float64), np.bincount(g, weights=y, minlength=n_groups), q)


# ================================================================ §5.3 paired bootstrap
def _month_gap(pp: np.ndarray, yy: np.ndarray, mc: np.ndarray, n_m: int) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.bincount(mc, weights=pp, minlength=n_m) - np.bincount(mc, weights=yy, minlength=n_m)) / np.bincount(mc, minlength=n_m)


def paired_bootstrap(y: np.ndarray, scores: Mapping[str, np.ndarray], months: np.ndarray, metric_sets: Mapping[str, Sequence[str]],
                     n_boot: int, seed: int, progress: Callable[[int], None] | None = None) -> dict[str, Any]:
    """One loop, one index draw per replicate => every difference is paired. Float64, never rounded.

    metric names: ap, capture10 (raw score); log_loss, brier, ece, gap_all, gap_<month> (clipped probability).
    """
    y = np.asarray(y, dtype=np.int32)
    names, month_code = np.unique(np.asarray(months), return_inverse=True)
    n, n_m = len(y), len(names)
    raw = {k: np.asarray(v, dtype=np.float64) for k, v in scores.items()}
    pc = {k: clip_prob(v) for k, v in raw.items()}
    grp = {k: group_ids(raw[k]) for k, ms in metric_sets.items() if "capture10" in ms}

    def one(k: str, yy: np.ndarray, idx: np.ndarray, mc: np.ndarray) -> dict[str, float]:
        ms, out, p = metric_sets[k], {}, pc[k][idx]
        if "ap" in ms:
            out["ap"] = float(average_precision_score(yy, raw[k][idx]))
        if "log_loss" in ms:
            out["log_loss"] = compute_log_loss(yy, p)
        if "brier" in ms:
            out["brier"] = compute_brier_score(yy, p)
        if "ece" in ms:
            out["ece"] = ece_safe(yy, p)
        if "gap_all" in ms:
            out["gap_all"] = float(p.mean() - yy.mean())
        if any(m.startswith("gap_") and m != "gap_all" for m in ms):
            gaps = _month_gap(p, yy, mc, n_m)
            out.update({f"gap_{names[i]}": float(gaps[i]) for i in range(n_m)})
        if "capture10" in ms:
            g, n_groups = grp[k]
            out["capture10"] = topq_from_groups(np.bincount(g[idx], minlength=n_groups).astype(np.float64),
                                                np.bincount(g[idx], weights=yy, minlength=n_groups), 0.10)["capture"]
        return out

    all_idx = np.arange(n, dtype=np.int32)
    point = {k: one(k, y, all_idx, month_code) for k in metric_sets}
    draws = {k: {m: np.full(n_boot, np.nan) for m in point[k]} for k in metric_sets}
    rng, degenerate = np.random.default_rng(seed), 0
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n, dtype=np.int32)
        yy = y[idx]
        if yy.min() == yy.max():
            degenerate += 1
            continue
        mc = month_code[idx]
        for k in metric_sets:
            for m, v in one(k, yy, idx, mc).items():
                draws[k][m][b] = v
        if progress is not None and (b + 1) % 100 == 0:
            progress(b + 1)
    return {"B": n_boot, "seed": seed, "degenerate": degenerate, "point": point, "draws": draws,
            "month_rows": {str(names[i]): int(c) for i, c in enumerate(np.bincount(month_code, minlength=n_m))}}


def percentile_ci(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    low, high = np.quantile(x[np.isfinite(x)], [0.025, 0.975], method="linear")
    return float(low), float(high)


def delta_draws(draws: Mapping[str, Mapping[str, np.ndarray]], a: str, b: str, metric: str) -> np.ndarray:
    return draws[a][metric] - draws[b][metric]


def validate_ci(estimate: float, low: float, high: float) -> dict[str, Any]:
    """Checks (1) finite and (2) ordered. A percentile CI need NOT contain the point estimate (§5.3 B3)."""
    reasons = []
    if not all(np.isfinite(v) for v in (estimate, low, high)):
        reasons.append("NON_FINITE")
    elif low > high:
        reasons.append("LOW_GT_HIGH")
    return {"valid": not reasons, "reasons": reasons}


def pairing_checks(draws: Mapping[str, Mapping[str, np.ndarray]], a: str, b: str, metric: str) -> dict[str, bool]:
    """Checks (4) identity and (5) antisymmetry, at every replicate and for the CI bounds."""
    d_ab, d_ba, d_aa = delta_draws(draws, a, b, metric), delta_draws(draws, b, a, metric), delta_draws(draws, a, a, metric)
    ok = np.isfinite(d_ab)
    lo_ab, hi_ab = percentile_ci(d_ab)
    lo_ba, hi_ba = percentile_ci(d_ba)
    return {"identity_zero": bool(np.all(d_aa[ok] == 0.0)), "antisym_draws": bool(np.all(d_ab[ok] == -d_ba[ok])),
            "antisym_ci": bool(abs(lo_ab + hi_ba) <= CI_ANTISYM_TOL and abs(hi_ab + lo_ba) <= CI_ANTISYM_TOL)}


# ================================================================ DeLong + Holm (§5.1, AC-6)
def delong_pair(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> dict[str, Any]:
    d = delong_paired_test(y, s_a, s_b)
    auc_a, auc_b = float(roc_auc_score(y, s_a)), float(roc_auc_score(y, s_b))
    internal = auc_a - auc_b
    ok = (abs(internal - d["auc_diff"]) <= DELONG_PUBLISHED_TOL and abs(auc_a - d["auc_a"]) <= DELONG_PUBLISHED_TOL
          and abs(auc_b - d["auc_b"]) <= DELONG_PUBLISHED_TOL)
    return {**d, "delta_auc_internal": internal, "auc_a_internal": auc_a, "auc_b_internal": auc_b, "helper_precision_ok": bool(ok)}


def holm_family(p_values: Mapping[str, float | None]) -> dict[str, dict[str, Any]]:
    """m stays fixed; a NOT_EVALUATED hypothesis (None) enters with p = 1 (§5.1)."""
    return holm_bonferroni_correction({k: 1.0 if v is None else float(v) for k, v in p_values.items()})


# ================================================================ subgroup table (§4.2, §4.0d)
def count_nonfinite(rows: Iterable[Mapping[str, Any]]) -> int:
    return sum(1 for r in rows for v in r.values() if isinstance(v, (float, np.floating)) and not np.isfinite(v))


def subgroup_table(y: np.ndarray, s: np.ndarray, p_c: np.ndarray, masks: Mapping[str, np.ndarray]) -> dict[str, Any]:
    y, s, p_c = np.asarray(y), np.asarray(s, dtype=np.float64), np.asarray(p_c, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    undefined: list[dict[str, str]] = []
    for name, m in masks.items():
        n = int(m.sum())
        d = int(y[m].sum()) if n else 0
        row: dict[str, Any] = {"group": name, "n": n, "defaults": d, "default_rate": None, "mean_pd": None, "pd_minus_rate": None,
                               "auc": None, "ap": None, "flag": "LOW_N" if (n < LOW_N_ROWS or d < LOW_N_DEFAULTS) else ""}
        if n == 0:
            undefined += [{"group": name, "metric": k, "reason_code": "EMPTY_GROUP"} for k in ("default_rate", "mean_pd", "auc", "ap")]
        else:
            row.update(default_rate=d / n, mean_pd=float(p_c[m].mean()), pd_minus_rate=float(p_c[m].mean()) - d / n)
            if 0 < d < n:
                row.update(auc=float(roc_auc_score(y[m], s[m])), ap=float(average_precision_score(y[m], s[m])))
            else:
                undefined += [{"group": name, "metric": k, "reason_code": "SINGLE_CLASS"} for k in ("auc", "ap")]
        rows.append(row)
    return {"rows": rows, "undefined": undefined, "nonfinite_count": count_nonfinite(rows)}


# ================================================================ inputs: seeds, legacy filter
def mean_of_seeds(case_ids: Sequence[np.ndarray], scores: Sequence[np.ndarray]) -> np.ndarray:
    if not all(np.array_equal(case_ids[0], c) for c in case_ids[1:]):
        raise ValueError("seed files differ in case_id order")
    return np.mean(np.vstack([np.asarray(s, dtype=np.float64) for s in scores]), axis=0)


def legacy_filter(frame: Any, model: str, expected_rows: int) -> Any:
    sub = frame[frame["model"] == model]
    if len(sub) != expected_rows:
        raise ValueError(f"legacy model {model}: {len(sub)} rows != {expected_rows}")
    if sub["case_id"].duplicated().any():
        raise ValueError(f"legacy model {model}: duplicate case_id")
    return sub


# ================================================================ §7.1 legacy parity
LEGACY_KEYS = ("ROC_AUC", "PR_AUC", "LOG_LOSS", "BRIER")
PARITY_RANK = {"PARITY_EXACT_F64": 0, "PARITY_EXACT_F32": 1, "PARITY_NUMERICAL": 2, "PARITY_UNEXPLAINED": 3}


def legacy_probability_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """The four formulas of `baseline.probability_metrics` (baseline.py:244-248): sklearn directly, NO clipping."""
    y, score = np.asarray(y), np.asarray(score)
    return {"ROC_AUC": float(roc_auc_score(y, score)), "PR_AUC": float(average_precision_score(y, score)),
            "LOG_LOSS": float(log_loss(y, score, labels=[0, 1])), "BRIER": float(brier_score_loss(y, score))}


def _parity_status(l64: float, l32: float, published: float) -> str:
    if abs(l64 - published) <= PARITY_F64_TOL:
        return "PARITY_EXACT_F64"
    if abs(l32 - published) <= PARITY_F64_TOL:
        return "PARITY_EXACT_F32"
    if min(abs(l64 - published), abs(l32 - published)) <= PARITY_NUM_TOL:
        return "PARITY_NUMERICAL"
    return "PARITY_UNEXPLAINED"


def legacy_parity(y: np.ndarray, score: np.ndarray, published: Mapping[str, float], y_proto: np.ndarray | None = None,
                  s_proto: np.ndarray | None = None) -> dict[str, Any]:
    """L64 = stored float64; L32 = a float32 COPY (the source array is verified bit-identical afterwards)."""
    score = np.asarray(score)
    snapshot = score.tobytes()
    l64 = legacy_probability_metrics(y, score)
    l32 = legacy_probability_metrics(y, score.astype(np.float32))
    unchanged = score.tobytes() == snapshot
    yp = np.asarray(y if y_proto is None else y_proto)
    sp = np.asarray(score if s_proto is None else s_proto, dtype=np.float64)
    proto = {"ROC_AUC": float(roc_auc_score(yp, sp)), "PR_AUC": float(average_precision_score(yp, sp)),
             "LOG_LOSS": compute_log_loss(yp, sp), "BRIER": compute_brier_score(yp, sp)}
    n_low, n_high = clip_counts(sp)
    metrics, worst = {}, "PARITY_EXACT_F64"
    for k in LEGACY_KEYS:
        status = _parity_status(l64[k], l32[k], float(published[k]))
        worst = max(worst, status, key=PARITY_RANK.__getitem__)
        metrics[k] = {"published": float(published[k]), "L64": l64[k], "L32": l32[k], "project_protocol": proto[k],
                      "dtype_effect": l32[k] - l64[k], "clip_effect": proto[k] - l64[k], "status": status}
    return {"metrics": metrics, "model_status": worst, "n_clipped_low": n_low, "n_clipped_high": n_high, "source_unchanged": bool(unchanged)}


# ================================================================ §7.2 report guard
_FORBIDDEN = (r"champion mới", r"new champion", r"thay thế v5", r"thay v5", r"nên chọn", r"được chọn làm", r"chọn .* làm mô hình",
              r"đề xuất (dùng|triển khai|thăng hạng)", r"promot", r"thăng hạng", r"tốt nhất", r"mô hình thắng", r"vượt trội hơn",
              r"horizon", r"12 tháng", r"12-month", r"12 months")
_ALLOWED_IDS = ("champion_a_legacy", "champion a legacy", "champion a", "champion_a")


def report_guard(text: str) -> dict[str, Any]:
    """Syntactic guard against model-selection / promotion claims. It cannot prove the absence of semantic misreadings."""
    for note in REGISTERED_NOTES:
        text = text.replace(note, " ")
    text = re.sub(r"`[^`]*`", " ", text)
    text = text.replace(NOTE_PROMOTION, " ")
    low = text.lower()
    for ident in _ALLOWED_IDS:
        low = low.replace(ident, " ")
    hits = [p for p in _FORBIDDEN if re.search(p, low)]
    return {"pass": not hits, "violations": hits}


# ================================================================ §3.0 / §7.3 access layers and preservation snapshot
R_SUBSTRINGS = ("test", "lockbox", "quarantin", "mlflow")
META_ONLY_PREFIXES_EXTRA = ("mlruns/",)  # stricter than §3.0: MLflow run store, stat only (ledgered ruling)
EXCLUDED_SEGMENTS = ("__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".git", ".venv", "node_modules")
Entry = tuple[str, str, str]


def _norm(rel: str) -> str:
    rel = rel.replace("\\", "/")
    return rel[2:] if rel.startswith("./") else rel


def is_restricted(rel: str) -> bool:
    """Set R of §3.0: highest priority, content is never read, not even to hash."""
    low = _norm(rel).lower()
    return any(s in low for s in R_SUBSTRINGS) or "05_artifacts" in low.split("/")


def is_excluded(rel: str) -> bool:
    """Caches and tool directories of §7.3 (`tests/.tmp*` included)."""
    parts = _norm(rel).split("/")
    return any(p in EXCLUDED_SEGMENTS or p.endswith(".pyc") for p in parts) or (len(parts) > 1 and parts[0] == "tests" and parts[1].startswith(".tmp"))


def check_layers(analysis_paths: Iterable[str], z1_paths: Iterable[str]) -> dict[str, list[str]]:
    """AC-0d precondition: A ∩ R = ∅ and Z1 ∩ R = ∅."""
    return {"A_in_R": sorted(p for p in analysis_paths if is_restricted(p)), "Z1_in_R": sorted(p for p in z1_paths if is_restricted(p))}


def sha256_stream(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def in_write_scope(rel: str, write_scope: Sequence[str]) -> bool:
    r = _norm(rel)
    return any(r == w or r.startswith(w.rstrip("/") + "/") for w in write_scope)


def protected_snapshot(root: Path, candidates: Iterable[str], write_scope: Sequence[str] = (), meta_only: Sequence[str] = ()) -> list[Entry]:
    """Returns ONLY (path, mode, value). Z1 -> ('sha256', hex); Z2 (set R, `meta_only` prefixes) -> ('stat', 'size:mtime_ns'), never opened."""
    out: list[Entry] = []
    for rel in sorted({_norm(c) for c in candidates}):
        if is_excluded(rel) or in_write_scope(rel, write_scope):
            continue
        full = Path(root) / rel
        try:
            st = os.stat(full)
            if is_restricted(rel) or any(rel.startswith(p) for p in (*meta_only, *META_ONLY_PREFIXES_EXTRA)):
                out.append((rel, "stat", f"{st.st_size}:{st.st_mtime_ns}"))
            else:
                out.append((rel, "sha256", sha256_stream(full)))
        except FileNotFoundError:  # absence is a recorded state; any other error means no evidence
            out.append((rel, "missing", ""))
        except OSError as exc:
            out.append((rel, "unreadable", type(exc).__name__))
    return out


def collect_candidates(root: Path, git_listing: Iterable[str], walk_dirs: Sequence[str]) -> tuple[set[str], list[Entry]]:
    """Candidate set = git listing + every file below `walk_dirs`, plus (path, 'unreadable_dir', reason) per directory not listed."""
    found: set[str] = {_norm(p) for p in git_listing if p}
    errors: list[Entry] = []

    def onerror(exc: OSError) -> None:
        errors.append((_norm(os.path.relpath(exc.filename, root)), "unreadable_dir", type(exc).__name__))

    for d in walk_dirs:
        base = Path(root) / d
        for dirpath, dirnames, filenames in os.walk(base, onerror=onerror):
            dirnames[:] = [x for x in dirnames if x not in EXCLUDED_SEGMENTS]
            for fn in filenames:
                found.add(_norm(os.path.relpath(os.path.join(dirpath, fn), root)))
    return found, errors


def git_warnings(stderr: str) -> list[Entry]:
    """Every stderr line of the listing command is a collection error; the quoted path (when git gives one) is kept."""
    out: list[Entry] = []
    for line in filter(None, (s.strip() for s in stderr.splitlines())):
        m = re.search(r"'([^']+)'", line)
        out.append((_norm(m.group(1)).rstrip("/") if m else "git ls-files", "unreadable_git", line))
    return out


def evidence_gaps(entries: Sequence[Entry], write_scope: Sequence[str] = ()) -> list[Entry]:
    """Collection errors inside the preservation scope. Any one of them fails AC-0 / AC-8: S0 == S1 proves nothing about that path."""
    return [e for e in entries if e[1].startswith("unreadable") and not (is_excluded(e[0]) or in_write_scope(e[0], write_scope))]


def compare_snapshots(before: Sequence[Entry], after: Sequence[Entry]) -> dict[str, Any]:
    b, a = {e[0]: e[1:] for e in before}, {e[0]: e[1:] for e in after}
    changed = sorted(p for p in b.keys() & a.keys() if b[p] != a[p])
    added, removed = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
    return {"equal": not (changed or added or removed), "changed": changed, "added": added, "removed": removed}


def snapshot_digest(entries: Sequence[Entry]) -> str:
    return hashlib.sha256(json.dumps([list(e) for e in entries], ensure_ascii=False).encode("utf-8")).hexdigest()
