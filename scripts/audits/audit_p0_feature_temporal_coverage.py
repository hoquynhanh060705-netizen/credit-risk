"""P0.1 (PLAN-P0-READONLY-AUDIT-V2): temporal coverage / drift audit of the 134 Gold W4 rev1 features.

READ-ONLY, scope = 2019 only (TRAIN_FIT 2019-01..10 + TRAIN_STOP 2019-11..12). Never opens VALIDATION or TEST.
Usage (repo root):  .\\.venv\\Scripts\\python.exe scripts/audits/audit_p0_feature_temporal_coverage.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MONTHS = [f"2019-{m:02d}" for m in range(1, 13)]
EARLY, Q1, STOP = slice(0, 9), slice(0, 3), slice(10, 12)  # 2019-01..09 / 2019-01..03 / TRAIN_STOP months
EPS = 1e-6
CSI_THRESHOLD = 0.25
MIN_CLASS_ROWS = 30  # min positives and negatives for a monthly AUC
# Thresholds below are Coder choices (the plan states the idea, not the numbers); echoed into the report.
AUC_SIGN_DEV, AUC_SIGN_MONTHS = 0.02, 2  # sign flip: >=2 months with AUC>=0.52 AND >=2 months with AUC<=0.48
STRENGTH_SLOPE_MAX, STRENGTH_DROP_MIN = -0.003, 0.03  # |AUC-0.5| slope per month and first3-last3 drop
PRIORITY = ["DEAD_ALL", "TIME_EXTINCT", "TIME_EMERGENT", "HIGH_NULL", "CONCEPT_DRIFT", "CSI_DRIFT"]

# Feature prefix -> has_* flag that makes a 0 value structural (COALESCE(...,0) when the source record is absent).
PREFIX_FLAG = [
    ("d01_applprev_", "has_d01_applprev_records"), ("bureau_", "has_d02_bureau_records"),
    ("cbb_", "has_credit_bureau_b"), ("cba_", "has_credit_bureau_a"), ("debitcard_", "has_debitcard"),
    ("deposit_", "has_deposit"), ("tax_", "has_tax_records"),
]
CAT_GROUP_FILE = {  # categorical -> Gold feature table holding the raw string
    **{c: "d03_profile" for c in ["gender", "education_level", "marital_status", "housing_type",
                                  "income_source_type", "employment_length"]},
    **{c: "d07_static_app" for c in ["static_card_type", "static_credit_type", "static_application_process_type"]},
}


# ----------------------------------------------------------------------------- pure logic (unit-tested)
def flag_for(feature: str) -> str | None:
    return next((f for p, f in PREFIX_FLAG if feature.startswith(p)), None)


def informative_mask(values: pd.Series, flag: pd.Series | None) -> np.ndarray:
    """Not NULL and not a structural zero (value == 0 while the group's has_* flag is False)."""
    notnull = values.notna().to_numpy()
    if flag is None:
        return notnull
    structural = (values.to_numpy(dtype="float64", na_value=np.nan) == 0) & ~flag.to_numpy(dtype=bool)
    return notnull & ~structural


def split_null_oov(raw: pd.Series, vocab: set[str]) -> tuple[np.ndarray, np.ndarray]:
    """True NULL (null/blank) vs OOV (non-blank value absent from the FIT vocabulary)."""
    s = raw.astype("object")
    is_null = s.isna().to_numpy() | s.map(lambda v: isinstance(v, str) and v.strip() == "").to_numpy()
    is_oov = ~is_null & ~s.map(lambda v: str(v) in vocab).to_numpy(dtype=bool)
    return is_null, is_oov


def psi(p_counts: np.ndarray, q_counts: np.ndarray, eps: float = EPS) -> float:
    p = p_counts / max(p_counts.sum(), 1) + eps
    q = q_counts / max(q_counts.sum(), 1) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def bin_edges(fit_values: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Quantile edges from FIT non-null values; duplicated edges (many zeros) collapse."""
    v = fit_values[~np.isnan(fit_values)]
    return np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1])) if len(v) else np.array([])


def bin_counts(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """len(edges)+1 value bins plus one dedicated NULL bin (last)."""
    isnan = np.isnan(values)
    idx = np.searchsorted(edges, np.where(isnan, 0.0, values), side="left")
    idx = np.where(isnan, len(edges) + 1, idx)
    return np.bincount(idx, minlength=len(edges) + 2).astype("float64")


def csi_numeric(fit: np.ndarray, other: np.ndarray) -> float:
    e = bin_edges(fit)
    return psi(bin_counts(fit, e), bin_counts(other, e))


def csi_categorical(fit_codes: np.ndarray, other_codes: np.ndarray, n_levels: int) -> float:
    """Codes: 0..n_levels-1 = vocab level, n_levels = NULL, n_levels+1 = OOV."""
    return psi(np.bincount(fit_codes, minlength=n_levels + 2), np.bincount(other_codes, minlength=n_levels + 2))


def monthly_auc(frame: pd.DataFrame, target: np.ndarray) -> dict[str, float]:
    """Univariate AUC of every column vs target via rank-sum (NULL rows excluded per column)."""
    t = target.astype(bool)
    ranks = frame.rank(method="average")
    nn = ranks.notna().to_numpy()
    n_pos, n_neg = (nn & t[:, None]).sum(0), (nn & ~t[:, None]).sum(0)
    r_pos = np.nansum(ranks.to_numpy()[t], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    auc[(n_pos < MIN_CLASS_ROWS) | (n_neg < MIN_CLASS_ROWS)] = np.nan
    return dict(zip(frame.columns, auc.tolist()))


def auc_trend(aucs: list[float]) -> dict:
    """slope/sign-flip over the 12-month AUC series (NaN months ignored)."""
    idx = np.array([i for i, a in enumerate(aucs) if a == a])
    a = np.array([aucs[i] for i in idx])
    if len(a) < 6:
        return {"auc_slope_per_month": None, "strength_slope_per_month": None, "strength_drop": None,
                "sign_flip_flag": False, "concept_drift": False}
    strength = np.abs(a - 0.5)
    s_slope = float(np.polyfit(idx, strength, 1)[0])
    drop = float(strength[:3].mean() - strength[-3:].mean())
    flip = bool((a >= 0.5 + AUC_SIGN_DEV).sum() >= AUC_SIGN_MONTHS and (a <= 0.5 - AUC_SIGN_DEV).sum() >= AUC_SIGN_MONTHS)
    return {"auc_slope_per_month": float(np.polyfit(idx, a, 1)[0]), "strength_slope_per_month": s_slope,
            "strength_drop": drop, "sign_flip_flag": flip,
            "concept_drift": flip or (s_slope <= STRENGTH_SLOPE_MAX and drop >= STRENGTH_DROP_MIN)}


def coverage_flags(inf: np.ndarray, n: np.ndarray, null: np.ndarray | None = None) -> dict[str, bool]:
    """Coverage-only flags from 12 monthly informative counts `inf`, row counts `n` (and NULL counts)."""
    cov = np.divide(inf, n, out=np.zeros(len(n)), where=n > 0)
    pool = lambda sl: inf[sl].sum() / max(n[sl].sum(), 1)  # noqa: E731
    # Sustained breaks (a one-month spike/dip does not count): coverage never recovers above half of the pre-break
    # level (extinct), or never falls back below half of the post-break level (emergent; symmetric extension of the plan).
    drop = any(cov[i] >= 0.10 and cov[i + 1:].max() < 0.5 * cov[i] for i in range(len(cov) - 1))
    rise = any(cov[i:].min() >= 0.10 and cov[:i].max() < 0.5 * cov[i:].min() for i in range(1, len(cov)))
    return {
        "DEAD_ALL": bool(inf.sum() == 0),
        "TIME_EXTINCT": bool((pool(EARLY) >= 0.10 and pool(STOP) < 0.01) or drop),
        "TIME_EMERGENT": bool((pool(Q1) < 0.01 and pool(STOP) >= 0.10) or rise),
        "HIGH_NULL": bool(null is not None and null.sum() / max(n.sum(), 1) >= 0.90),
    }


def classify(flags: dict[str, bool]) -> str:
    """Single class by strict priority (no overlap); remaining flags go to `secondary_flags`."""
    return next((p for p in PRIORITY if flags.get(p)), "STABLE_2019")


# ----------------------------------------------------------------------------- IO / orchestration
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _month_counts(mask: np.ndarray, month_idx: np.ndarray) -> np.ndarray:
    return np.bincount(month_idx[mask], minlength=12)


def run(matrix_dir: Path, gold_dir: Path) -> dict:
    from credit_risk.models.dataset import get_feature_metadata

    meta = get_feature_metadata(wave=4)
    paths = {f"{k}_{s}": matrix_dir / f"{k}_train_{s}_v2.parquet" for k in "Xy" for s in ("fit", "stop")}
    raw_paths = {(g, s): gold_dir / "feature_tables" / g / f"train_{s}.parquet"
                 for g in ("d03_profile", "d07_static_app") for s in ("fit", "stop")}
    for p in [*paths.values(), *raw_paths.values()]:  # SAFE-01: explicit allow-list, no VALIDATION/TEST path
        assert not any(w in p.name.lower() for w in ("validation", "test")), p

    xs, ys = [], []
    for s in ("fit", "stop"):
        x, y = pd.read_parquet(paths[f"X_{s}"]), pd.read_parquet(paths[f"y_{s}"])
        assert np.array_equal(x["case_id"].to_numpy(), y["case_id"].to_numpy()), f"case_id mismatch X/y {s}"
        x["_split"], y["_split"] = s.upper(), s.upper()
        xs.append(x), ys.append(y)
    X, Y = pd.concat(xs, ignore_index=True), pd.concat(ys, ignore_index=True)
    assert X["case_id"].is_unique and set(Y["_split"]) == {"FIT", "STOP"}
    month = Y["date_decision"].str[:7].to_numpy()
    assert set(month) == set(MONTHS), sorted(set(month))
    midx = pd.Series(month).map({m: i for i, m in enumerate(MONTHS)}).to_numpy()
    target, is_fit = Y["target"].to_numpy(), (Y["_split"] == "FIT").to_numpy()
    n_m = np.bincount(midx, minlength=12)

    raw = {}  # raw strings of the 9 categoricals, aligned to X
    for g in ("d03_profile", "d07_static_app"):
        cols = [c for c, gg in CAT_GROUP_FILE.items() if gg == g]
        r = pd.concat([pq.read_table(raw_paths[(g, s)], columns=["case_id", *cols]).to_pandas() for s in ("fit", "stop")])
        r = r.set_index("case_id").loc[X["case_id"]]
        raw.update({c: r[c].reset_index(drop=True) for c in cols})

    num_df = X[[c for c in meta.all_feature_columns if c not in meta.categorical_columns]].astype("float64")
    auc_by_month = {}
    for i, m in enumerate(MONTHS):
        sel = midx == i
        auc_by_month[m] = monthly_auc(num_df[sel].astype("float32"), target[sel])

    features = []
    for col in meta.all_feature_columns:
        kind = "categorical" if col in meta.categorical_columns else "boolean" if col in meta.boolean_columns else "numeric"
        flag_name = flag_for(col) if kind == "numeric" else None
        rec = {"feature": col, "kind": kind, "has_flag_used": flag_name}
        if kind == "categorical":
            vocab = {str(v) for v in raw[col][is_fit].dropna().unique() if str(v).strip() != ""}
            is_null, is_oov = split_null_oov(raw[col], vocab)
            # integrity: matrix NaN must be exactly (NULL or OOV) of the raw strings
            assert np.array_equal(X[col].isna().to_numpy(), is_null | is_oov), f"matrix/raw mismatch {col}"
            inf_mask, null_cnt, oov_cnt = ~(is_null | is_oov), _month_counts(is_null, midx), _month_counts(is_oov, midx)
            levels = sorted(vocab)
            codes = raw[col].astype("object").map({v: i for i, v in enumerate(levels)}).fillna(-1).astype(int).to_numpy()
            codes = np.where(is_null, len(levels), np.where(is_oov, len(levels) + 1, codes))
            csi = csi_categorical(codes[is_fit], codes[~is_fit], len(levels))
            rec["fit_vocab_size"] = len(levels)
        else:
            v = X[col].astype("float64") if kind == "numeric" else X[col].astype(float)
            inf_mask = X[col].to_numpy(dtype=bool) if kind == "boolean" else informative_mask(v, X[flag_name] if flag_name else None)
            null_cnt, oov_cnt = _month_counts(v.isna().to_numpy(), midx), np.zeros(12, dtype=int)
            csi = csi_numeric(v.to_numpy()[is_fit], v.to_numpy()[~is_fit]) if kind == "numeric" else \
                psi(np.bincount(v.to_numpy()[is_fit].astype(int), minlength=2), np.bincount(v.to_numpy()[~is_fit].astype(int), minlength=2))
        inf_cnt = _month_counts(inf_mask, midx)
        aucs = [auc_by_month[m].get(col, float("nan")) if kind != "categorical" else float("nan") for m in MONTHS]
        trend = auc_trend(aucs)
        flags = coverage_flags(inf_cnt, n_m, null_cnt)
        flags["CONCEPT_DRIFT"], flags["CSI_DRIFT"] = trend["concept_drift"], csi >= CSI_THRESHOLD
        pool_null = null_cnt.sum() / n_m.sum()
        rec |= {
            "monthly": {m: {"n": int(n_m[i]), "null_rate": null_cnt[i] / n_m[i], "oov_rate": oov_cnt[i] / n_m[i] if kind == "categorical" else None,
                            "informative_coverage": inf_cnt[i] / n_m[i], "univariate_auc": aucs[i]} for i, m in enumerate(MONTHS)},
            "null_rate_pooled": pool_null, "informative_coverage_pooled": inf_cnt.sum() / n_m.sum(),
            "informative_coverage_early_2019_01_09": inf_cnt[EARLY].sum() / n_m[EARLY].sum(),
            "informative_coverage_train_stop": inf_cnt[STOP].sum() / n_m[STOP].sum(),
            "csi_fit_vs_stop": csi, **trend, "flags": [k for k, f in flags.items() if f],
            "class": (cls := classify(flags)),
            "secondary_flags": [k for k, f in flags.items() if f and k != cls],
        }
        if inf_cnt.sum() / n_m.sum() < 0.10:
            rec["secondary_flags"].append("LOW_INFORMATIVE_COVERAGE_LT_10PCT")
        features.append(rec)

    classes: dict[str, list[str]] = {}
    for f in features:
        classes.setdefault(f["class"], []).append(f["feature"])
    mm = json.loads((matrix_dir / "matrix_manifest.json").read_text(encoding="utf-8"))
    return _clean({
        "task": "TASK-P0-READONLY-AUDIT-20261121 / P0.1", "plan": "PLAN-P0-READONLY-AUDIT-V2",
        "scope": "2019 only: TRAIN_FIT (2019-01..10) + TRAIN_STOP (2019-11..12). VALIDATION/TEST never read; "
                 "stability claims do NOT extend to 2020 schema changes (Decision B1 = Option B).",
        "inputs": {k: {"file": p.name, "sha256_from_matrix_manifest": mm["files"][p.name]["sha256"]} for k, p in paths.items()},
        "gold_release_id": mm["gold_release_id"], "rows": {"fit": int(is_fit.sum()), "stop": int((~is_fit).sum())},
        "months": MONTHS, "feature_count": len(features),
        "thresholds": {"csi": CSI_THRESHOLD, "auc_sign_dev": AUC_SIGN_DEV, "auc_sign_months": AUC_SIGN_MONTHS,
                       "strength_slope_max": STRENGTH_SLOPE_MAX, "strength_drop_min": STRENGTH_DROP_MIN,
                       "min_class_rows_for_auc": MIN_CLASS_ROWS, "priority": PRIORITY + ["STABLE_2019"]},
        "class_counts": {k: len(v) for k, v in classes.items()}, "classes": classes, "features": features,
    })


def render_md(r: dict) -> str:
    f = {x["feature"]: x for x in r["features"]}
    L = ["# P0.1 — Độ phủ thời gian & Concept Drift của 134 biến Gold W4 rev1", "",
         f"> **Phạm vi: chỉ năm 2019** (`TRAIN_FIT` 2019-01..10 + `TRAIN_STOP` 2019-11..12; {r['rows']['fit']:,} + {r['rows']['stop']:,} dòng). "
         "Không đọc VALIDATION/TEST; kết luận 'ổn định' KHÔNG cam kết cho thay đổi schema năm 2020 (Quyết định B1 = Phương án B).", "",
         "## Tổng hợp phân loại (ưu tiên không chồng lấn)", "", "| Lớp | Số biến |", "| --- | ---: |"]
    L += [f"| {k} | {r['class_counts'].get(k, 0)} |" for k in r["thresholds"]["priority"]]
    L += ["", f"Tổng: {r['feature_count']}/134 biến. Ngưỡng do Coder chọn: " + ", ".join(f"`{k}={v}`" for k, v in r["thresholds"].items() if k != "priority"), ""]
    for cls in r["thresholds"]["priority"][:-1]:
        names = r["classes"].get(cls, [])
        if not names:
            continue
        L += [f"## {cls} ({len(names)})", "", "| Biến | cov sớm 01–09 | cov STOP | null | CSI | AUC slope/th | cờ phụ |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        for n in names:
            x = f[n]
            fmt = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
            L.append(f"| `{n}` | {fmt(x['informative_coverage_early_2019_01_09'])} | {fmt(x['informative_coverage_train_stop'])} | {fmt(x['null_rate_pooled'])} | {fmt(x['csi_fit_vs_stop'])} | {fmt(x['auc_slope_per_month'])} | {', '.join(x['secondary_flags'])} |")
        L.append("")
    L += ["## Chuỗi 12 tháng của nhóm thuế D08 (informative_coverage)", "", "| Biến | " + " | ".join(m[5:] for m in r["months"]) + " |", "| --- |" + " ---: |" * 12]
    for n in [k for k in f if k.startswith("tax_") or k == "has_tax_records"]:
        L.append(f"| `{n}` | " + " | ".join(f"{f[n]['monthly'][m]['informative_coverage']:.3f}" for m in r["months"]) + " |")
    L += ["", "Chi tiết 134 biến × 12 tháng (null_rate, oov_rate, informative_coverage, AUC) nằm trong file JSON cùng tên."]
    return "\n".join(L) + "\n"


def main() -> int:
    from credit_risk.gold.pit_scanner import get_peak_working_set_bytes

    t0 = time.time()
    lock = json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))
    manifest = (REPO_ROOT / lock["gold_rev1"]["manifest_path"]).resolve()
    gold_dir = manifest.parent
    matrix_dir = gold_dir.parents[3] / "03_gold" / "model_matrices" / "v5_rev1"
    report = run(matrix_dir, gold_dir)
    report["runtime_seconds"] = round(time.time() - t0, 1)
    report["peak_working_set_gb"] = round(get_peak_working_set_bytes() / 1024**3, 3)
    out = REPO_ROOT / "reports" / "audits"
    out.mkdir(parents=True, exist_ok=True)
    (out / "p0_feature_temporal_coverage.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "p0_feature_temporal_coverage.md").write_text(render_md(report), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("feature_count", "class_counts", "runtime_seconds", "peak_working_set_gb")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
