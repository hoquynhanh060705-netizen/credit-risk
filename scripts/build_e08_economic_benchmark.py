#!/usr/bin/env python3
"""Offline 4-model economic cut-off benchmark on 01-03/2020 VALIDATION (SPEC-WEB-UI-WAVE2-PA-A-V3 section 3.1, Slice 2C).

    .venv\\Scripts\\python.exe scripts/build_e08_economic_benchmark.py          # (re)write the JSON
    .venv\\Scripts\\python.exe scripts/build_e08_economic_benchmark.py --check  # exit 1 if the committed JSON differs from a fresh build

Champion A -> V5 Clean + Platt -> P2/E09 LightGBM -> E08 Hybrid, each scored on the same 222,681 cases of the 3 full months.
Same rule as the Slice 2A API simulator: order (pd ASC, case_id ASC), keep k = (N * r + 50) // 100, amounts at LGD = 1.
Every input is SHA-256 verified fail-closed; amounts come from the same float64 Gold d03_profile table the API serves (X_validation_v2 is float32: cross-check only). VALIDATION only; output is SIMULATION_ONLY research data, never read by credit_risk.api.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = "reports/benchmarks/e08_economic_cutoff_benchmark.json"
SPEC_ID = "SPEC-WEB-UI-WAVE2-PA-A-V3"
MATRIX_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1"
# Serving amount source (repository.py tbl_dual_validation): float64, whereas the V5 matrix stores the same column as float32.
RELEASE_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "foundation" / "releases" / "GREL_20261118_foundation_w4_rev1"
PROFILE = "feature_tables/d03_profile/validation.parquet"
PROFILE_SHA256 = "1ecb1437b396984ee35aa74e66788cab7b5184389b66537e6e73b65586a51f39"  # = gold_release_manifest.json (checked at run time)
MONTHS = ("2020-01", "2020-02", "2020-03")
GRID = tuple(range(50, 101, 5))
N_VALIDATION = 226_794

# id, label, prediction parquet, score column, row filter (column, value) or None, sha256 pin ("" = read it from the manifest), manifest
MODELS: list[tuple[str, str, str, str, tuple[str, str] | None, str, str | None]] = [
    # Pin = model_run_manifest.json / models/champion_a/verification.json; the file stacks 3 models, serving reads only 'lightgbm' (repository.py)
    ("champion_a", "Champion A", "data/processed/model_runs/20261005T185700_73caf4be66/predictions_validation.parquet", "y_score",
     ("model", "lightgbm"), "c7e25506ca30eb98cd02e1e43dd8763030a76bdfa18d92f78435433f8ccdf01a", None),
    ("v5_clean_platt", "V5 Clean + Platt", "models/challenger_v5/calibrated/predictions_validation_calibrated.parquet", "y_prob_platt",
     None, "", "docs/handoffs/cr_e02_calibration_candidate.json"),
    ("p2_lgbm_seq", "P2/E09 LightGBM (Depth-2)", "models/challenger_v5/depth2/predictions_validation_lgbm_p2_seq.parquet", "y_score",
     None, "", "docs/handoffs/cr_p2_e09_bureau_depth2_candidate.json"),
    ("e08_ens_p2_gnn_tabm", "E08 Hybrid (GATv2 + TabM + ghép mô hình)", "models/challenger_v5/hetero_gnn/predictions_validation_ens_p2_gnn_tabm.parquet",
     "y_score", None, "", "docs/handoffs/cr_e08_hetero_gnn_candidate.json"),
]
# Gold V5 matrix pins (SPEC-V5-SR11-7-CLEAN-V1 section 1 = src/credit_risk/models/v5_sr11_7_clean.py SPEC_INPUT_SHA256)
GOLD_PINS = {
    "X_validation_v2.parquet": "af89a3da68455aaa3ddc64091e4763caf5346307335a1e29dc7396447c85db7f",
    "y_validation_v2.parquet": "b4d1324803e3067610e3b1c8feb802b584d1c9c4303d1fdc921e1a8c973068f6",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, rel: str, pin: str, manifest: str | None) -> str:
    if manifest is not None:
        pin = json.loads((REPO_ROOT / manifest).read_text(encoding="utf-8"))["file_inventory"].get(rel, {}).get("sha256", "")
        if not pin:
            raise RuntimeError(f"{rel} is not pinned in {manifest}")
    actual = sha256(path)
    if actual != pin:
        raise RuntimeError(f"{rel}: SHA-256 {actual} != pinned {pin}")
    return actual


def load_inputs() -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """One frame (case_id, ym, y, amt, pd_<model>) over the 226,794 VALIDATION cases; every input SHA-verified, join is 1:1."""
    sources: dict[str, dict[str, Any]] = {}
    for name, pin in GOLD_PINS.items():
        sources[f"gold/model_matrices/v5_rev1/{name}"] = {"sha256": verify(MATRIX_DIR / name, name, pin, None)}
    rel_manifest = json.loads((RELEASE_DIR / "gold_release_manifest.json").read_text(encoding="utf-8"))
    if json.dumps(rel_manifest).count(PROFILE_SHA256) != 1:
        raise RuntimeError(f"{PROFILE} pin is not the one in GREL_20261118_foundation_w4_rev1/gold_release_manifest.json")
    sources[f"gold/releases/GREL_20261118_foundation_w4_rev1/{PROFILE}"] = {
        "sha256": verify(RELEASE_DIR / PROFILE, PROFILE, PROFILE_SHA256, None), "column": "requested_credit_amount"}
    y = pd.read_parquet(MATRIX_DIR / "y_validation_v2.parquet", columns=["case_id", "target", "date_decision"])
    x = pd.read_parquet(MATRIX_DIR / "X_validation_v2.parquet", columns=["case_id", "requested_credit_amount"])
    prof = pd.read_parquet(RELEASE_DIR / PROFILE, columns=["case_id", "requested_credit_amount"]).rename(columns={"requested_credit_amount": "amt"})
    df = y.merge(prof, on="case_id", how="inner", validate="1:1").merge(x, on="case_id", how="inner", validate="1:1")
    if len(df) != N_VALIDATION or len(y) != N_VALIDATION or len(x) != N_VALIDATION or len(prof) != N_VALIDATION:
        raise RuntimeError(f"Gold y / X / d03_profile do not join 1:1 on {N_VALIDATION} VALIDATION cases")
    both = df["amt"].notna() & df["requested_credit_amount"].notna()
    if (df["amt"].isna() != df["requested_credit_amount"].isna()).any() or             (df.loc[both, "amt"].astype(np.float32) != df.loc[both, "requested_credit_amount"].astype(np.float32)).any():
        raise RuntimeError("d03_profile requested_credit_amount differs from the V5 matrix column beyond float32 rounding")
    df = df.drop(columns="requested_credit_amount").rename(columns={"target": "y"})
    df["ym"] = df["date_decision"].astype(str).str.slice(0, 7)
    for mid, _, rel, col, flt, pin, manifest in MODELS:
        sources[rel] = {"sha256": verify(REPO_ROOT / rel, rel, pin, manifest), "column": col}
        cols = ["case_id", "y_true", col] + ([flt[0]] if flt else [])
        p = pd.read_parquet(REPO_ROOT / rel, columns=cols)
        if flt:
            p = p[p[flt[0]] == flt[1]]
            sources[rel]["filter"] = f"{flt[0]} == '{flt[1]}'"
        if len(p) != N_VALIDATION or p["case_id"].duplicated().any():
            raise RuntimeError(f"{rel}: {len(p)} rows (expected {N_VALIDATION} unique case_id)")
        m = df[["case_id", "y"]].merge(p, on="case_id", how="left", validate="1:1")
        if m[col].isna().any() or (m["y_true"].astype(np.int64) != m["y"].astype(np.int64)).any():
            raise RuntimeError(f"{rel}: missing score or label mismatch against Gold y_validation_v2")
        df[f"pd_{mid}"] = m[col].to_numpy(np.float64)
    return df, sources


def curve(case_id: np.ndarray, pd_arr: np.ndarray, y: np.ndarray, amt: np.ndarray) -> list[dict[str, Any]]:
    """Identical arithmetic and rounding to CaseDataRepository._compute_cutoff_simulation (Slice 2A), on the 5% grid."""
    n, total_defaults = int(case_id.size), int(y.sum())
    total_exposure, total_loss = float(amt.sum()), float((amt * y).sum())
    order = np.lexsort((case_id, pd_arr))  # primary key pd, tie-break case_id
    p, yy, a = pd_arr[order], y[order], amt[order]
    c_def, c_amt, c_el, c_loss = np.cumsum(yy), np.cumsum(a), np.cumsum(a * p), np.cumsum(a * yy)
    pts = []
    for r in GRID:
        k = (n * r + 50) // 100
        kept_def, kept_loss = int(c_def[k - 1]), float(c_loss[k - 1])
        pts.append({
            "retention_pct": r, "pd_cutoff": round(float(p[k - 1]), 6), "kept_cases": k, "rejected_cases": n - k,
            "kept_defaults": kept_def, "caught_defaults": total_defaults - kept_def,
            "bad_capture_rate_pct": round((total_defaults - kept_def) / total_defaults * 100.0, 4),
            "kept_default_rate_pct": round(kept_def / k * 100.0, 4),
            "kept_exposure": round(float(c_amt[k - 1]), 2), "rejected_exposure": round(total_exposure - float(c_amt[k - 1]), 2),
            "kept_el_lgd1": round(float(c_el[k - 1]), 2), "kept_actual_loss_lgd1": round(kept_loss, 2),
            "avoided_actual_loss_lgd1": round(total_loss - kept_loss, 2),
        })
    return pts


def share(part: float, whole: float, eps: float) -> float | None:
    """part / whole in %, or None when the V5 -> E08 gain is ~0 (r = 100%: nothing is rejected, nothing to attribute)."""
    return None if whole <= eps else round(part / whole * 100.0, 4)


def attribution(curves: dict[str, list[dict[str, Any]]], total_loss: float) -> dict[str, Any]:
    eps = 1e-9 * total_loss
    rows = []
    for v5, p2, e08 in zip(curves["v5_clean_platt"], curves["p2_lgbm_seq"], curves["e08_ens_p2_gnn_tabm"]):
        dl_p2 = p2["avoided_actual_loss_lgd1"] - v5["avoided_actual_loss_lgd1"]
        dl_all = e08["avoided_actual_loss_lgd1"] - v5["avoided_actual_loss_lgd1"]
        dc_p2 = p2["caught_defaults"] - v5["caught_defaults"]
        dc_all = e08["caught_defaults"] - v5["caught_defaults"]
        rows.append({
            "retention_pct": v5["retention_pct"],
            "v5_to_e08_extra_avoided_loss_lgd1": round(dl_all, 2), "v5_to_p2_extra_avoided_loss_lgd1": round(dl_p2, 2),
            "p2_to_e08_extra_avoided_loss_lgd1": round(dl_all - dl_p2, 2),
            "v5_to_e08_extra_caught_defaults": dc_all, "v5_to_p2_extra_caught_defaults": dc_p2, "p2_to_e08_extra_caught_defaults": dc_all - dc_p2,
            "p2_share_of_avoided_loss_pct": share(dl_p2, dl_all, eps), "p2_share_of_bad_capture_pct": share(dc_p2, dc_all, 0.5),
        })

    def rng(key: str) -> dict[str, Any]:
        vals = [(r[key], r["retention_pct"]) for r in rows if r["retention_pct"] <= 95 and r[key] is not None]
        lo, hi = min(vals), max(vals)
        return {"min_pct": lo[0], "min_at_retention_pct": lo[1], "max_pct": hi[0], "max_at_retention_pct": hi[1]}

    return {
        "path": ["v5_clean_platt", "p2_lgbm_seq", "e08_ens_p2_gnn_tabm"],
        "points": rows,
        "range_50_95": {"p2_share_of_avoided_loss_pct": rng("p2_share_of_avoided_loss_pct"), "p2_share_of_bad_capture_pct": rng("p2_share_of_bad_capture_pct")},
        "note_vi": ("Phần V5 → P2 là giá trị của dữ liệu lịch sử tín dụng 2 tầng (Depth-2) trên một mô hình LightGBM thuần "
                    "(không cần PyTorch, giữ được TreeSHAP và ràng buộc đơn điệu SR 11-7). Phần P2 → E08 là phần tăng thêm của toàn bộ kiến trúc "
                    "E08 Hybrid (GATv2 + TabM + ghép mô hình), không quy riêng cho mạng đồ thị GNN. Tỷ trọng không phụ thuộc giả định LGD; "
                    "ở mốc giữ lại 100% không từ chối hồ sơ nào nên tỷ trọng không xác định (null)."),
    }


def build() -> dict[str, Any]:
    df, sources = load_inputs()
    df = df[df["ym"].isin(MONTHS)].reset_index(drop=True)
    if df["amt"].isna().any():
        raise RuntimeError("null requested_credit_amount in the 3 full months")
    case_id = df["case_id"].to_numpy(np.int64)
    y = df["y"].to_numpy(np.float64)
    amt = df["amt"].to_numpy(np.float64)
    total_loss = float((amt * y).sum())
    curves = {mid: curve(case_id, df[f"pd_{mid}"].to_numpy(np.float64), y, amt) for mid, *_ in MODELS}
    return {
        "spec_id": SPEC_ID,
        "status": "SIMULATION_ONLY",
        "serving_api_bound": False,
        "split": "VALIDATION",
        "months": list(MONTHS),
        "total_cases": int(case_id.size),
        "total_defaults": int(y.sum()),
        "null_credit_amount": 0,
        "total_exposure": round(float(amt.sum()), 2),
        "total_actual_loss_lgd1": round(total_loss, 2),
        "default_lgd": 0.45,
        "retention_grid_pct": list(GRID),
        "retention_rule": "k = (N * r + 50) // 100; order (pd ASC, case_id ASC)",
        "amount_unit": "requested_credit_amount (float64, Gold d03_profile = serving source) at LGD = 1; scale by the LGD assumption",
        "sources": sources,
        "models": [{"id": mid, "label": label, "points": curves[mid]} for mid, label, *_ in MODELS],
        "attribution": attribution(curves, total_loss),
        "ranking_note_vi": "Chỉ xếp hạng bằng vỡ nợ thực tế (tỷ lệ bắt nợ xấu, tổn thất thực tế tránh được); EL dự kiến là ước tính riêng theo hiệu chỉnh từng mô hình, không dùng để xếp hạng.",
        "selection_bias_note_vi": "Tính trên danh mục đã giải ngân trong lịch sử (selection bias): không biết kết quả của hồ sơ từng bị từ chối, nên tỷ lệ giữ lại không phải tỷ lệ phê duyệt thực tế.",
        "readonly_policy_note_vi": "SIMULATION_ONLY, chỉ đọc (DEC-FINAL-TEST-001): chỉ 3 tháng đủ ngày 01–03/2020 của VALIDATION; không đổi ngưỡng, mô hình hay mô hình phục vụ API (V5 Clean + Platt).",
    }


def render(data: dict[str, Any]) -> str:
    """Indented JSON with each grid point on one line (flat dicts: no nested braces), so it stays small and diffable."""
    text = json.dumps(data, indent=1, ensure_ascii=False)
    return re.sub(r'\{\s*"retention_pct"[^{}]*\}', lambda m: re.sub(r"\n\s*", "", m.group(0)), text) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if the committed JSON is stale")
    args = ap.parse_args()
    text = render(build())
    out = REPO_ROOT / OUT
    if args.check:
        same = out.exists() and out.read_text(encoding="utf-8") == text
        print("benchmark up to date" if same else "benchmark STALE: re-run scripts/build_e08_economic_benchmark.py")
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(text.encode('utf-8')):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
