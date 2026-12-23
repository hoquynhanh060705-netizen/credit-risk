#!/usr/bin/env python3
"""Build frontend/src/data/researchSnapshot.ts from SHA-256-pinned audit JSONs (SPEC-UI-E08-E10-WORKFLOW-V1.2, WS2/WS3, U7).

    .venv\\Scripts\\python.exe scripts/build_ui_research_snapshot.py          # (re)write the snapshot
    .venv\\Scripts\\python.exe scripts/build_ui_research_snapshot.py --check  # exit 1 if the file differs from a fresh build

Every source is verified fail-closed against the pin below AND against its candidate manifest's file_inventory (when one exists).
Output is deterministic (no timestamps), so tests/unit/test_ui_research_snapshot.py can compare it byte for byte.
The snapshot is research / SIMULATION_ONLY data for the frontend only; credit_risk.api never reads it (G12).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = "frontend/src/data/researchSnapshot.ts"
SPEC_ID = "SPEC-UI-E08-E10-WORKFLOW-V1.2"

# path -> (sha256, candidate manifest holding the same pin, or None when no manifest pins the file)
SOURCES: dict[str, tuple[str, str | None]] = {
    "reports/benchmarks/challenger_v5_3way_audit.json": ("d962a48cd75b00a8c745338095a9c3e6286cd85542c479a1c5c6146cb7a7d1a4", None),
    "reports/experiments/e01_catboost_audit.json": ("", "docs/handoffs/cr_e01_catboost_candidate.json"),
    "reports/experiments/e03_grand_ensemble_audit.json": ("", "docs/handoffs/cr_e03_grand_ensemble_candidate.json"),
    "reports/experiments/e05_ensemble_audit.json": ("", "docs/handoffs/cr_e05_ensemble_candidate.json"),
    "reports/experiments/e06_e07_sequence_audit.json": ("", "docs/handoffs/cr_e06_e07_sequence_candidate.json"),
    "reports/experiments/p2_e09_bureau_depth2_audit.json": ("", "docs/handoffs/cr_p2_e09_bureau_depth2_candidate.json"),
    "reports/experiments/e08_hetero_gnn_audit.json": ("", "docs/handoffs/cr_e08_hetero_gnn_candidate.json"),
    "reports/experiments/e10_skew_fix_and_routing_audit.json": ("", "docs/handoffs/cr_e10_skew_fix_and_routing_candidate.json"),
    "models/challenger_v5/hetero_gnn/sample_case_property_graph.json": ("", "docs/handoffs/cr_e08_hetero_gnn_candidate.json"),
    "models/challenger_v5/e10_routing/routing_policy_e10.json": ("", "docs/handoffs/cr_e10_skew_fix_and_routing_candidate.json"),
    # SPEC-UI-POLISH-AUTH-GRAPH-V1.1 WS-GRAPH: 4 VALIDATION ego-graphs from scripts/extract_e08_sample_graphs.py (no candidate manifest pins it)
    "models/challenger_v5/hetero_gnn/ui_sample_graphs.json": ("d6a4a3e8f69d1599e0ea61d0529270b1166b5e0106941a64aa2b976cba1db61c", None),
    # One-shot Lockbox TEST (DEC-FINAL-TEST-001): sealed manifest (af3e1ec), Phase 5B report (62d1243), post-hoc shift tables (461e3f0)
    "reports/lockbox/test_predictions_manifest.json": ("9f6ef63cb1b0c4a8a7054c3475a3b473442d3c3bfb9deeb9fa7fe93c7d5f13da", None),
    "reports/lockbox/lockbox_final_report.json": ("79b5bf490d905baf9927acc0da944d74ea354b194aa6cc5e19847faf3c75cf83", None),
    "reports/lockbox/posthoc_shift_diagnostic.json": ("7139fab653d29d582563469369245e8e9743ee37fffa8a1338cc90d8e9eec3aa", None),
    "reports/experiments/v5_sr11_7_clean_audit.json": ("", "docs/handoffs/cr_v5_sr11_7_clean_candidate.json"),
    # SPEC-WEB-UI-WAVE2-PA-A-V3 Slice 2C: committed output of scripts/build_e08_economic_benchmark.py (VALIDATION 01-03/2020, no manifest pins it)
    "reports/benchmarks/e08_economic_cutoff_benchmark.json": ("6cf45bc28a1b20ba9462c9781af1c5c16ba1d53f192d866dba7154b7a1b46f05", None),
}
SAMPLE_GRAPHS = "models/challenger_v5/hetero_gnn/ui_sample_graphs.json"
LOCKBOX_REPORT = "reports/lockbox/lockbox_final_report.json"
LOCKBOX_MANIFEST = "reports/lockbox/test_predictions_manifest.json"
POSTHOC = "reports/lockbox/posthoc_shift_diagnostic.json"
SR_AUDIT = "reports/experiments/v5_sr11_7_clean_audit.json"
E10_AUDIT = "reports/experiments/e10_skew_fix_and_routing_audit.json"
ECON = "reports/benchmarks/e08_economic_cutoff_benchmark.json"
# These pins are the committed git blob SHA-256 (CRLF -> LF before hashing), so they hold on any core.autocrlf setting.
EOL_NORMALIZED = frozenset({LOCKBOX_MANIFEST, LOCKBOX_REPORT, POSTHOC, ECON})
SHIFT_MONTHS = ["2019-11", "2019-12", "2020-01", "2020-02", "2020-03", "2020-04", "2020-05", "2020-06", "2020-07", "2020-08", "2020-09", "2020-10"]

# The 6 Lockbox streams: (stream id in the report, Vietnamese label, where its VALIDATION metrics live). VALIDATION numbers come from the
# locked audits; SR11-7 recorded only a VALIDATION ROC-AUC sanity check (DEC-EXP-009), so its other VALIDATION cells stay empty.
LOCKBOX_STREAMS: list[tuple[str, str, tuple[str, ...]]] = [
    ("v5_clean_platt", "V5 Clean + Platt (đang phục vụ API)", ("ladder", "v5_platt")),
    ("v5_sr11_7_clean_platt", "V5-SR11-7-Clean + Platt", ("sr11_7",)),
    ("p2_e09_ens_p2_tabm", "P2/E09 ens_p2_tabm", ("ladder", "p2_ens_tabm")),
    ("e08_ens_p2_gnn_tabm", "E08 ens_p2_gnn_tabm", ("ladder", "e08_ens")),
    ("e10_ens_e10_static", "E10 ens_e10_static", (E10_AUDIT, "metrics", "ens_e10_static", "validation")),
    ("e10_ens_e10_gated_lr", "E10 ens_e10_gated_lr", ("ladder", "e10_gated")),
]

# SPEC-UI-POLISH-AUTH-GRAPH-V1.1 WS-COMPARATOR (M6): the 6 representative generations, each bound to ONE ladder id (metrics are read from the ladder,
# never typed by hand). (generation, ladder id, Vietnamese title, technical code, ladder id of the stepping stone shown as a note or None)
GENERATIONS: list[tuple[int, str, str, str, str | None]] = [
    (1, "champion_a", "Mô hình Chuẩn cũ", "Champion A", None),
    (2, "v5_platt", "LightGBM 134 biến + Hiệu chuẩn", "V5 Clean + Platt", None),
    (3, "e05_ensemble", "Kết hợp Mạng Nơ-ron Bảng (V5 + TabM)", "E05 V5 + TabM", None),
    (4, "ens_seq_tabm", "Phân tích Chuỗi Lịch sử Vay (GRU + TabM)", "ens_seq_tabm", None),
    (5, "p2_ens_tabm", "Lịch sử Tín dụng 2 Tầng (Bureau Depth-2)", "ens_p2_tabm", None),
    (6, "e10_gated", "Đồ thị Mạng Tín dụng & Phân luồng", "ens_e10_gated_lr", "e08_ens"),
]

# id, label, family, status, source, JSON path to {roc_auc, pr_auc, log_loss}, lesson (Vietnamese, shown in the UI)
LADDER: list[tuple[str, str, str, str, str, tuple[str, ...], str]] = [
    ("champion_a", "Champion A", "GBDT", "BASELINE", "reports/benchmarks/challenger_v5_3way_audit.json", ("metrics", "champion_a"),
     "Mô hình gốc 108 biến legacy; mốc so sánh của toàn bộ chặng nghiên cứu."),
    ("v5_platt", "Challenger V5 Clean + E02 Platt", "GBDT", "LIVE_SERVING", "reports/experiments/e03_grand_ensemble_audit.json",
     ("baselines", "v5_platt_e02", "validation"), "134 biến Gold W4 PIT; mô hình duy nhất đang phục vụ qua API."),
    ("e01_catboost_decay", "E01 CatBoost (decay 3 tháng)", "GBDT", "RESEARCH", "reports/experiments/e01_catboost_audit.json",
     ("runs", "cb_decay_3m_seed42", "metrics", "validation"), "Kết quả âm tính: CatBoost không vượt LightGBM V5 nhưng đa dạng hóa ensemble."),
    ("e01_catboost_uniform", "E01 CatBoost (đồng trọng số, 3 seed)", "GBDT", "RESEARCH", "reports/experiments/e01_catboost_audit.json",
     ("cb_uniform_3seed_avg", "validation"), "Bỏ trọng số thời gian cho AUC nhỉnh hơn nhưng vẫn dưới V5."),
    ("e04_tabm", "E04 TabM (trung bình 3 seed)", "Deep Tabular", "RESEARCH", "reports/experiments/e05_ensemble_audit.json",
     ("baselines", "tabm_3seed_avg", "validation"), "Mạng nơ-ron bảng vượt nhẹ V5 khi đứng riêng."),
    ("e05_ensemble", "E05 Ensemble V5 + TabM", "Ensemble", "RESEARCH", "reports/experiments/e05_ensemble_audit.json",
     ("candidates", "track1_logit_stack", "validation"), "Ghép GBDT và mạng nơ-ron trên thang logit."),
    ("e03_grand", "E03 Grand Ensemble", "Ensemble", "RESEARCH", "reports/experiments/e03_grand_ensemble_audit.json",
     ("candidates", "e03_grand__logit_stack", "validation"), "Thêm họ mô hình nhưng không thêm tín hiệu: bằng chứng bão hòa."),
    ("e06_gru", "E06 Sequence GRU", "Sequence", "RESEARCH", "reports/experiments/e06_e07_sequence_audit.json",
     ("metrics", "lgbm_e06", "validation"), "Chuỗi hồ sơ vay trước (OOF GRU) mang tín hiệu mới."),
    ("e07_coles", "E07 CoLES (tự giám sát)", "Sequence", "RESEARCH", "reports/experiments/e06_e07_sequence_audit.json",
     ("metrics", "lgbm_e07", "validation"), "Kết quả âm tính: biểu diễn tự giám sát kém hơn GRU có giám sát."),
    ("ens_seq_tabm", "ens_seq_tabm (kỷ lục cụm E06/E07)", "Ensemble", "RESEARCH", "reports/experiments/e06_e07_sequence_audit.json",
     ("metrics", "ens_seq_tabm", "validation"), "Kỷ lục trước P2: chuỗi + TabM."),
    ("p2_lgbm_seq", "P2/E09 Bureau Depth-2 (lgbm_p2_seq)", "GBDT", "RESEARCH", "reports/experiments/p2_e09_bureau_depth2_audit.json",
     ("metrics", "lgbm_p2_seq", "validation"), "188 triệu dòng lịch sử trả nợ tín dụng: bước nhảy lớn nhất."),
    ("p2_ens_tabm", "P2/E09 ens_p2_tabm", "Ensemble", "RESEARCH", "reports/experiments/p2_e09_bureau_depth2_audit.json",
     ("metrics", "ens_p2_tabm", "validation"), "Ensemble trên nền Depth-2."),
    ("e08_full", "E08 HeteroEgoGNN (lgbm_p2_e08_full)", "Graph", "RESEARCH", "reports/experiments/e08_hetero_gnn_audit.json",
     ("phase3", "metrics", "lgbm_p2_e08_full", "validation"), "Đồ thị hợp đồng dị thể (GATv2) bổ sung quan hệ giữa hồ sơ."),
    ("e08_ens", "E08 ens_p2_gnn_tabm", "Ensemble", "RESEARCH", "reports/experiments/e08_hetero_gnn_audit.json",
     ("phase3", "metrics", "ens_p2_gnn_tabm", "validation"), "Ghép GBDT, TabM và GNN."),
    ("e10_no_emb", "E10 Skew Fix (lgbm_e10_no_emb)", "Graph", "POST_PROBE", "reports/experiments/e10_skew_fix_and_routing_audit.json",
     ("metrics", "lgbm_e10_no_emb", "validation"), "Bỏ 5 cột embedding lệch giữa lúc huấn luyện và lúc suy luận."),
    ("e10_gated", "E10 Gated LR (ens_e10_gated_lr)", "Ensemble", "POST_PROBE", "reports/experiments/e10_skew_fix_and_routing_audit.json",
     ("metrics", "ens_e10_gated_lr", "validation"), "Trọng số stack đổi theo chế độ đồ thị. Thử nghiệm mở rộng (số liệu hậu kiểm thăm dò): AUC cao nhất nhưng PR-AUC thấp hơn E08."),
]


def sha256(path: Path, eol_normalized: bool = False) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if eol_normalized else data).hexdigest()


def verify_sources(root: Path) -> dict[str, str]:
    """Fail-closed: every source must match its pin; a manifest-backed pin must equal the manifest's file_inventory entry."""
    out = {}
    for rel, (pin, manifest) in SOURCES.items():
        actual = sha256(root / rel, rel in EOL_NORMALIZED)
        if manifest is not None:
            inv = json.loads((root / manifest).read_text(encoding="utf-8"))["file_inventory"]
            expected = inv.get(rel, {}).get("sha256")
            if expected is None:
                raise RuntimeError(f"{rel} is not in {manifest}")
        else:
            expected = pin
        if actual != expected:
            raise RuntimeError(f"{rel}: SHA-256 {actual} != pinned {expected}")
        out[rel] = actual
    return out


def _get(obj: Any, path: tuple[str, ...]) -> Any:
    for k in path:
        obj = obj[k]
    return obj


def _r(x: float | None, nd: int = 6) -> float | None:
    return None if x is None else round(float(x), nd)


def period_band(month: str) -> str:
    """Band by calendar month (G15: no holdout split name in scripts/). 2020-04 mixes VALIDATION (01-09/04) and the Lockbox TEST (10-30/04)."""
    if month <= "2019-12":
        return "TRAIN_STOP"
    if month <= "2020-03":
        return "VALIDATION"
    return "BOUNDARY_VAL_TEST" if month == "2020-04" else "LOCKBOX_TEST"


def build_monthly_shift(post: dict[str, Any]) -> list[dict[str, Any]]:
    """12 months 2019-11 -> 2020-10 from the post-hoc shift tables (no number is computed here, only rescaled to %)."""
    mon = post["monthly"]
    if sorted(mon) != SHIFT_MONTHS or sum(v["rows"] for v in mon.values()) != sum(v["rows"] for v in post["by_split"].values()):
        raise RuntimeError("posthoc monthly table does not cover exactly 2019-11..2020-10 or disagrees with by_split rows")
    return [{"month": m, "period_band": period_band(m), "rows": mon[m]["rows"], "n_pos": mon[m]["n_pos"],
             "default_rate_pct": _r(mon[m]["dr"] * 100, 4), "v5_auc": _r(mon[m]["v5"]["auc"]), "e08_auc": _r(mon[m]["e08"]["auc"]),
             "sr_auc": _r(mon[m]["sr"]["auc"])} for m in SHIFT_MONTHS]


def build_economic(bench: dict[str, Any]) -> dict[str, Any]:
    if bench["status"] != "SIMULATION_ONLY" or bench["serving_api_bound"] is not False:
        raise RuntimeError(f"{ECON} must be SIMULATION_ONLY and not serving-bound")
    return {k: v for k, v in bench.items() if k != "sources"}  # input SHAs stay in the pinned JSON itself


def build_lockbox(js: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The pre-registered one-shot TEST result next to each stream's locked VALIDATION metrics (no number is computed here)."""
    rep, man, post = js[LOCKBOX_REPORT], js[LOCKBOX_MANIFEST], js[POSTHOC]
    prim = rep["results"]["primary"]
    if (man["split"] != rep["split"] or man["rows"] != prim["rows"] or man["labels_read"] != 0
            or post["by_split"][rep["split"]]["rows"] != prim["rows"]):
        raise RuntimeError("Lockbox report, Phase 5A manifest and post-hoc tables disagree")

    def val(src: tuple[str, ...]) -> dict[str, float | None]:
        if src[0] == "ladder":
            m = by_id[src[1]]
        elif src[0] == "sr11_7":
            m = {"roc_auc": js[SR_AUDIT]["gates"]["G2_validation_roc_auc_gt_0.70"]["validation_roc_auc"], "pr_auc": None, "log_loss": None}
        else:
            m = _get(js[src[0]], src[1:])
        return {k: _r(m[k]) for k in ("roc_auc", "pr_auc", "log_loss")}

    streams = []
    for sid, label, src in LOCKBOX_STREAMS:
        s = prim["streams"][sid]
        streams.append({"id": sid, "label": label, "validation": val(src),
                        "test": {"roc_auc": _r(s["ranking"]["roc_auc"]), "pr_auc": _r(s["ranking"]["pr_auc"]),
                                 "log_loss": _r(s["calibration_frozen"]["log_loss"]), "mean_weekly_gini": _r(s["weekly"]["mean_gini"]),
                                 "theil_sen_slope": _r(s["weekly"]["theil_sen_slope"]), "n_weeks": s["weekly"]["n_weeks"]}})
    conf = prim["confirmatory"]
    keep = ("model", "reference", "auc_a", "auc_b", "auc_diff", "se", "margin", "p_one_sided", "p_holm", "reject_h0")
    gate = prim["q2_business_gate"]
    mono = man["monotonicity_x_test"]
    dec = {m: post["deciles"][m] for m in ("v5", "e08")}
    ratio_v5 = dec["v5"]["rate_ratio_test_over_val"]
    ch = rep["champion_a_historical"]
    return {
        "decision": rep["decision"], "spec_id": rep["spec_id"], "label": "LOCKBOX TEST", "rows": prim["rows"], "n_pos": prim["n_pos"],
        "default_rate": _r(prim["default_rate"]), "date_min": prim["date_min"], "date_max": prim["date_max"],
        "family_size": conf["family_size"], "alpha": conf["alpha"],
        "verdict": rep["verdict"],
        "confirmatory": {q: {k: conf[q][k] for k in keep} for q in ("Q1", "Q2")},  # unrounded: p_holm is ~1e-131
        "q2_gate": {"delta_pr_auc": _r(gate["pr_auc"]["delta_pr_auc"]), "ci_95_low": _r(gate["pr_auc"]["ci_95_low"]), "ci_95_high": _r(gate["pr_auc"]["ci_95_high"]),
                    "n_boot": gate["pr_auc"]["n_boot"], "margin": -0.005, "pass": gate["pass"],
                    "monotonicity_violations": mono["violations"], "monotonicity_pairs": mono["pairs"]},
        "streams": streams,
        "champion_a": {"label": ch["label"], "validation_roc_auc": by_id["champion_a"]["roc_auc"], "validation_pr_auc": by_id["champion_a"]["pr_auc"],
                       "test_roc_auc": _r(ch["test"]["ROC_AUC"]), "test_pr_auc": _r(ch["test"]["PR_AUC"]), "test_log_loss": _r(ch["test"]["LOG_LOSS"])},
        "shift": {"default_rate_validation": _r(dec["v5"]["dr_val"]), "default_rate_test": _r(dec["v5"]["dr_test"]),
                  "composition_pct": {m: _r(d["composition_pct"], 4) for m, d in dec.items()}, "rate_pct": {m: _r(d["rate_pct"], 4) for m, d in dec.items()},
                  "v5_rate_ratio_top_decile": _r(ratio_v5[-1], 4), "v5_rate_ratio_d1_d6": [_r(min(ratio_v5[:6]), 4), _r(max(ratio_v5[:6]), 4)]},
        "monthly_shift": build_monthly_shift(post),
        "monthly_shift_note_vi": ("Tháng 04/2020 là tháng giao: 01–09/04 thuộc VALIDATION, 10–30/04 thuộc LOCKBOX TEST, nên tỷ lệ vỡ nợ và ROC-AUC "
                                  "của tháng này là số gộp hai tập. Số liệu theo tháng là bảng chẩn đoán hậu kiểm, không phải kiểm định đăng ký trước."),
    }


def build_snapshot(root: Path = REPO_ROOT) -> dict[str, Any]:
    shas = verify_sources(root)
    js = {rel: json.loads((root / rel).read_text(encoding="utf-8")) for rel in SOURCES}
    ladder = []
    for mid, label, family, status, src, path, lesson in LADDER:
        m = _get(js[src], path)
        ladder.append({"id": mid, "label": label, "family": family, "status": status, "roc_auc": _r(m["roc_auc"]), "pr_auc": _r(m["pr_auc"]),
                       "log_loss": _r(m["log_loss"]), "source": src, "lesson": lesson})
    g = js["models/challenger_v5/hetero_gnn/sample_case_property_graph.json"]
    pol = js["models/challenger_v5/e10_routing/routing_policy_e10.json"]
    e10 = js["reports/experiments/e10_skew_fix_and_routing_audit.json"]
    h3a = e10["h3a"]["ens_e10_gated_lr"]
    keep = ("router", "capacity", "routed", "auto_roc_auc", "wrong_decision_rate", "auto_approve_bad_rate", "routed_bad_rate", "auc_signal_to_wrong")
    sla = e10["h3b_prime"]
    by_id = {m["id"]: m for m in ladder}
    pick = lambda m: {k: m[k] for k in ("id", "status", "roc_auc", "pr_auc", "log_loss")}  # noqa: E731
    generations = [{"generation": n, "title": title, "code": code, **pick(by_id[mid]), "stepping_stone": pick(by_id[stone]) if stone else None}
                   for n, mid, title, code, stone in GENERATIONS]
    sg = js[SAMPLE_GRAPHS]
    return {
        "spec_id": SPEC_ID,
        "sources": shas,
        "ladder": ladder,
        "generations": generations,
        "graph": {"case_id": g["case_id"], "nodes": g["nodes"], "relationships": g["relationships"], "cypher_preview": g["cypher_preview"]},
        "sampleGraphs": {"spec_id": sg["spec_id"], "status": sg["status"], "serving_api_bound": sg["serving_api_bound"], "selection_rules": sg["selection_rules"],
                         "parity": sg["parity"], "cases": sg["cases"]},
        "routing": {
            "status": pol["status"], "score_source": pol["score_source"], "model_id": pol["model_id"], "serving_api_bound": pol["serving_api_bound"],
            "label": e10["label"], "tau_reject": _r(pol["tau_reject"]), "n_mature": h3a["n_mature"],
            "zones": {cap: {"approve_below": _r(z["AUTO_APPROVE"]["pd_lt"]), "reject_above": _r(z["AUTO_REJECT"]["pd_gt"])} for cap, z in pol["zones_by_capacity"].items()},
            "no_routing": {k: _r(h3a["no_routing"][k]) for k in ("auto_roc_auc", "wrong_decision_rate", "auto_approve_bad_rate")},
            "routers": [{k: (_r(r[k]) if isinstance(r[k], float) else r[k]) for k in keep} for r in h3a["rows"]],
        },
        "warnings": {
            "sla": {"target_bad_rate": sla["target_bad_rate"], "prior_train_stop": _r(sla["prior_train_stop"]), "prior_validation_mature": _r(sla["prior_validation_mature"]),
                    "global": {k: _r(sla["global"][k]) for k in ("bad_rate", "ci95_low", "ci95_high")} | {"violation": sla["global"]["violation"]},
                    "months_in_violation": sorted(m for m, v in sla["by_month"].items() if v["violation"]), "months": sorted(sla["by_month"])},
            "epistemic": {"lr_deviance": _r(e10["h3c"]["lr_deviance"], 2), "lr_p_value": _r(e10["h3c"]["lr_p_value"], 4),
                          "ood_auroc": {k: _r(v["auroc_disagreement"], 4) for k, v in e10["h3c"]["ood"].items()}},
            "week0": {m: {k: _r(v[k]) for k in ("ols_slope", "theil_sen_slope", "slope_without_week0", "week0_gini")}
                      for m, v in e10["h4_slope_sensitivity"].items() if m in ("ens_p2_gnn_tabm", "ens_e10_gated_lr")},
        },
        "lockbox_test": build_lockbox(js, by_id),
        "economic_benchmark": build_economic(js[ECON]),
    }


def render(snapshot: dict[str, Any]) -> str:
    head = ["// AUTO-GENERATED by scripts/build_ui_research_snapshot.py -- do not edit by hand.",
            f"// {SPEC_ID}: research / SIMULATION_ONLY data for ModelEvolutionSection and ResearchLabView only (G12: never used for live scoring).",
            "// lockbox_test: the one-shot DEC-FINAL-TEST-001 result, read-only (no model, threshold or champion changes after it).",
            "// economic_benchmark: SIMULATION_ONLY 4-model cut-off benchmark on VALIDATION 01-03/2020 (scripts/build_e08_economic_benchmark.py).",
            "// Sources (SHA-256, verified fail-closed; the V5 3-way benchmark is pinned here because no candidate manifest pins it;",
            "// the 3 reports/lockbox pins and the economic benchmark pin are the committed git blobs, hashed with CRLF -> LF):"]
    head += [f"//   {rel}  {sha}" for rel, sha in snapshot["sources"].items()]
    body = json.dumps(snapshot, indent=2, ensure_ascii=False)
    return "\n".join(head) + "\n\nexport const RESEARCH_SNAPSHOT = " + body + " as const;\n\nexport type ResearchSnapshot = typeof RESEARCH_SNAPSHOT;\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="do not write; exit 1 if the committed file is stale")
    args = p.parse_args()
    text = render(build_snapshot())
    out = REPO_ROOT / OUT
    if args.check:
        same = out.exists() and out.read_text(encoding="utf-8") == text
        print("snapshot up to date" if same else "snapshot STALE: re-run scripts/build_ui_research_snapshot.py")
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(text):,} bytes, {len(SOURCES)} pinned sources)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
