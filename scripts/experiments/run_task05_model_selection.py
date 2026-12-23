"""TASK 05 runner (SPEC-TASK05-MODEL-SELECTION-V3, DEC-EXP-016): synthesis of STORED evidence. No fit, no scoring, no parquet.

Usage:  python scripts/experiments/run_task05_model_selection.py [--smoke]
--smoke runs the same pipeline and the self-contained invariance check into a temporary directory; it never touches the main outputs.
The main run happens once: it refuses to overwrite an existing results.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))

from credit_risk.evaluation import decision_analysis as DA  # noqa: E402
from credit_risk.evaluation import model_selection as M  # noqa: E402

SPEC_ID = "SPEC-TASK05-MODEL-SELECTION-V3"
PLAN = "docs/plans/plan_task05_model_selection.md"
APPROVED_PLAN_SHA256 = "392c410f6eee0df1b35d1c0239fc69a2b1e5e699226f0afc406f994b7eb3e918"  # Human approval 2026-12-10
AUTHORITY = "DEC-EXP-016"
OUT = "reports/experiments/task05_model_selection"
CANDIDATE = "docs/handoffs/cr_task05_model_selection_candidate.json"
CODE_FILES = ["src/credit_risk/evaluation/model_selection.py", "scripts/experiments/run_task05_model_selection.py", PLAN, "DECISIONS.md"]
R_PATH_CODE_FILES = ["tests/unit/test_model_selection.py"]  # set R by path name: never read, not even to hash
SEED = 20261210
USS_CAP_GB = 1.0
RUNTIME_CAP_S = 900

_X, _M = "reports/experiments/", "models/challenger_v5/"
_B3 = _X + "task03b_ext_multimodel/tables/"
_T4 = _X + "task04_decision_analysis/tables/"
INPUTS: dict[str, tuple[str, str]] = {
    "I1": ("docs/research/EVIDENCE_RECONCILIATION_R03.md", "7ee79928742316d57e71ad1d6fd50796abb5dd6c35e4a088f4fa474b49d8ee25"),
    "I2": (_B3 + "common_ranking.csv", "42721c5cd590b7c6b74b98f2f80ecfc31ddcdd23d9b213ce878dab16282406bc"),
    "I3": (_B3 + "common_probability.csv", "43a4fb6f65f92d9672697352f1af574b9206e083290d22bef2249ced5c47c0ce"),
    "I4": (_B3 + "bootstrap_model_ci.csv", "58f3e6484c9a9d80c240ce50cd5517ca8914ba1a68c152d16bca608f832fb864"),
    "I5": (_B3 + "pairs_primary.csv", "7e3a8dd55ae6bfeb164490811cf8084a04740de3f0ba6294a4855060b11ef535"),
    "I6": (_B3 + "psi_core.csv", "4ddfe492b5cd77f146297be66202c3b5abe62a924c2e86fe594c9bb0742afbbc"),
    "I7": (_B3 + "monthly_core.csv", "52500fb46b52334f527e4c12762311b0adf1b092a9db22539b8aa8e1af234413"),
    "I8": (_B3 + "weekly_core.csv", "4e71a8781f828a6f5383bf5e1960b1b2ad0197b4cbc585fc2b89bf494d837e34"),
    "I9": (_B3 + "tabm_seed_sensitivity.csv", "9cf2ccf40d335eb4647bff947a7507cae0a517e354fcb7543058d8d05d9c4c7d"),
    "I10": (_X + "task03d/tables/f1_seed_aggregate.csv", "07ad7852a5af89f0a1071a6e5a9e426250c83d0d75be728d1e66bf3c022835bf"),
    "I11": (_T4 + "ws6_equal_volume.csv", "59b0b8700546583e00b149194602cf93f34604b3c661faf04e9960021d2113e7"),
    "I12": (_T4 + "ws6_pd_policy.csv", "359209a84336df06d3f87cf482aba61bfd7adddf747f314b7c7b93d475b11c17"),
    "I13": (_T4 + "ws6_bootstrap.csv", "62bb287888b1721a685b339d55cc488c836124c889f32136c21840da4d34dddb"),
    "I14": (_T4 + "ws1_seed_actions.csv", "c8f3d2dbb64460cdd99d1f9185aa2215111a66e99287194d6ddb452bd6cd129f"),
    "I15": (_M + "feature_list.json", "ad865b0d5396b869c3c55d856a64ee9871ede1a04e09f06f26cc621420e6be2d"),
    "I16": (_M + "sr11_7_clean/feature_list.json", "6cb5e99d3d20b4a44173244471db1a8640117388b80db152265004ed8038509f"),
    "I17": (_M + "sr11_7_clean/monotone_constraints.json", "c4427b3d1e91540a4bad74c64ad22fe7d2a1f8fbc3d680a758bd9f5fb457ee9b"),
    "I18": (_M + "pit_remediation/B/feature_list.json", "87a3e74db474120764132cb2767499b50229e75d3a2ea19dee8820a2184fe0f3"),
    "I19": (_M + "pit_remediation/B_R/feature_list.json", "4d26aee2651c52457e116ec0c82110340861f026a23ff3a82ec0201101091f06"),
    "I20": (_M + "pit_remediation/C/feature_list.json", "8fab00b4b14b3dfbeb46432d5ac2078ade3a490b762266599bb2ad8bb8a6a843"),
    "I21": ("docs/plans/plan_r_p0_02_pit_remediation.md", "bb5c4d94fb59cbe611deb6179a1fcb2a0fa2c3148fb8cf58e957abc51691c0e1"),
    "I22": (_B3 + "pairs_secondary.csv", "300eaae87804e414919b8084b83f02c496f65902b5cd2e0454e75f6e30139085"),
    "I23": (_M + "calibrated/calibrator_params.json", "01aa15dc0921980867199b88dafde754b348e0339689138e42f217de42265121"),
    "I24": (_M + "sr11_7_clean/calibrator_params.json", "26a282644d6081da4356e5d7b35d18a04a7241c8cebbd5885e3eb7e11107d635"),
    "I25": (_M + "pit_remediation/B/calibrator_params.json", "005fbfbb830719c66ad7ae55fda9130a4235d61bc1a8e4d9f7f617cba1c610c1"),
    "I26": (_M + "pit_remediation/B_R/calibrator_params.json", "8d2a121c378abf43716719c416d36efe7dcc708ab1f4573121e3b4d7bfd56f02"),
    "I27": (_M + "pit_remediation/C/calibrator_params.json", "f7153c89fe2fde8c6c93a8ae2f198136d85190659b6a2e3fac7c6e0d773e6b11"),
    "I28": (_M + "ensemble/ensemble_params.json", "1f613769caa2a65dcf2d71d78d77638476514177b7d5b7c313497534d030e95c"),
    "I29": (_M + "depth2/selected_p2_model.json", "0ba8f9f96cfb1ee5bcf58473d736d4c3a61185a370f187ecc91013769218848d"),
    "I30": (_M + "hetero_gnn/selected_e08_model.json", "6d026d1a68bbdf4c60ec14905160254c1c8fbec84650d23c1d626c6ecfed9f7f"),
    "I31": (_M + "e10_routing/selected_e10_model.json", "8f9b711f6fc285f3e56cccbe28b3f656ac8fcd8e3e8eb1f71a83c117d2848cb4"),
    "I32": (_M + "e10_routing/gated_lr_e10.json", "a5b1e71b7927f3d76a9b592ea6714f12de461e56ea4c905c492d11ff54d820de"),
    "I33": (_M + "tabm/tabm_metrics.json", "414b1e5eba5d5224a6faaa9d1c07721b619930e9f4af3f8e269f153145fcea37"),
    "I34": (M.E03_PLAN_PATH, "1ae688030266735bb7986a32abfe7f5a1ca43c03556ede00d04b7d2e62b4a0b1"),
}
# Read for anchored tokens only; not pinned because closeout edits them (their SHA at run time goes into results.json).
TOKEN_SOURCES = {"PROJECT_STATE": "PROJECT_STATE.md", "DECISIONS": "DECISIONS.md", "CODEMAP": "CODEMAP.md",
                 "KB": "docs/knowledge/CREDIT_RISK_RESEARCH_KNOWLEDGE_BASE.md"}
# (name, source, heading, line prefix, substring, heading_is_prefix)
TOKENS = [
    ("T-SERVE", "PROJECT_STATE", "## Trạng thái theo mảng", "| API / Frontend |", "`800/800` `error=0`", False),
    # The rest of this heading names the quarantined split, which G15 forbids in scripts/. The DEC id is unique, so match on it.
    ("T-BATCH", "DECISIONS", "## DEC-FINAL-TEST-001 - ", "- Approval evidence:", "6/6 streams × 2 splits", True),
    ("T-NO-TORCH", "DECISIONS", "## DEC-API-004 - PA-A Business-Utility Serving Architecture (Per-Case PIT Credit History CSR, Two-Layer Reason Codes & Role-Aware Queue)",
     "  3. ", "zero research tokens/PyTorch in", False),
    ("T-REPLAY", "CODEMAP", '## 3. Vùng Cấm & Quy Tắc An Toàn ("DO NOT TOUCH" & Governance Gates)', "3. ", "đọc điểm Champion offline từ", False),
    ("T-E03", "I34", "## 1. Hai nhánh ghép mô hình (fit 100% trên `TRAIN_STOP`)", None, None, False),
    ("T-G1", "KB", "## KR-01. Bài toán thực tế và mô hình hóa toán học", "#### KF-01-02 · ", "LIMITATION — Không có định nghĩa target và horizon", False),
    ("T-G2", "PROJECT_STATE", "## Trạng thái theo mảng", "| API / Frontend |", "chưa có bộ trích xuất đặc trưng khi nhận hồ sơ mới", False),
    ("T-G3", "PROJECT_STATE", "## Trạng thái theo mảng", "| Monitoring / MLOps |", "Runtime lịch Airflow/alert **IMPLEMENTED_UNVERIFIED**", False),
    ("T-G4", "PROJECT_STATE", "## Rủi ro mở (đăng ký 21/11/2026, TASK-P0-READONLY-AUDIT-20261121)", "- **R-P0-02",
     "không có kiểm định độc lập mới cho các candidate", False),
    ("T-G5", "I1", "## C. Trạng thái PIT chuẩn hóa", "| I1 |", "Không có availability timestamp", False),
    ("T-G6", "I1", "## C. Trạng thái PIT chuẩn hóa", "| I4 |", "Không còn tập đánh giá sạch", False),
]

# §5.1 registration order (not a ranking)
CANDIDATES = ["v5_platt", "sr11_7_platt", "B", "B_R", "C", "tabm_avg3", "e05_logit_stack_t1", "lgbm_p2_seq", "ens_p2_tabm", "lgbm_p2_e08_full",
              "e08_ens_p2_gnn_tabm", "ens_e10_static", "ens_e10_gated_lr"]
REFERENCES = ["naive", "lr_legacy", "champion_a_legacy", "v5_raw"]
SERVING = "v5_platt"
D3_STREAMS = {"v5_clean_platt": "v5_platt", "v5_sr11_7_clean_platt": "sr11_7_platt", "p2_e09_ens_p2_tabm": "ens_p2_tabm",
              "e08_ens_p2_gnn_tabm": "e08_ens_p2_gnn_tabm", "e10_ens_e10_static": "ens_e10_static", "e10_ens_e10_gated_lr": "ens_e10_gated_lr"}
FEATURE_LIST_INPUT = {"v5_platt": "I15", "sr11_7_platt": "I16", "B": "I18", "B_R": "I19", "C": "I20"}
SINGLE_BOOSTER = {"sr11_7_platt", "B", "B_R", "C"}  # §5.4
IF3 = {"tabm_avg3", "e05_logit_stack_t1", "lgbm_p2_seq", "ens_p2_tabm", "lgbm_p2_e08_full", "e08_ens_p2_gnn_tabm", "ens_e10_static", "ens_e10_gated_lr"}
BATCH_PARITY = {"v5_platt", "sr11_7_platt", "ens_p2_tabm", "e08_ens_p2_gnn_tabm", "ens_e10_static", "ens_e10_gated_lr"}
TREE_FAMILY = {"sr11_7_platt", "B", "B_R", "C", "lgbm_p2_seq", "lgbm_p2_e08_full"}
TAX_FEATURES = ["has_tax_records", "tax_record_count", "tax_employer_pmt_mean", "tax_employer_pmt_max", "tax_employer_distinct_count"]
R_P0_02 = ["applications_past_30d", "static_client_applications_30d", "static_rejected_applications_9m", "static_previous_rejected_credit_amount"]

# metric -> (input id, source column, evidence class of TASK 04: E computed from labels/scores, A depends on assumptions)
METRIC_SOURCE = {
    "roc_auc": ("I2", "roc_auc", "E"), "ap": ("I2", "ap", "E"),
    "mode_r_bad_rate_approved": ("I11", "bad_rate_approved", "E"), "mode_r_capture_decline_review": ("I11", "capture_decline_review", "E"),
    "ece": ("I3", "ece", "E"), "abs_mean_pd_minus_rate": ("I3", "mean_pd_minus_rate", "E"),
    "psi": ("I6", "psi", "E"), "max_abs_gap_month": ("I7", "gap_abs", "E"),
    "mode_p_utility": ("I12", "utility_per_case", "A"), "mode_r_utility_base": ("I11", "utility_per_case_base", "A"),
    **{f"mode_r_utility_{k}": ("I11", f"utility_per_case_{k}", "A") for k in ("lgd0.30_m0.02", "lgd0.30_m0.10", "lgd0.60_m0.02", "lgd0.60_m0.10")},
}
REPRESENTATIVES = [(f, r) for f in M.FAMILIES for r in M.DEFAULT_CONFIG[f]]
PRIMARY = {f: M.DEFAULT_CONFIG[f][0] for f in M.FAMILIES}


class Blocked(Exception):
    pass


class PeakUss:
    """Peak USS of this single process, sampled every 0.2 s."""

    def __init__(self) -> None:
        self.peak, self._stop = 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        me = psutil.Process()
        while not self._stop.is_set():
            self.peak = max(self.peak, me.memory_full_info().uss)
            self._stop.wait(0.2)

    def __enter__(self) -> "PeakUss":
        self.peak = psutil.Process().memory_full_info().uss
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    @property
    def gb(self) -> float:
        return self.peak / 1024 ** 3


READS: set[str] = set()


def read_input(rel: str) -> bytes:
    M.guard_input(rel)
    READS.add(rel)
    return (REPO_ROOT / rel).read_bytes()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def worktree_status() -> set[str]:
    proc = subprocess.run(["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"], cwd=REPO_ROOT, check=True, capture_output=True)
    return {e for e in proc.stdout.decode("utf-8").split("\0") if e}


def plan_limits(plan_text: str) -> str:
    section = plan_text.split("\n## 10. Giới hạn diễn giải", 1)[1].split("\n## 11.", 1)[0]
    items = [line for line in section.split("\n") if re.match(r"\d+\. ", line)]
    if len(items) != 11:
        raise Blocked(f"plan §10 has {len(items)} items, expected 11")
    return "\n".join(items)


# ================================================================ preflight and load
def preflight() -> tuple[dict[str, bytes], dict[str, str], str]:
    plan = (REPO_ROOT / PLAN).read_bytes().replace(b"\r\n", b"\n")
    if sha(plan) != APPROVED_PLAN_SHA256:
        raise Blocked(f"AC-0: plan canonical SHA-256 {sha(plan)} != approved")
    raw: dict[str, bytes] = {}
    for key, (rel, pin) in INPUTS.items():
        raw[key] = read_input(rel)
        if sha(raw[key]) != pin:
            raise Blocked(f"AC-0: SHA-256 mismatch for {key} {rel}")
    texts = {name: read_input(rel).decode("utf-8-sig").replace("\r\n", "\n") for name, rel in TOKEN_SOURCES.items()}
    dec = texts["DECISIONS"].split(f"\n## {AUTHORITY} ", 1)
    section = dec[1].split("\n## ", 1)[0] if len(dec) == 2 else ""
    if APPROVED_PLAN_SHA256 not in section or "- Status: ACCEPTED" not in section:
        raise Blocked(f"AC-0: {AUTHORITY} is not recorded as ACCEPTED with the approved plan SHA")
    return raw, texts, plan_limits(plan.decode("utf-8"))


def load(raw: dict[str, bytes], texts: dict[str, str]) -> dict[str, Any]:
    def text(key: str) -> str:
        return raw[key].decode("utf-8-sig").replace("\r\n", "\n")

    def rows(key: str) -> list[dict[str, str]]:
        return list(csv.DictReader(io.StringIO(text(key))))

    def doc(key: str) -> Any:
        return json.loads(text(key))

    all_texts = {**texts, "I1": text("I1"), "I34": text("I34")}
    tokens = {name: M.find_anchored(all_texts[src], head, prefix, sub, heading_is_prefix=is_prefix)
              for name, src, head, prefix, sub, is_prefix in TOKENS}
    d1 = {r["model_id"]: r for r in M.parse_md_table(text("I1"), "### D.1. VALIDATION")}
    d3 = {D3_STREAMS[r["stream"]]: r for r in M.parse_md_table(text("I1"), "### D.3. TEST (Lockbox") if r["stream"] in D3_STREAMS}
    gap: dict[str, float] = {}
    for r in rows("I7"):
        if r["split"] == "validation":
            gap[r["model"]] = max(gap.get(r["model"], 0.0), abs(float(r["gap_abs"])))
    unresolved_line = [line for line in text("I21").split("\n") if line.startswith("| UNRESOLVED | 18 |")]
    if len(unresolved_line) != 1:
        raise Blocked("I21: the UNRESOLVED row is not unique")
    fit_sources = {f"I{i}": doc(f"I{i}") for i in range(23, 34)}
    fit_sources |= {"I34_sha256": sha(raw["I34"]), "T-E03": tokens["T-E03"]["status"] == "FOUND"}
    return {
        "d1": d1, "d3": d3,
        "ranking": {r["model"]: r for r in rows("I2") if r["split"] == "validation"},
        "prob": {r["model"]: r for r in rows("I3") if r["split"] == "validation"},
        "ci_boot": rows("I4"),
        "pairs": rows("I5") + rows("I22"),
        "psi": {r["model"]: float(r["psi"]) for r in rows("I6") if r["psi"]},
        "gap": gap,
        "weekly": {r["model"]: float(r["ols_slope"]) for r in rows("I8") if r["split"] == "validation"},
        "tabm_seed": rows("I9"), "v5_seed": rows("I10"), "seed_actions": rows("I14"),
        "eq": {r["model_id"]: r for r in rows("I11") if r["policy"] == "review_0.20" and r["split"] == "validation"},
        "pdp": {r["model_id"]: float(r["utility_per_case"]) for r in rows("I12") if r["policy"] == "analytic_base_K0.20" and r["split"] == "validation"},
        "mode_r_boot": rows("I13"),
        "features": {m: doc(k) for m, k in FEATURE_LIST_INPUT.items()},
        "serving_features": doc("I15"),
        "monotone": {"sr11_7_platt": len(doc("I17")["plus_one_features"])},
        "unresolved": re.findall(r"`([A-Za-z0-9_]+)`", unresolved_line[0].split("|")[-2]),
        "fit_sources": fit_sources, "fit_specs": dict(M.FIT_SPLIT_SPECS),
        "registry": {m: {"serving": m == SERVING, "single_booster": m in SINGLE_BOOSTER, "if3": m in IF3, "batch_parity": m in BATCH_PARITY,
                         "treeshap": "IMPLEMENTED" if m == SERVING else "SAME_TREE_FAMILY_NOT_IMPLEMENTED" if m in TREE_FAMILY else "NOT_AVAILABLE"}
                     for m in CANDIDATES},
        "tokens": tokens,
    }


def relabel(d: dict[str, Any], alias: dict[str, str]) -> dict[str, Any]:
    """Rename candidates everywhere they act as a key; references keep their names."""
    a = lambda m: alias.get(m, m)
    out = dict(d)
    for key in ("d3", "ranking", "prob", "psi", "gap", "weekly", "eq", "pdp", "features", "monotone", "fit_specs", "registry"):
        out[key] = {a(m): v for m, v in d[key].items()}
    out["d1"] = {a(m): {**v, "model_id": a(m)} for m, v in d["d1"].items()}
    out["pairs"] = [{**r, "a": a(r["a"]), "b": a(r["b"])} for r in d["pairs"]]
    out["mode_r_boot"] = [{**r, "model_id": a(r["model_id"])} for r in d["mode_r_boot"]]
    out["ci_boot"] = [{**r, "model": a(r["model"])} for r in d["ci_boot"]]
    return out


def metric_value(d: dict[str, Any], model: str, metric: str) -> float | None:
    source, column, _ = METRIC_SOURCE[metric]
    if source == "I6":
        return d["psi"].get(model)
    if source == "I7":
        return d["gap"].get(model)
    if source == "I12":
        return d["pdp"].get(model)
    table = {"I2": "ranking", "I3": "prob", "I11": "eq"}[source]
    row = d[table].get(model)
    if row is None or not row.get(column):
        return None
    return abs(float(row[column])) if metric == "abs_mean_pd_minus_rate" else float(row[column])


def metric_v(d: dict[str, Any], model: str, metric: str) -> str:
    """§5.6: the level of the metric's source, not of the model row."""
    source = METRIC_SOURCE[metric][0]
    if source in ("I2", "I3"):
        return d["d1"][model]["V"]
    return "VERIFIED" if source == "I7" else "REPORTED"


def epsilons(d: dict[str, Any]) -> dict[str, float]:
    auc = [1.96 * float(r["se_helper_6dp"]) for r in d["pairs"] if r["metric"] == "delta_auc" and r["helper_precision_ok"] == "True"]
    ece = [(float(r["ci_high"]) - float(r["ci_low"])) / 2 for r in d["ci_boot"] if r["metric"] == "ece" and r["ci_valid"] == "True"]
    out = {"roc_auc": float(np.median(auc)), "ece": float(np.median(ece))}
    for metric, name in M.MODE_R_METRIC.items():
        out[metric] = float(np.median([(float(r["ci_high"]) - float(r["ci_low"])) / 2 for r in d["mode_r_boot"] if r["metric"] == name]))
    return out


# ================================================================ pipeline S1-S6 (in memory)
def leaders_and_seconds(values: dict[str, float], direction: int) -> tuple[list[str], list[str]]:
    if not values:
        return [], []
    best = max(direction * v for v in values.values())
    leaders = [m for m, v in values.items() if direction * v == best]
    rest = {m: v for m, v in values.items() if m not in leaders}
    if not rest:
        return leaders, []
    second = max(direction * v for v in rest.values())
    return leaders, [m for m, v in rest.items() if direction * v == second]


def annotate(d: dict[str, Any], cells: dict, members: list[str], rep: M.Rep, eps: dict[str, float], serving: str) -> list[dict[str, Any]]:
    """Leader vs runner-up on one metric. The annotation never changes a front, a label or the gap class."""
    values = {m: cells[m][rep.metric] for m in members if cells[m][rep.metric] is not None}
    if len(values) < 2:
        return []
    leaders, seconds = leaders_and_seconds(values, rep.direction)
    if len(leaders) > 1:
        return [{"metric": rep.metric, "kind": "TIED_LEADERS", "model_a": "|".join(pair), "model_b": "", "delta": 0.0, "ci_delta": None,
                 "ci_low": None, "ci_high": None, "ci_source": "", "eps": eps.get(rep.metric), "annotation": "TIED"}
                for pair in combinations(leaders, 2)]
    a, out = leaders[0], []
    tables = {"pairs": d["pairs"], "mode_r": d["mode_r_boot"], "mode_r_reference": serving}
    for b in seconds:
        delta = values[a] - values[b]
        ci = M.match_pair_ci(a, b, rep.metric, tables)
        bounds = (ci["ci_low"], ci["ci_high"]) if ci else None
        out.append({"metric": rep.metric, "kind": "LEADER_VS_SECOND", "model_a": a, "model_b": b, "delta": delta,
                    "ci_delta": ci["delta"] if ci else None, "ci_low": bounds[0] if bounds else None, "ci_high": bounds[1] if bounds else None,
                    "ci_source": ci["source"] if ci else "", "eps": eps.get(rep.metric),
                    "annotation": M.uncertainty_annotation(delta, bounds, eps.get(rep.metric))})
    return out


def run_pipeline(data: dict[str, Any], order: list[str], alias: dict[str, str]) -> dict[str, Any]:
    d = relabel(data, alias)
    cands = [alias.get(m, m) for m in order]
    reg, d1, tokens = d["registry"], d["d1"], d["tokens"]
    serving = next(m for m in cands if reg[m]["serving"])
    found = {k: v["status"] == "FOUND" for k, v in tokens.items()}
    cells = {m: {metric: metric_value(d, m, metric) for metric in METRIC_SOURCE} for m in cands + REFERENCES}
    ccells = {m: cells[m] for m in cands}
    levels = lambda m: {"V": d1[m]["V"], "L": d1[m]["L"], "P": d1[m]["P"]}
    derived = lambda m: {"V": "REPORTED", "L": d1[m]["L"], "P": d1[m]["P"]}
    tables: dict[str, list[dict[str, Any]]] = {}

    # ---- S2 facts needed by S1
    fit, compat, effort, batch, validity, gates, gates_b = {}, {}, {}, {}, {}, {}, {}
    serving_features = set(d["serving_features"])
    for m in cands:
        fit[m] = M.read_fit_split(m, d["fit_sources"], d["fit_specs"])
        features = d["features"].get(m)
        subset = features is not None and set(features) <= serving_features
        if reg[m]["serving"] and found["T-SERVE"]:
            compat[m], effort[m] = "SERVING", "IF-0"
        elif reg[m]["single_booster"] and subset:
            compat[m], effort[m] = "COMPATIBLE_NOT_INTEGRATED", "IF-1"
        else:
            compat[m] = "NOT_COMPATIBLE"
            effort[m] = "IF-2" if reg[m]["single_booster"] else "IF-3" if reg[m]["if3"] else "UNASSIGNED"
        batch[m] = "EVIDENCED" if reg[m]["batch_parity"] and found["T-BATCH"] else "MISSING"

        def number(row: dict | None) -> dict[str, float | None]:
            return {k: float(row[k]) if row and row.get(k) else None for k in
                    ("log_loss", "brier", "ece", "mean_pd_minus_rate", "n_clipped_low", "n_clipped_high")}

        validity[m] = M.probability_validity(number(d["prob"].get(m)), number(d["prob"]["naive"]), fit[m]["value"])
        facts = {"v": d1[m]["V"], "p": d1[m]["P"], "note": d1[m]["Ghi chú"], "validity": validity[m]["status"]}
        gates[m] = M.evaluate_gates(facts)
        gates_b[m] = M.evaluate_gates(facts, retrospective=True)

    # ---- S1 evidence matrix
    evidence = []
    for m in cands + REFERENCES:
        is_candidate = m in ccells
        for family, rep in REPRESENTATIVES:
            source, column, kind = METRIC_SOURCE[rep.metric]
            value = cells[m][rep.metric]
            reason = "" if value is not None else "NOT_IN_WS6" if source in ("I11", "I12") else "NOT_IN_SOURCE_TABLE"
            evidence.append({"model_id": m, "row_type": "candidate" if is_candidate else "reference", "kind": "representative",
                             "criterion": rep.metric, "family": family, "direction": rep.direction, "value": "MISSING" if value is None else value,
                             "reason_code": reason, "source": f"{source}:{column}", "evidence": kind, "v_metric": metric_v(d, m, rep.metric),
                             "l_row": d1[m]["L"], "p_model": d1[m]["P"], "pit_class": d1[m]["Lớp PIT"]})
        if not is_candidate:
            continue
        features = d["features"].get(m)
        count = lambda names: "NOT_EVALUATED" if features is None else len(set(features) & set(names))
        lockbox = d["d3"].get(m)
        context = [
            ("test_auc_context", lockbox["ROC-AUC"] if lockbox else "MISSING", "" if lockbox else "NOT_IN_LOCKBOX", "I1:D.3", lockbox["V"] if lockbox else "—"),
            ("lockbox_role", lockbox["Vai trò Lockbox"] if lockbox else "NOT_IN_LOCKBOX", "", "I1:D.3", lockbox["V"] if lockbox else "—"),
            ("n_tax_time_proxy", count(TAX_FEATURES), "", "feature list", "REPORTED"),
            ("n_r_p0_02", count(R_P0_02), "", "feature list", "REPORTED"),
            ("n_unresolved_18", count(d["unresolved"]), "", "feature list + I21", "REPORTED"),
            ("n_outside_serving_set", "NOT_EVALUATED" if features is None else len(set(features) - serving_features), "", "feature list + I15", "REPORTED"),
            ("n_monotone_constraints", d["monotone"].get(m, "NOT_EVALUATED"), "", "I17", "REPORTED"),
            ("prob_map_fit_split", "|".join(fit[m]["value"]) if fit[m]["value"] else "MISSING", fit[m]["reason_code"] or "", fit[m]["source"], "REPORTED"),
            ("current_compatibility", compat[m], "", "§5.4", "REPORTED"),
            ("integration_effort", effort[m], "", "§5.4", "REPORTED"),
            ("batch_parity", batch[m], "" if batch[m] == "EVIDENCED" else "NOT_IN_SOURCE_TABLE", "T-BATCH", "REPORTED"),
            ("treeshap", reg[m]["treeshap"], "", "R03 §F", "REPORTED"),
            ("weekly_gini_slope", d["weekly"].get(m, "MISSING"), "" if m in d["weekly"] else "NOT_IN_SOURCE_TABLE", "I8", "REPORTED"),
        ]
        for criterion, value, reason, source, v in context:
            flag = "TAX_TIME_PROXY_DISCLOSED" if criterion == "n_tax_time_proxy" and isinstance(value, int) and value > 0 else ""
            evidence.append({"model_id": m, "row_type": "candidate", "kind": "context", "criterion": criterion, "family": "CONTEXT", "direction": "",
                             "value": value, "reason_code": reason or flag, "source": source, "evidence": "E" if criterion == "test_auc_context" else "L",
                             "v_metric": v, "l_row": d1[m]["L"], "p_model": d1[m]["P"], "pit_class": d1[m]["Lớp PIT"]})
    tables["evidence_matrix"] = evidence
    tables["missing_criteria"] = [{"model_id": r["model_id"], "row_type": r["row_type"], "kind": r["kind"], "criterion": r["criterion"],
                                   "family": r["family"], "reason_code": r["reason_code"], "source": r["source"], "V": r["v_metric"],
                                   "L": r["l_row"], "P": r["p_model"]} for r in evidence if r["value"] == "MISSING"]

    # ---- S2 gates, production gates, deployment dimensions
    global_gates = M.pe_global(found)
    pe_model = {m: {"PE-M1": "PASS" if d1[m]["P"] == "NOT_DETECTED" else "FAIL",
                    "PE-M2": "PASS" if all(s == "PASS" for s in gates[m].values()) else "FAIL",
                    "PE-M3": "PASS" if compat[m] == "SERVING" else "FAIL"} for m in cands}
    pe_list = M.production_eligible(global_gates, pe_model)
    gate_rows = []
    for m in cands:
        decisive = {"SP-1": (f"V={d1[m]['V']}", "I1:D.1"), "SP-2": (f"P={d1[m]['P']}", "I1:D.1"),
                    "SP-3": ("|".join(f"{k}={v}" for k, v in validity[m]["checks"].items()) or "fit split or metric missing", f"I3+{fit[m]['source']}"),
                    "SP-4": (f"POST-PROBE={'POST-PROBE' in d1[m]['Ghi chú']}", "I1:D.1"),
                    "PE-M1": (f"P={d1[m]['P']}", "I1:D.1"), "PE-M2": ("all SP gates", "gates"), "PE-M3": (f"CC={compat[m]}", "T-SERVE")}
        for gate, status in {**gates[m], **pe_model[m]}.items():
            token = tokens["T-SERVE"] if gate == "PE-M3" else None
            gate_rows.append({"model_id": m, "gate": gate, "status": status, "deciding_fact": decisive[gate][0], "source": decisive[gate][1],
                              "token_line": token["line"] if token else None, "token_line_sha256": token["line_sha256"] if token else "", **derived(m)})
    for i, (gate, status) in enumerate(global_gates.items(), start=1):
        token = tokens[f"T-G{i}"]
        gate_rows.append({"model_id": "ALL_CANDIDATES", "gate": gate, "status": status, "deciding_fact": token["status"], "source": f"T-G{i}",
                          "token_line": token["line"], "token_line_sha256": token["line_sha256"], "V": "REPORTED", "L": "—", "P": "—"})
    tables["gates"] = gate_rows
    tax_gate = {m: "MISSING" if m not in d["features"] else "FAIL" if set(d["features"][m]) & set(TAX_FEATURES) else "PASS" for m in cands}
    E_SP, E_B = M.eligible(gates), M.eligible(gates_b)
    alt = [{"config": "D2-B_RETROSPECTIVE", "model_id": m, **gates_b[m], "tax_gate": "NOT_APPLIED",
            "eligible": m in E_B, "flag": "PIT_CONFIRMED_DISCLOSED" if d1[m]["P"] == "CONFIRMED" else "", **derived(m)} for m in cands]
    alt += [{"config": "D2-A_PLUS_TAX_GATE", "model_id": m, **gates[m], "tax_gate": tax_gate[m],
             "eligible": m in E_SP and tax_gate[m] == "PASS", "flag": "", **derived(m)} for m in cands]
    tables["gates_alt_configs"] = alt
    tables["deployment_dimensions"] = [{"model_id": m, "current_compatibility": compat[m], "integration_effort": effort[m], "batch_parity": batch[m],
                                        "treeshap": reg[m]["treeshap"],
                                        "production_readiness": "PE_GATES_PASSED" if m in pe_list else "PE_GATES_NOT_PASSED", **derived(m)} for m in cands]
    tables["fit_split_provenance"] = [{"model_id": m, "prob_map_fit_split": "|".join(fit[m]["value"]) if fit[m]["value"] else "MISSING",
                                       "source": fit[m]["source"], "reason_code": fit[m]["reason_code"] or "", **derived(m)} for m in cands]

    # ---- S4 MCDA on the primary configuration, and the retrospective one
    def prototype(E: list[str], gate_map: dict) -> dict[str, Any]:
        info = M.evaluate_mcda(E, ccells, M.DEFAULT_CONFIG) if E else None
        L0 = M.select_core(E, ccells, M.DEFAULT_CONFIG)
        calls: list[int] = []

        def counted(es, cs, cfg):
            calls.append(1)
            return M.select_core(es, cs, cfg)

        gap = M.classify_gap(L0, gate_map, ccells, M.DEFAULT_CONFIG, select_fn=counted)
        return {"E": E, "info": info, "L0": L0, "gap": gap, "label": M.final_prototype_label(L0, gap["s5_class"]), "select_calls": len(calls)}

    main_cfg, retro = prototype(E_SP, gates), prototype(E_B, gates_b)

    # ---- S3 Pareto
    def front(members: list[str], reps: list[M.Rep]) -> set[str]:
        return M.pareto_front({m: [ccells[m][r.metric] for r in reps] for m in members}, [r.direction for r in reps]) if members else set()

    mode_r_base = next(r for r in M.DEFAULT_CONFIG["BUS"] if r.metric == "mode_r_utility_base")
    fronts: list[tuple[str, list[str], list[M.Rep]]] = [
        ("EMPIRICAL", cands, [PRIMARY["RANK"], PRIMARY["PROB"]]),
        ("SUBSET_STAB", [m for m in cands if ccells[m]["psi"] is not None], [PRIMARY["RANK"], PRIMARY["PROB"], PRIMARY["STAB"]]),
        ("SUBSET_MODE_R_BUS", [m for m in cands if ccells[m]["mode_r_utility_base"] is not None], [PRIMARY["RANK"], PRIMARY["PROB"], mode_r_base]),
    ]
    for name, run in (("PROTOTYPE_D2A", main_cfg), ("RETROSPECTIVE_D2B", retro)):
        fronts.append((name, run["E"], [PRIMARY[f] for f in run["info"]["scored"]] if run["info"] else []))
    # a dimension is used only when it is complete over the members; with none left the front is empty
    fronts = [(name, members, [r for r in reps if all(ccells[m][r.metric] is not None for m in members)]) for name, members, reps in fronts]
    pareto_rows, front_sets = [], {}
    for name, members, reps in fronts:
        front_sets[name] = front(members, reps) if reps else set()
        pareto_rows += [{"front": name, "dimensions": "|".join(r.metric for r in reps), "model_id": m, "on_front": m in front_sets[name], **derived(m)}
                        for m in members]
    tables["pareto"] = pareto_rows

    # ---- uncertainty annotations (separate from every decision)
    eps = epsilons(d)
    annotations = []
    for set_name, members in (("EMPIRICAL", cands), ("PROTOTYPE_D2A", E_SP)):
        for _, rep in REPRESENTATIVES:
            for row in annotate(d, ccells, members, rep, eps, serving):
                involved = row["model_a"].split("|") + ([row["model_b"]] if row["model_b"] else [])
                annotations.append({"set": set_name, **row, "V": "REPORTED",
                                    "L": M.min_level([d1[m]["L"] for m in involved], "L"), "P": M.min_level([d1[m]["P"] for m in involved], "P")})
    tables["uncertainty_annotations"] = annotations

    # ---- MCDA tables
    info = main_cfg["info"]
    reference_rows, sensitivity_rows = [], []
    if info and len(E_SP) >= 2 and info["scored"]:
        weight = 1 / len(info["scored"])
        for m in E_SP:
            for f in info["scored"]:
                rep = PRIMARY[f]
                reference_rows.append({"config": "D2-A", "model_id": m, "family": f, "representative": rep.metric, "direction": rep.direction,
                                       "raw_value": ccells[m][rep.metric], "z": info["reference"]["z"][f][m], "weight": weight,
                                       "score": info["reference"]["scores"][m], "rank": info["reference"]["ranks"][m], **derived(m)})
        for structure, s in info["structures"].items():
            for combo, alone, tied in zip(info["representative_combos"], s["alone"], s["tied"]):
                key = "|".join(f"{f}={metric}" for f, metric in combo)
                sensitivity_rows += [{"config": "D2-A", "structure": structure, "representative_combo": key, "model_id": m, "n_weights": s["n_weights"],
                                      "rank1_alone": alone[m], "rank1_tied": tied[m], "share_rank1_alone": alone[m] / s["n_weights"],
                                      "min_over_combos": None, **derived(m)} for m in E_SP]
            sensitivity_rows += [{"config": "D2-A", "structure": structure, "representative_combo": "ALL", "model_id": m,
                                  "n_weights": s["n_weights"] * len(s["alone"]), "rank1_alone": sum(c[m] for c in s["alone"]),
                                  "rank1_tied": sum(c[m] for c in s["tied"]), "share_rank1_alone": float(s["freq"][m]),
                                  "min_over_combos": float(s["min_r"][m]), **derived(m)} for m in E_SP]
    tables["mcda_reference"] = reference_rows
    tables["mcda_sensitivity"] = sensitivity_rows

    frame = pd.DataFrame({metric: [ccells[m][metric] for m in cands] for metric in METRIC_SOURCE}, dtype=float)
    correlation = []
    for (fa, ra), (fb, rb) in combinations(REPRESENTATIVES, 2):
        pair = frame[[ra.metric, rb.metric]].dropna()
        rho = pair[ra.metric].rank().corr(pair[rb.metric].rank()) if len(pair) >= 3 else float("nan")
        correlation.append({"metric_a": ra.metric, "family_a": fa, "metric_b": rb.metric, "family_b": fb, "n": len(pair),
                            "spearman": None if math.isnan(rho) else round(float(rho), 12), "V": "REPORTED"})
    tables["criteria_correlation"] = correlation

    # ---- S5 tables
    gap_rows = []
    for config, run in (("D2-A", main_cfg), ("D2-B_RETROSPECTIVE", retro)):
        gap = run["gap"]
        followup = set(gap["followup_cells"]) if config == "D2-A" else set()
        base = {"config": config, "s5_class": gap["s5_class"]}
        gap_rows.append({**base, "row_type": "SUMMARY", "assumed_value": False, "label_value": run["L0"][0], "label_reason": run["L0"][1],
                         "n_unknown_cells": len(gap["unknowns"]), "search_status": gap["search"]["status"], "n_corner_total": gap["search"]["n_total"],
                         "n_corner_evaluated": gap["search"]["n_evaluated"], "n_counterexamples": len(gap["search"]["counterexamples"]),
                         "proof_status": gap["proof"]["status"], "proof_label": ":".join(gap["proof"]["label"]) if gap["proof"]["label"] else ""})
        gap_rows += [{**base, "row_type": "UNKNOWN_CELL", "assumed_value": False, "model_id": m, "cell": k, "in_followup_05b": (m, k) in followup}
                     for m, k in gap["unknowns"]]
        gap_rows += [{**base, "row_type": "COUNTEREXAMPLE", "assumed_value": True, "assignment": "|".join(f"{m}:{k}={v}" for (m, k), v in c["assignment"].items()),
                      "label_value": c["label"][0], "label_reason": c["label"][1]} for c in gap["search"]["counterexamples"]]
        for combo in gap["proof"]["combos"]:
            eligible_set = "|".join(combo["E"])
            if not combo["freq_lb"]:
                gap_rows.append({**base, "row_type": "PROOF_COMBO", "assumed_value": True, "eligible_set": eligible_set,
                                 "proof_label": ":".join(combo["label"]) if combo["label"] else ""})
            for m in (combo["E"] if combo["freq_lb"] else []):
                gap_rows.append({**base, "row_type": "PROOF_COMBO", "assumed_value": True, "eligible_set": eligible_set, "model_id": m,
                                 "proof_label": ":".join(combo["label"]) if combo["label"] else "",
                                 **{f"freq_lb_{s.split('_')[0].lower()}": float(v[m]) for s, v in combo["freq_lb"].items()},  # separate / merged
                                 **{f"freq_ub_{s.split('_')[0].lower()}": float(v[m]) for s, v in combo["freq_ub"].items()}})
    tables["decision_critical_gaps"] = gap_rows

    retro_info = retro["info"]
    tables["retrospective_d2b"] = [{
        "tag": "RETROSPECTIVE_SENSITIVITY", "model_id": m, "eligible": m in retro["E"], "on_front": m in front_sets["RETROSPECTIVE_D2B"],
        "share_first_separate": float(retro_info["structures"]["SEPARATE"]["freq"][m]) if m in retro["E"] and retro_info and retro_info["structures"] else None,
        "share_first_merged": float(retro_info["structures"]["MERGED_RANK_BUS"]["freq"][m])
        if m in retro["E"] and retro_info and "MERGED_RANK_BUS" in retro_info["structures"] else None,
        "scored_families": "|".join(retro_info["scored"]) if retro_info else "", "would_be_label": retro["label"][0], "would_be_reason": retro["label"][1],
        "s5_class": retro["gap"]["s5_class"], **derived(m)} for m in cands]

    # ---- S6 labels
    empirical = [m for m in cands if m in front_sets["EMPIRICAL"]]
    family_leaders = {}
    for f in M.FAMILIES:
        rep = PRIMARY[f]
        values = {m: ccells[m][rep.metric] for m in cands if ccells[m][rep.metric] is not None}
        leaders, _ = leaders_and_seconds(values, rep.direction)
        notes = sorted({a["annotation"] for a in annotations if a["set"] == "EMPIRICAL" and a["metric"] == rep.metric})
        family_leaders[f] = {"metric": rep.metric, "leaders": "|".join(leaders), "coverage": f"{len(values)}/{len(cands)}", "annotation": "|".join(notes)}
    spm = main_cfg["label"]
    spm_label: dict[str, Any] = {
        "value": spm[0], "reason_code": spm[1], "s5_class": main_cfg["gap"]["s5_class"], "provisional_l0": f"{main_cfg['L0'][0]}:{main_cfg['L0'][1]}",
        "eligible_candidates": "|".join(E_SP), "scored_families": "|".join(info["scored"]) if info else "",
        "followup_05b_cells": "|".join(f"{m}:{k}" for m, k in main_cfg["gap"]["followup_cells"]),
        "serving_model": serving, "serving_model_gates": gates[serving], "V": "REPORTED",
    }
    if spm[0] != "NONE":
        second = max((m for m in E_SP if m != spm[0]), key=lambda m: info["reference"]["scores"][m])
        runner_up = [m for m in E_SP if m != spm[0] and info["reference"]["scores"][m] == info["reference"]["scores"][second]]
        tables_ci = {"pairs": d["pairs"], "mode_r": d["mode_r_boot"], "mode_r_reference": serving}
        status = {}
        for f in info["scored"]:
            rep = PRIMARY[f]
            for other in runner_up:
                delta = ccells[spm[0]][rep.metric] - ccells[other][rep.metric]
                ci = M.match_pair_ci(spm[0], other, rep.metric, tables_ci)
                status[f"{f}:{other}"] = M.uncertainty_annotation(delta, (ci["ci_low"], ci["ci_high"]) if ci else None, eps.get(rep.metric))
        spm_label |= {"uncertainty_status": status, "current_compatibility": compat[spm[0]], "integration_effort": effort[spm[0]]}
    if spm[1] == "SINGLE_ELIGIBLE_REQUIRES_HUMAN_DECISION" and len(E_SP) == 1:
        sole = E_SP[0]
        distance = {}
        for f in M.FAMILIES:
            rep = PRIMARY[f]
            values = [ccells[m][rep.metric] for m in E_B if ccells[m][rep.metric] is not None]
            if values and ccells[sole][rep.metric] is not None:
                distance[f] = rep.direction * (ccells[sole][rep.metric] - (max(values) if rep.direction > 0 else min(values)))
        spm_label |= {"sole_eligible_candidate": sole, "distance_to_d2b_family_leader": distance}
    labels = {
        "BEST_EMPIRICAL_MODEL": {"value": empirical[0] if len(empirical) == 1 else "BEST_EMPIRICAL_SET" if empirical else "NONE",
                                 "members": "|".join(empirical),
                                 "family_leaders": family_leaders, "V": "REPORTED"},
        "SELECTED_PROTOTYPE_MODEL": spm_label,
        "PRODUCTION_ELIGIBLE_MODEL": {"value": "|".join(pe_list) if pe_list else "NONE", "global_gates": global_gates,
                                      "failed_model_gates": {m: "|".join(g for g, s in pe_model[m].items() if s != "PASS") for m in cands},
                                      "V": "REPORTED"},
    }
    return {"labels": labels, "tables": tables,
            "extra": {"cells": cells, "main": main_cfg, "retro": retro, "fronts": [(n, mem, reps, front_sets[n]) for n, mem, reps in fronts],
                      "eps": eps, "gates": gates, "pe_model": pe_model, "global_gates": global_gates, "E_SP": E_SP, "E_B": E_B,
                      "tax_eligible": [r["model_id"] for r in alt if r["config"] == "D2-A_PLUS_TAX_GATE" and r["eligible"]]}}


# ================================================================ acceptance (data checks, independent of the pipeline where possible)
def acceptance(data: dict[str, Any], result: dict[str, Any], inv: dict[str, Any]) -> dict[str, Any]:
    tables, extra, d1 = result["tables"], result["extra"], data["d1"]
    acc: dict[str, Any] = {}
    acc["AC-0"] = {"pass": len(READS) == 38 and all(r.endswith((".csv", ".json", ".md")) for r in READS) and len(data["unresolved"]) == 18,
                   "files_read": len(READS), "parquet_opened": 0, "unresolved_names": len(data["unresolved"])}

    parity_bad = []
    for m in CANDIDATES + REFERENCES:
        for column, table, key in (("ROC-AUC", "ranking", "roc_auc"), ("AP", "ranking", "ap"), ("LogLoss", "prob", "log_loss"),
                                   ("Brier", "prob", "brier"), ("ECE", "prob", "ece")):
            if f"{float(data[table][m][key]):.6f}" != d1[m][column]:
                parity_bad.append(f"{m}:{column}")
    expected_v = {"I6": "REPORTED", "I7": "VERIFIED", "I11": "REPORTED", "I12": "REPORTED"}
    level_bad = [f"{r['model_id']}:{r['criterion']}" for r in tables["evidence_matrix"]
                 if (r["l_row"], r["p_model"], r["pit_class"]) != (d1[r["model_id"]]["L"], d1[r["model_id"]]["P"], d1[r["model_id"]]["Lớp PIT"])
                 or (r["kind"] == "representative" and r["v_metric"] != expected_v.get(r["source"].split(":")[0], d1[r["model_id"]]["V"]))]
    test_rows = {r["model_id"]: r["value"] for r in tables["evidence_matrix"] if r["criterion"] == "test_auc_context" and r["value"] != "MISSING"}
    test_ok = len(test_rows) == 6 and all(test_rows[m] == data["d3"][m]["ROC-AUC"] for m in test_rows)
    def missing_v(r: dict) -> str:  # §5.6 again, independently of the evidence matrix
        if r["kind"] == "representative":
            return expected_v.get(r["source"].split(":")[0], d1[r["model_id"]]["V"])
        return "—" if r["criterion"] == "test_auc_context" else "REPORTED"

    shown = {(m, item.split(" (")[0]): level for m, level, items in missing_groups(tables["missing_criteria"]) for item in items}
    missing_v_bad = [f"{r['model_id']}:{r['criterion']}" for r in tables["missing_criteria"]
                     if r["V"] != missing_v(r) or shown.get((r["model_id"], r["criterion"])) != missing_v(r)]
    acc["AC-2"] = {"pass": not parity_bad and not level_bad and test_ok and not missing_v_bad, "metric_parity_mismatches": parity_bad,
                   "level_mismatches": level_bad[:5], "missing_cells_with_wrong_v": len(missing_v_bad),
                   "n_rows_checked": len(CANDIDATES + REFERENCES), "test_auc_streams": len(test_rows)}

    present = {"I2": set(data["ranking"]), "I3": set(data["prob"]), "I6": set(data["psi"]), "I7": set(data["gap"]),
               "I11": set(data["eq"]), "I12": set(data["pdp"])}
    independent = sum(m not in present[METRIC_SOURCE[r.metric][0]] for m in CANDIDATES for _, r in REPRESENTATIVES)
    reported = sum(r["kind"] == "representative" and r["row_type"] == "candidate" for r in tables["missing_criteria"])
    coverage = {"STAB": sum(m in data["psi"] and m in data["gap"] for m in CANDIDATES), "MODE_R": sum(m in data["eq"] for m in CANDIDATES),
                "MODE_P": sum(m in data["pdp"] for m in CANDIDATES)}
    secondary = {r["pair"] for r in data["pairs"]} >= {"S1", "S2", "S3"}
    assumed_leak = [name for name, rows in tables.items() if name != "decision_critical_gaps" and any("assumed_value" in r for r in rows)]
    acc["AC-3"] = {"pass": independent == reported and coverage == {"STAB": 6, "MODE_R": 11, "MODE_P": 9} and secondary and not assumed_leak,
                   "missing_cells_reported": reported, "missing_cells_independent": independent, "coverage": coverage, "pairs_s1_s3": secondary}

    info = extra["main"]["info"]
    config_ok, counts = True, {}
    if info and info["structures"]:
        for combo in info["representative_combos"]:
            M.check_family_config(combo)
        for name, s in info["structures"].items():
            k = len(s["slots"])
            counts[name] = s["n_weights"] * len(s["alone"])
            config_ok &= s["n_weights"] == math.comb(20 + k - 1, k - 1) and len(s["alone"]) == len(info["representative_combos"])
    acc["AC-4"] = {"pass": bool(config_ok), "configurations_per_structure": counts, "dropped_representative_combos": info["n_combos_dropped"] if info else 0}

    provenance = {r["model_id"]: r for r in tables["fit_split_provenance"]}
    missing_fit = sorted(m for m, r in provenance.items() if r["prob_map_fit_split"] == "MISSING")
    tokens_ok = all(t["status"] == "FOUND" and t["line"] and t["line_sha256"] for t in data["tokens"].values())
    gate_names = {r["gate"] for r in tables["gates"] if r["gate"].startswith("SP-")}
    acc["AC-5"] = {"pass": gate_names == set(M.GATES) and len(provenance) == 13 and missing_fit == ["lgbm_p2_e08_full", "lgbm_p2_seq"]
                   and not any("validation" in r["prob_map_fit_split"] for r in provenance.values()) and tokens_ok
                   and "PASS" not in extra["global_gates"].values(),
                   "sp_gates": sorted(gate_names), "fit_split_missing": missing_fit, "tokens": data["tokens"], "global_pe_gates": extra["global_gates"]}

    pareto_bad = []
    for name, members, reps, got in extra["fronts"]:
        vec = {m: [r.direction * extra["cells"][m][r.metric] for r in reps] for m in members} if reps else {}
        brute = {a for a in vec if not any(all(x >= y for x, y in zip(vec[b], vec[a])) and any(x > y for x, y in zip(vec[b], vec[a])) for b in vec)}
        if brute != got:
            pareto_bad.append(name)
    with_ci = [r for r in tables["uncertainty_annotations"] if r["ci_delta"] is not None]
    ci_bad = [f"{r['metric']}:{r['model_a']}-{r['model_b']}" for r in with_ci if abs(r["ci_delta"] - r["delta"]) > 1e-6]
    acc["AC-6"] = {"pass": not pareto_bad and not ci_bad, "fronts_differing_from_bruteforce": pareto_bad, "ci_direction_mismatches": ci_bad,
                   "annotations_with_paired_ci": len(with_ci), "epsilon_dominance_used": False}

    weights_ok = all(sum(w) == 1 for k in (1, 2, 3, 4) for w in M.simplex_grid(k))
    unique_ok = True
    if info:
        for s in info["structures"].values():
            unique_ok &= all(sum(c.values()) <= s["n_weights"] for c in s["alone"])
    acc["AC-7"] = {"pass": bool(weights_ok and unique_ok), "weights_sum_to_one": weights_ok, "at_most_one_sole_first": bool(unique_ok)}
    acc["AC-8"] = {"pass": inv["pass"], "variants_checked": sorted({v["variant"] for v in inv["variants"]}),
                   "tables_compared": len(inv["variants"]), "mismatches": inv["mismatches"][:5]}

    order_bad, column_bad = [], []
    for name in ("evidence_matrix", "gates", "deployment_dimensions"):
        seen = list(dict.fromkeys(r["model_id"] for r in tables[name] if r["model_id"] != "ALL_CANDIDATES"))
        expected = [m for m in CANDIDATES + REFERENCES if m in seen]
        if seen != expected:
            order_bad.append(name)
    for name, rows in tables.items():
        columns = {c for r in rows for c in r}
        if name not in ("mcda_reference", "mcda_sensitivity") and any(w in c.lower() for c in columns for w in ("rank", "best", "winner")):
            column_bad.append(name)
    acc["AC-10"] = {"pass": not order_bad and not column_bad, "tables_out_of_order": order_bad, "tables_with_rank_columns": column_bad}

    s5 = {}
    for config, run in (("D2-A", extra["main"]), ("D2-B_RETROSPECTIVE", extra["retro"])):
        gap = run["gap"]
        s5[config] = {"s5_class": gap["s5_class"], "select_core_calls": run["select_calls"], "corners_evaluated": gap["search"]["n_evaluated"],
                      "search_status": gap["search"]["status"], "proof_status": gap["proof"]["status"],
                      "counterexamples": len(gap["search"]["counterexamples"])}
    spm = result["labels"]["SELECTED_PROTOTYPE_MODEL"]
    s5_ok = all(v["s5_class"] in ("NO_GAP", "NOT_DECISION_CRITICAL", "DECISION_CRITICAL", "UNDETERMINED")
                and v["select_core_calls"] == v["corners_evaluated"] for v in s5.values())
    s5_ok &= spm["value"] == "NONE" or spm["s5_class"] in ("NO_GAP", "NOT_DECISION_CRITICAL")
    acc["AC-13"] = {"pass": bool(s5_ok), "configs": s5, "unit_tests": "recorded in the candidate manifest (outside the runner)"}
    return acc


# ================================================================ report
def missing_groups(rows: list[dict[str, Any]]) -> list[tuple[str, str, list[str]]]:
    """Section 8 rows: (model, metric-level V, missing criteria of that level)."""
    grouped: dict[tuple[str, str], list[str]] = {}
    for r in rows:
        grouped.setdefault((r["model_id"], r["V"]), []).append(f"{r['criterion']} ({r['reason_code']})")
    return [(m, level, items) for m in CANDIDATES + REFERENCES for (model, level), items in grouped.items() if model == m]


def md(header: list[str], rows: list[list[Any]]) -> str:
    def cell(v: Any) -> str:
        if v is None or v == "":
            return "—"
        return f"{v:.6f}" if isinstance(v, float) else str(v).replace("|", ", ")

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows])


REASON_TEXT = {
    "PENDING_DECISION_CRITICAL_EVIDENCE": "có ít nhất một cách điền các ô thiếu làm đổi nhãn tạm; cần bằng chứng bổ sung hoặc quyết định của Human",
    "UNDETERMINED_EVIDENCE_GAP": "không tìm được phản ví dụ nhưng cũng không chứng minh được nhãn tạm giữ nguyên; chặn lựa chọn",
    "NONE_ROBUST": "không ứng viên nào đứng đầu một cách bền vững trong phạm vi độ nhạy",
    "NO_ELIGIBLE_CANDIDATE": "không ứng viên nào qua mọi cổng prototype",
    "SINGLE_ELIGIBLE_REQUIRES_HUMAN_DECISION": "chỉ một ứng viên qua cổng; không có so sánh, Human quyết định",
    "SELECTED_ROBUST": "đứng đầu bền vững theo quy tắc đăng ký trước",
}


def report(data: dict[str, Any], result: dict[str, Any], limits: str, acc: dict[str, Any] | None, meta: dict[str, Any] | None) -> str:
    labels, tables, extra, d1 = result["labels"], result["tables"], result["extra"], data["d1"]
    cells = extra["cells"]
    vlp = lambda m: [d1[m]["V"], d1[m]["L"], d1[m]["P"]]
    vlp_r = lambda m: ["REPORTED", d1[m]["L"], d1[m]["P"]]
    ids = lambda s: ", ".join(f"`{m}`" for m in s) if s else "không có"
    names = lambda joined: [m for m in joined.split("|") if m]
    bem, spm, pem = labels["BEST_EMPIRICAL_MODEL"], labels["SELECTED_PROTOTYPE_MODEL"], labels["PRODUCTION_ELIGIBLE_MODEL"]
    main_cfg, retro = extra["main"], extra["retro"]
    gate = {(r["model_id"], r["gate"]): r["status"] for r in tables["gates"]}
    ctx = {(r["model_id"], r["criterion"]): r["value"] for r in tables["evidence_matrix"] if r["kind"] == "context"}
    dep = {r["model_id"]: r for r in tables["deployment_dimensions"]}
    out = [
        f"# TASK 05 — Tổng hợp bằng chứng cho lựa chọn mô hình ({SPEC_ID})",
        "**POST-LOCKBOX EXPLORATORY.** `promotion: NONE`, `serving_change: NONE`, `policy_change: NONE`, quyền: DEC-EXP-016. "
        "Không fit, không scoring, không đọc parquet, không đọc TEST.",
        "## Giới hạn diễn giải",
        f"{DA.LIMITS_BEGIN}\n{limits}\n{DA.LIMITS_END}",
        "## 1. Ba nhãn",
        md(["Nhãn", "Giá trị", "Mã lý do", "Lớp khoảng trống", "Mức kiểm chứng"], [
            ["`BEST_EMPIRICAL_MODEL`", f"`{bem['value']}`", "không xét cổng", "—", bem["V"]],
            ["`SELECTED_PROTOTYPE_MODEL`", f"`{spm['value']}`", f"`{spm['reason_code']}`", f"`{spm['s5_class']}`", spm["V"]],
            ["`PRODUCTION_ELIGIBLE_MODEL`", f"`{pem['value']}`", "cổng production toàn cục không đạt", "—", pem["V"]],
        ]),
        f"- Tập thực nghiệm không bị trội (ROC-AUC, ECE trên VALIDATION, 13 ứng viên): {ids(names(bem['members']))}.",
        "- Ghi chú nguồn (R03 §D.1) của tập đó, giữ nguyên giới hạn: "
        + ("; ".join(f"`{m}`: `{d1[m]['Ghi chú']}`, P = {d1[m]['P']}, mức bằng chứng {d1[m]['L']}" for m in names(bem["members"])) or "không có") + ".",
        f"- Ứng viên qua cổng prototype (D2-A): {ids(extra['E_SP'])}. Lý do của nhãn prototype: {REASON_TEXT[spm['reason_code']]}.",
        f"- Kết quả tạm của MCDA trước phép thử khoảng trống: `{spm['provisional_l0']}`. Đây **không** phải nhãn.",
        f"- Mô hình đang phục vụ `{spm['serving_model']}` giữ nguyên; trạng thái cổng: "
        + ", ".join(f"{g} {s}" for g, s in spm["serving_model_gates"].items()) + ".",
    ]
    out.append(md(["Họ", "Chỉ số chính", "Phủ", "Mô hình dẫn đầu", "Chú thích bất định", "V", "L", "P"], [
        [f, info["metric"], info["coverage"], ids(names(info["leaders"])), f"`{info['annotation']}`" if info["annotation"] else None,
         "REPORTED", M.min_level([d1[m]["L"] for m in names(info["leaders"])], "L"),
         M.min_level([d1[m]["P"] for m in names(info["leaders"])], "P")] for f, info in bem["family_leaders"].items()]))
    out += [
        "## 2. Cổng prototype và cổng production",
        md(["Mô hình", "SP-1", "SP-2", "SP-3", "SP-4", "PE-M1", "PE-M2", "PE-M3", "V", "L", "P"],
           [[f"`{m}`"] + [gate[(m, g)] for g in (*M.GATES, "PE-M1", "PE-M2", "PE-M3")] + vlp_r(m) for m in CANDIDATES]),
        "Cổng production toàn cục: " + ", ".join(f"{g} {s}" for g, s in extra["global_gates"].items())
        + " (target và kỳ hạn; bộ trích xuất cho hồ sơ mới; giám sát runtime; kiểm định độc lập; availability timestamp; tập đánh giá sạch).",
        "## 3. Bằng chứng theo đại diện chính",
        "V, L, P trong bảng là mức cấp mô hình (R03 §D.1). Mức theo từng chỉ số: PSI và tiện ích theo kịch bản là REPORTED "
        "(xem `tables/evidence_matrix.csv`). TEST AUC chỉ là bối cảnh trích từ R03, không vào cổng, Pareto hay MCDA.",
        md(["Mô hình", "ROC-AUC", "ECE", "PSI", "Tiện ích Mode P (giả định)", "TEST AUC (bối cảnh)", "V", "L", "P"],
           [[f"`{m}`", cells[m]["roc_auc"], cells[m]["ece"], cells[m]["psi"] if cells[m]["psi"] is not None else "MISSING",
             cells[m]["mode_p_utility"] if cells[m]["mode_p_utility"] is not None else "MISSING", ctx.get((m, "test_auc_context"), "—")] + vlp(m)
            for m in CANDIDATES]),
        "## 4. Tương thích, công tích hợp và thành phần biến (mô tả, không loại ứng viên)",
        md(["Mô hình", "Tương thích", "Công tích hợp", "Batch parity", "TreeSHAP", "Biến thuế", "R-P0-02", "UNRESOLVED", "Biến ngoài tập phục vụ", "V", "L", "P"],
           [[f"`{m}`", dep[m]["current_compatibility"], dep[m]["integration_effort"], dep[m]["batch_parity"], dep[m]["treeshap"],
             ctx[(m, "n_tax_time_proxy")], ctx[(m, "n_r_p0_02")], ctx[(m, "n_unresolved_18")], ctx[(m, "n_outside_serving_set")]] + vlp_r(m)
            for m in CANDIDATES]),
        "## 5. Pareto (dominance chuẩn)",
        "\n".join(f"- `{name}` ({len(members)} mô hình; chiều: {', '.join(r.metric for r in reps) or 'không có'}): {ids([m for m in members if m in front])}"
                  for name, members, reps, front in extra["fronts"]),
        "## 6. Bất định giữa mô hình dẫn đầu và mô hình thứ hai (chỉ chú thích)",
        md(["Tập", "Chỉ số", "Mô hình dẫn đầu", "Mô hình thứ hai", "Δ", "CI ghép cặp", "Chú thích", "V", "L", "P"],
           [[r["set"], r["metric"], ids(r["model_a"].split("|")), f"`{r['model_b']}`" if r["model_b"] else "—", r["delta"],
             f"[{r['ci_low']:.6f}; {r['ci_high']:.6f}]" if r["ci_low"] is not None else "—", f"`{r['annotation']}`", r["V"], r["L"], r["P"]]
            for r in tables["uncertainty_annotations"] if r["metric"] in {rep.metric for rep in PRIMARY.values()}]),
    ]
    out.append("## 7. MCDA cấu hình chính (D2-A)")
    info = main_cfg["info"]
    if tables["mcda_reference"]:
        scored = info["scored"]
        out.append(f"Họ được chấm: {', '.join(scored)}. Không chấm vì thiếu dữ liệu: {', '.join(info['not_scored']) or 'không'}.")
        out.append(md(["Mô hình"] + [f"z {f}" for f in scored] + ["Điểm tham chiếu", "Hạng tham chiếu", "V", "L", "P"],
                      [[f"`{m}`"] + [info["reference"]["z"][f][m] for f in scored] + [info["reference"]["scores"][m], info["reference"]["ranks"][m]] + vlp_r(m)
                       for m in extra["E_SP"]]))
        out.append(md(["Mô hình", "Cấu trúc", "Tỷ lệ đứng đầu một mình", "Tổ hợp đại diện thấp nhất", "V", "L", "P"],
                      [[f"`{r['model_id']}`", r["structure"], r["share_rank1_alone"], r["min_over_combos"]] + vlp_r(r["model_id"])
                       for r in tables["mcda_sensitivity"] if r["representative_combo"] == "ALL"]))
    else:
        out.append("MCDA không chạy: " + ("không họ tiêu chí nào đủ dữ liệu cho mọi ứng viên trong tập." if len(extra["E_SP"]) >= 2
                                          else "tập xét có ít hơn hai ứng viên."))
    out.append("## 8. Tiêu chí thiếu dữ liệu")
    out.append("Không ô nào được suy ra hay gán điểm. V là mức của nguồn từng chỉ số (PLAN §5.6), không phải mức của dòng mô hình; "
               "\"—\" là không có nguồn (mô hình không nằm trong Lockbox). L và P là mức cấp mô hình.")
    out.append(md(["Mô hình", "Số ô thiếu", "Tiêu chí thiếu (mã lý do)", "V", "L", "P"],
                  [[f"`{m}`", len(items), "; ".join(items), level, d1[m]["L"], d1[m]["P"]]
                   for m, level, items in missing_groups(tables["missing_criteria"])]))
    out.append("## 9. Khoảng trống quyết định kết quả")
    for config, run in (("D2-A (cấu hình chính)", main_cfg), ("D2-B (hồi cứu)", retro)):
        gap = run["gap"]
        by_model: dict[str, list[str]] = {}
        for m, k in gap["unknowns"]:
            by_model.setdefault(m, []).append(k)
        out.append(f"### {config}\n\n- Lớp: `{gap['s5_class']}`. Nhãn tạm trước phép thử: `{run['L0'][0]}:{run['L0'][1]}`.\n"
                   f"- Bước A (tìm phản ví dụ ở góc): `{gap['search']['status']}`, {gap['search']['n_evaluated']}/{gap['search']['n_total']} tổ hợp, "
                   f"{len(gap['search']['counterexamples'])} phản ví dụ.\n"
                   f"- Bước B (chứng minh bằng cận): `{gap['proof']['status']}`.\n- Số ô chưa biết: {len(gap['unknowns'])}.")
        if by_model:
            out.append(md(["Mô hình", "Ô chưa biết", "V", "L", "P"],
                          [[f"`{m}`", ", ".join(by_model[m])] + vlp_r(m) for m in CANDIDATES if m in by_model]))
    out.append("Giá trị giả định của phép thử (góc, cận) chỉ nằm trong `tables/decision_critical_gaps.csv`. "
               + ("Các ô D2-A ở trên là phạm vi có thể đề nghị cho TASK 05-B; TASK 05-B **chưa được mở** và cần PLAN cùng DEC riêng."
                  if main_cfg["gap"]["followup_cells"] else "TASK 05-B không được mở."))
    out.append("## 10. Độ nhạy hồi cứu D2-B (`RETROSPECTIVE_SENSITIVITY`, không sinh nhãn)")
    out.append(f"Tập xét ({len(extra['E_B'])} ứng viên, cho phép P = CONFIRMED): {ids(extra['E_B'])}. "
               f"Kết quả giả định: `{retro['label'][0]}`, `{retro['label'][1]}`.")
    out.append(md(["Mô hình", "Trong tập", "Trên Pareto", "Tỷ lệ đứng đầu (tách họ)", "Tỷ lệ đứng đầu (gộp)", "V", "L", "P"],
                  [[f"`{r['model_id']}`", r["eligible"], r["on_front"], r["share_first_separate"], r["share_first_merged"]] + vlp_r(r["model_id"])
                   for r in tables["retrospective_d2b"]]))
    out.append(f"Cấu hình D2-A cộng cổng biến thuế: ứng viên còn lại: {ids(extra['tax_eligible'])}.")
    seed = {r["seed"]: r for r in data["seed_actions"]}
    v5_auc = next(r for r in data["v5_seed"] if r["split"] == "validation" and r["metric"] == "roc_auc")
    tabm = [r for r in data["tabm_seed"] if r["split"] == "validation" and re.fullmatch(r"seed\d+", r["variant"])]  # not seed_range_*
    out.append("## 11. Độ nhạy theo seed (mô tả, chỉ có cho V5 và TabM)\n\n"
               f"- V5, 5 seed: ROC-AUC VALIDATION {float(v5_auc['min']):.6f} đến {float(v5_auc['max']):.6f}; "
               f"{float(seed['ALL_tiers']['n_not_unanimous']):.0f} hồ sơ đổi tier giữa các seed.\n"
               + (f"- TabM, {len(tabm)} seed: ROC-AUC VALIDATION {min(float(r['roc_auc']) for r in tabm):.6f} đến {max(float(r['roc_auc']) for r in tabm):.6f}.\n"
                  if tabm else "")
               + "- Các ứng viên khác: không có dữ liệu seed.")
    if acc is not None:
        out.append("## 12. Acceptance Criteria và tài nguyên")
        out.append(md(["AC", "Kết quả"], [[k, "PASS" if v["pass"] else "FAIL"] for k, v in sorted(acc.items(), key=lambda kv: int(kv[0][3:]))]))
        out.append("AC-12 (lệnh kiểm chứng) được ghi trong candidate manifest sau lần chạy. `fast_verify --scope training`: NOT_RUN theo D7.")
        out.append(f"Runtime {meta['runtime_s']} s; peak USS {meta['peak_uss_gb']} GB; một tiến trình.")
    return "\n\n".join(out) + "\n"


def report_checks(text: str, limits: str, tables: dict) -> dict[str, Any]:
    guard = M.check_report_t05(text, limits)
    headers = [line for line in text.split("\n") if line.startswith("| Mô hình")]
    levels_ok = all(h.rstrip().endswith("| V | L | P |") for h in headers)
    sections = "## 8. Tiêu chí thiếu dữ liệu" in text and "## 9. Khoảng trống quyết định kết quả" in text
    missing_ok = all(r["criterion"] in text and f"`{r['model_id']}`" in text for r in tables["missing_criteria"])
    gaps_ok = all(r["cell"] in text for r in tables["decision_critical_gaps"] if r["row_type"] == "UNKNOWN_CELL")
    return {"pass": bool(guard["pass"] and levels_ok and sections and missing_ok and gaps_ok), **{k: guard[k] for k in ("limits_block_ok", "violations")},
            "model_tables": len(headers), "model_tables_have_v_l_p": levels_ok, "sections_present": sections,
            "missing_criteria_listed": missing_ok, "gap_cells_listed": gaps_ok}


# ================================================================ main
def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = list(dict.fromkeys(c for r in rows for c in r))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def jdump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)),
                    encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.monotonic()
    out = Path(tempfile.mkdtemp(prefix="t05_smoke_")) if smoke else REPO_ROOT / OUT
    if not smoke and (out / "results.json").exists():
        print("BLOCKED: main outputs already exist; a rerun needs Human permission")
        return 2
    try:
        status_before = worktree_status()
        with PeakUss() as ram:
            raw, texts, limits = preflight()
            print(f"[preflight] plan SHA, {AUTHORITY}, {len(INPUTS)} input SHA-256: PASS", flush=True)
            data = load(raw, texts)
            inv = M.check_invariance(lambda order, alias: run_pipeline(data, order, alias), CANDIDATES, SEED)
            if not inv["pass"]:
                raise Blocked(f"AC-8 invariance failed: {inv['mismatches'][:5]}")
            result = inv["baseline"]
            print(f"[pipeline] baseline + 2 variants invariant ({time.monotonic() - t0:.1f} s)", flush=True)
            acc = acceptance(data, result, inv)
            (out / "tables").mkdir(parents=True, exist_ok=True)
            for name, rows in result["tables"].items():
                write_csv(out / "tables" / f"{name}.csv", rows)
            write_csv(out / "tables" / "invariance_check.csv", inv["variants"])
            (out / "report.md").write_text(report(data, result, limits, None, None), encoding="utf-8", newline="\n")

            after_bad = [k for k, (rel, pin) in INPUTS.items() if sha((REPO_ROOT / rel).read_bytes()) != pin]
            new_entries = sorted(worktree_status() - status_before)
            outside = [e for e in new_entries if not (e[3:].startswith(OUT + "/") or e[3:] == CANDIDATE)]
            if smoke:
                outside = new_entries  # smoke must not change the work tree at all
            acc["AC-1"] = {"pass": not after_bad and not outside, "inputs_changed": after_bad, "worktree_changes_outside_scope": outside}
            runtime = round(time.monotonic() - t0, 1)
            acc["AC-11"] = {"pass": runtime <= RUNTIME_CAP_S and ram.gb <= USS_CAP_GB, "runtime_s": runtime, "peak_uss_gb": round(ram.gb, 3),
                            "processes": 1, "corner_budget": M.CORNER_BUDGET, "gate_proof_budget": M.GATE_PROOF_BUDGET}
            meta = {"runtime_s": runtime, "peak_uss_gb": round(ram.gb, 3), "timestamp_utc": datetime.now(timezone.utc).isoformat()}
            acc["AC-9"] = report_checks(report(data, result, limits, None, None), limits, result["tables"])
            text = report(data, result, limits, acc, meta)
            acc["AC-9"] = report_checks(text, limits, result["tables"])
            (out / "report.md").write_text(text, encoding="utf-8", newline="\n")
    except Blocked as exc:
        print(f"BLOCKED: {exc}")
        return 2

    summary = {k: acc[k]["pass"] for k in sorted(acc, key=lambda k: int(k[3:]))}
    acc["AC-12"] = {"pass": None, "status": "OUTSIDE_RUNNER", "where": CANDIDATE, "fast_verify_training": "NOT_RUN (D7, DEC-EXP-016)"}
    results = {"spec_id": SPEC_ID, "plan_sha256_canonical": APPROVED_PLAN_SHA256, "authority": AUTHORITY, "label": M.LABEL, "promotion": "NONE",
               "serving_change": "NONE", "policy_change": "NONE", "smoke": smoke, "seed": SEED,
               "human_decisions": {"D1": "13 candidates + 4 references", "D2": "D2-A decides; D2-B retrospective only", "D3": "tax features disclosed",
                                   "D4": "E10 empirical only", "D5": "equal weights as reference", "D6": "05-B only if decision-critical",
                                   "D7": "fast_verify --scope training not run"},
               "labels": result["labels"], "inputs": {k: {"path": rel, "sha256": pin} for k, (rel, pin) in INPUTS.items()},
               "token_sources_sha256": {rel: sha((REPO_ROOT / rel).read_bytes()) for rel in TOKEN_SOURCES.values()},
               "epsilons": result["extra"]["eps"], "acceptance": dict(sorted(acc.items(), key=lambda kv: int(kv[0][3:]))), "meta": meta}
    jdump(out / "results.json", results)
    passed = all(summary.values())
    if not smoke:
        files = list(CODE_FILES) + [p.relative_to(REPO_ROOT).as_posix() for p in sorted(out.rglob("*")) if p.is_file()]
        jdump(REPO_ROOT / CANDIDATE, {
            "candidate_id": "CR_TASK05_MODEL_SELECTION_20261210", "task": "TASK-05", "spec_id": SPEC_ID,
            "plan_sha256_canonical": APPROVED_PLAN_SHA256, "authority": AUTHORITY, "label": M.LABEL, "promotion": "NONE",
            "serving_change": "NONE", "policy_change": "NONE", "status": "READY_FOR_REVIEW_ROUND_2" if passed else "CHECKS_FAILED",
            "labels": {k: v["value"] for k, v in result["labels"].items()},
            "file_inventory": {rel: {"sha256": sha((REPO_ROOT / rel).read_bytes()), "size_bytes": (REPO_ROOT / rel).stat().st_size} for rel in files},
            "not_hashed_restricted_path": {rel: "set R by path name; hashed outside the runner" for rel in R_PATH_CODE_FILES},
            "checks": summary, "checks_outside_runner": ["AC-12", "AC-13 unit tests"], "meta": meta})
    spm = result["labels"]["SELECTED_PROTOTYPE_MODEL"]
    print(json.dumps({"checks": summary, "labels": {k: v["value"] for k, v in result["labels"].items()},
                      "prototype_reason": spm["reason_code"], "s5_class": spm["s5_class"], "meta": meta, "out": str(out)}, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
