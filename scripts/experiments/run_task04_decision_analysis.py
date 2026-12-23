"""TASK 04 (SPEC-TASK04-DECISION-THRESHOLD-V4): decision thresholds and cost scenarios on STORED predictions.

Reads only the pinned allowlist (PLAN §5). No fit, no scoring, no TEST. Authority DEC-EXP-015. POST-LOCKBOX EXPLORATORY.
`--smoke` runs every gate on a 5,000-row subsample and writes to a temporary directory outside the repository.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "2"  # must precede the numpy import (AC-11)

import argparse  # noqa: E402
import ast  # noqa: E402
import ctypes  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from fractions import Fraction  # noqa: E402
from itertools import product  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import beta  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from credit_risk.evaluation import decision_analysis as DA  # noqa: E402
from credit_risk.evaluation import fundamentals_diagnostics as F  # noqa: E402
from credit_risk.evaluation import multimodel_diagnostics as D  # noqa: E402
from credit_risk.models.v5_pit_remediation import file_sha256, plan_sha256  # noqa: E402
from run_task03b_diagnostics import md_table  # noqa: E402
from run_task03b_ext_multimodel import INPUTS as EXT, _platt, _py, git_run, jdump, worktree_status  # noqa: E402
from run_v5_sr11_7_clean import PeakUss  # noqa: E402

SPEC_ID = "SPEC-TASK04-DECISION-THRESHOLD-V4"
LABEL = "POST-LOCKBOX EXPLORATORY"
PLAN = "docs/plans/plan_task04_decision_threshold_analysis.md"
APPROVED_PLAN_SHA256 = "547d9854c4626712c25ae113901a78f1ca45737c5813676bf4a7304878a86188"  # Human approval 2026-12-10
AUTHORITY = "DEC-EXP-015"
OUT = "reports/experiments/task04_decision_analysis"
CANDIDATE = "docs/handoffs/cr_task04_decision_candidate.json"
WRITE_SCOPE = (OUT, CANDIDATE)
CODE_FILES = ["src/credit_risk/evaluation/decision_analysis.py", "scripts/experiments/run_task04_decision_analysis.py", PLAN]
R_PATH_CODE_FILES = ["tests/unit/test_decision_analysis.py"]  # set R by path name: never read, not even to hash
Z1_DIRS = ("models", "kaggle_staging/data", "data/processed/model_runs/20261005T185700_73caf4be66", "reports", "docs", "src", "scripts", "tests")
Z2_DATA_DIR, Z1_DATA_EXCEPTION = "data/", "data/processed/model_runs/20261005T185700_73caf4be66/"

M_ = "models/challenger_v5/"
X1_REL = "../credit-risk-data/03_gold/foundation/releases/GREL_20261118_foundation_w4_rev1/feature_tables/d03_profile/validation.parquet"
_EXT_KEYS = ["L1", "L2", "P1", "C1t", "C1v", "C2v", "C3t", "C3v", "C4t42", "C4t43", "C4t44", "C4v42", "C4v43", "C4v44", "C5t", "C5v", "C6t", "C6v",
             "C7t", "C7v", "T1t", "T1v", "T2t", "T2v", "T3t", "T3v", "T7t", "T7v", "T11t", "T11v"]
_SEED_SHA = {
    42: ("69158dee8d492a28734fa2589fe86c1c881283a91388922abfa93dbae85ed266", "85abaa91d46617ce2de79020c2a76bd8d108e3136c4359f23ae53f32b09103a0"),
    43: ("880113d4fb0887699d1d38f4affa68f34c793733b068b76598a97c947931be84", "528edf230848037cbb08802f9074078bc5754a29c33dddb49ef81fa9c3aef9e3"),
    44: ("0bbdfac161b80f998e86c33455189f19899556bee3aa1ed56686425b6bf0cb25", "0e5340563eb78e6a62c4930b75c82abf617381b0ad237b533eec8a2ff931c6f6"),
    45: ("b58abaccabb13487e0da7df66b9db44906672504dbf933a757a859474156e4bf", "71e52cc7988c325f91aeb96db0fa2119df157ac97040ceb19daf7ae40e5c455f"),
    46: ("bd50e2ed803d584c6396799b4ee6b76e4b473cca411d9308eb82b1cfa3fb5f61", "e62fe8824bf1542ac26bc11bfd90297d25dca3e1a5ddb711cac1c51c9065bc0b"),
}
INPUTS: dict[str, tuple[str, str]] = {k: EXT[k] for k in _EXT_KEYS}
INPUTS["X1"] = (X1_REL, "1ecb1437b396984ee35aa74e66788cab7b5184389b66537e6e73b65586a51f39")
for _s, (_t, _v) in _SEED_SHA.items():
    INPUTS[f"S{_s}t"] = (M_ + f"task03d/predictions_train_stop_seed{_s}.parquet", _t)
    INPUTS[f"S{_s}v"] = (M_ + f"task03d/predictions_validation_seed{_s}.parquet", _v)
INPUTS.update({
    "Q1": ("reports/experiments/task03b_ext_multimodel/tables/threshold_validation.csv", "5f6ffbcad0a92190422a4b90cc9a96b9576bec3420cc1095667d2436c44cc0cb"),
    "Q2": ("reports/experiments/task03b_diagnostics/tables/tiers_validation.csv", "f279a01e9b642fcff1f60a42494e48cea1eac54769ecdc4b1e072aef929859b8"),
    "Q3": ("reports/benchmarks/e08_economic_cutoff_benchmark.json", "6cf45bc28a1b20ba9462c9781af1c5c16ba1d53f192d866dba7154b7a1b46f05"),
    "K1": ("src/credit_risk/api/policy_guardrails.py", "5bf92527fc38b8a5805fb33234bb9f8bcd3a4d1b24b3a2b88278a266fb4f4198"),
    "K2": ("src/credit_risk/api/repository.py", "4671bdaa1c2302da45fd3291e2cf3c623e035699c1db8366ae2a6b6460f16c9e"),
    "K3": ("src/credit_risk/api/config.py", "3af7905a495517f35f8529472cc8e3948bbcd977859faf4cbfcb9f20a4aa7f51"),
})

SPLITS = ("train_stop", "validation")
ROWS = {"train_stop": 241_856, "validation": 226_794}
VAL_DEFAULTS = 9_913
N_VAL = ROWS["validation"]
CUR_REVIEW, CUR_DECLINE, CUR_APPROVE = 81_511, 7_487, 137_796
CURRENT = (0.03, 0.15)
USS_CAP_GB, RUNTIME_CAP_S = 3.5, 45 * 60
SEED = 20261210
LOW_N = 10_000

# id, train key, validation key, column, probability type, calibrated, PIT class, V, L, P (R03 §D.1, copied), note
PIPELINES = [
    ("v5_platt", "C1t", "C1v", "y_score", "Platt", True, "G1", "VERIFIED", "L2", "CONFIRMED", "đang phục vụ (dòng tham chiếu theo vai trò)"),
    ("sr11_7_platt", "C3t", "C3v", "calibrated_pd", "Platt", True, "G1−T", "VERIFIED", "L3", "CONFIRMED", ""),
    ("B", "T1t", "T1v", "calibrated_pd", "Platt", True, "G1−R", "VERIFIED", "L2", "SUSPECTED", ""),
    ("B_R", "T2t", "T2v", "calibrated_pd", "Platt", True, "G1−R", "VERIFIED", "L2", "SUSPECTED", ""),
    ("C", "T3t", "T3v", "calibrated_pd", "Platt", True, "G1−R", "VERIFIED", "L2", "SUSPECTED", ""),
    ("e05_logit_stack_t1", "C5t", "C5v", "y_score", "stacker", True, "G1", "VERIFIED", "L2", "CONFIRMED", ""),
    ("ens_p2_tabm", "T7t", "T7v", "y_score", "stacker", True, "G1+", "VERIFIED", "L2", "CONFIRMED", ""),
    ("e08_ens_p2_gnn_tabm", "C7t", "C7v", "y_score", "stacker", True, "G1+", "VERIFIED", "L3", "CONFIRMED", ""),
    ("ens_e10_gated_lr", "T11t", "T11v", "y_score", "stacker", True, "G1+", "VERIFIED", "L3", "CONFIRMED", "POST-PROBE"),
    ("tabm_avg3", None, None, "y_score", "raw", False, "G1", "VERIFIED", "L2", "CONFIRMED", ""),
    ("lgbm_p2_seq", "C6t", "C6v", "y_score", "raw", False, "G1+", "VERIFIED", "L2", "CONFIRMED", ""),
]
ORDER = [p[0] for p in PIPELINES]
CALIBRATED = [p[0] for p in PIPELINES if p[5]]

GRID = {"lgd": [0.30, 0.45, 0.60], "m": [0.01, 0.02, 0.05, 0.10, 0.20], "rho": [0.3, 0.5, 0.7], "phi": [0.05, 0.15],
        "kappa": [0.0, 0.002, 0.005, 0.01]}
SMOKE_GRID = {"lgd": [0.45], "m": [0.01, 0.05], "rho": [0.5], "phi": [0.05], "kappa": [0.0, 0.01]}
CAPACITIES = {"0.05": Fraction(1, 20), "0.10": Fraction(1, 10), "0.20": Fraction(1, 5), "K_cur": Fraction(CUR_REVIEW, N_VAL), "1.0": Fraction(1)}
SMOKE_K = ("0.20", "K_cur")
BASE = {"m": 0.05, "lgd": 0.45, "rho": 0.5, "phi": 0.05, "kappa": 0.002}
BASE_K = "0.20"
C_ABS, C_BASE = (0.0, 200.0, 1000.0), 200.0
CRITERIA = [("youden", "youden", None), ("sla_0.02", "sla", Fraction(2, 100)), ("sla_0.03", "sla", Fraction(3, 100)),
            ("approve_0.50", "approval_rate", Fraction(1, 2)), ("approve_current", "approval_rate", Fraction(CUR_APPROVE, N_VAL)),
            ("approve_0.70", "approval_rate", Fraction(7, 10)), ("f1_reference", "f1", None)]
ID_COLUMNS = {"label", "evidence", "split", "selection_split", "reason_code", "model_id", "scenario_id", "policy", "criterion", "action", "month",
              "variant", "metric", "K", "K_group", "seed", "section", "item", "oat_param", "prob_type", "note"}
LIMITS_TEXT = "\n".join([
    "1. Mọi ngưỡng trong báo cáo là đại lượng có điều kiện trên giả định chi phí, được ước lượng cho nghiên cứu theo quyền của DEC-EXP-015; không phải ngưỡng chính sách và không được đưa vào API, UI hay policy. DEC-FINAL-TEST-001 giữ nguyên hiệu lực.",
    "2. `requested_credit_amount` là số tiền đề nghị tại hồ sơ, không phải EAD; LGD 0,45 và mọi tham số kinh tế là giả định. Không kết luận về tối ưu kinh tế thực tế.",
    "3. VALIDATION đã được xem nhiều lần; TRAIN_STOP đã dùng cho early stopping, Platt và stacker. Chính sách tối ưu hồi cứu trên VALIDATION là cận lạc quan trong lớp chính sách hai ngưỡng, không phải hiệu năng kỳ vọng.",
    "4. Không có định nghĩa target và horizon; không có hồ sơ bị từ chối; không mô phỏng guardrail cứng và override.",
    "5. Mọi pipeline Gold trừ B, B_R, C chứa 4 predictor R-P0-02; P2, E08, E10 mang giới hạn D2 (H2, H3) và OOF fold ngẫu nhiên (O13). Kết quả là hiệu năng quyết định của pipeline hiện có, không phải của thông tin hợp lệ tại T0.",
    "6. CI bootstrap giả định hồ sơ độc lập trong tháng; không có mã khách hàng.",
    "7. WS6 không xếp hạng và không chọn mô hình; lựa chọn thuộc TASK 05 với DEC riêng.",
    "8. Regret chỉ được tính cho chính sách khả thi cùng năng lực; quá tải của chính sách hiện tại được báo cáo riêng.",
])


class Blocked(Exception):
    """A registered gate failed: stop, keep every file, report BLOCKED."""


def path_of(key: str) -> Path:
    return REPO_ROOT / DA.guard_path(INPUTS[key][0])


def read_pq(key: str, cols: list[str]) -> pd.DataFrame:
    return pd.read_parquet(path_of(key), columns=cols)


def read_text(key: str) -> str:
    return path_of(key).read_text(encoding="utf-8")


def input_mismatches() -> list[str]:
    return [k for k, (rel, sha) in INPUTS.items() if not (REPO_ROOT / rel).is_file() or file_sha256(REPO_ROOT / rel) != sha]


def take_snapshot() -> list[D.Entry]:
    """03B-EXT §7.3 scope plus X1 (hashed) and 05_artifacts (stat only, set R)."""
    listing, warnings = git_run("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    cands, errors = D.collect_candidates(REPO_ROOT, listing, Z1_DIRS)
    extra, errors2 = D.collect_candidates(REPO_ROOT, [], ("data", "05_artifacts"))
    cands |= extra
    meta = {c for c in cands if c.startswith(Z2_DATA_DIR) and not c.startswith(Z1_DATA_EXCEPTION)}
    entries = (D.protected_snapshot(REPO_ROOT, cands - meta, WRITE_SCOPE)
               + D.protected_snapshot(REPO_ROOT, meta, WRITE_SCOPE, meta_only=(Z2_DATA_DIR,))
               + D.protected_snapshot(REPO_ROOT, [X1_REL], WRITE_SCOPE))
    return sorted(set(entries + errors + errors2 + D.git_warnings(warnings)))


def capacity(k: str, n: int) -> int:
    return math.floor(CAPACITIES[k] * n)


def scen(d: dict[str, float]) -> DA.Scenario:
    return DA.Scenario(m=d["m"], lgd=d["lgd"], rho=d["rho"], phi=d["phi"], kappa=d["kappa"])


def fin(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def reasons(*items: str | None) -> str | None:
    out = sorted({i for i in items if i})
    return ";".join(out) if out else None


def blas_threads() -> int:
    """Thread count reported by NumPy's bundled OpenBLAS (threadpoolctl cannot load DLLs from this non-ASCII path)."""
    for dll in (Path(np.__file__).parents[1] / "numpy.libs").glob("*openblas*.dll"):
        getter = getattr(ctypes.CDLL(str(dll)), "scipy_openblas_get_num_threads64_", None)
        if getter:
            return int(getter())
    return -1  # unknown: AC-11 fails


# ================================================================ AC-0 preflight
def preflight(smoke: bool) -> dict[str, Any]:
    got = plan_sha256((REPO_ROOT / PLAN).read_bytes())
    if got != APPROVED_PLAN_SHA256:
        raise Blocked(f"AC-0: plan canonical SHA-256 {got} != approved {APPROVED_PLAN_SHA256}")
    if f"## {AUTHORITY} " not in (REPO_ROOT / "DECISIONS.md").read_text(encoding="utf-8"):
        raise Blocked(f"AC-0: {AUTHORITY} is not recorded in DECISIONS.md")
    layers = D.check_layers([rel for rel, _ in INPUTS.values()], [])
    if layers["A_in_R"]:
        raise Blocked(f"AC-0: layer A intersects the restricted set R: {layers['A_in_R']}")
    bad = input_mismatches()
    if bad:
        raise Blocked(f"AC-0: input SHA-256 mismatch: {bad}")
    if not smoke:
        out = REPO_ROOT / OUT
        if (out.exists() and any(out.iterdir())) or (REPO_ROOT / CANDIDATE).exists():
            raise Blocked(f"AC-0: output guard: {OUT} or {CANDIDATE} already exists (a rerun needs Human permission)")
    return {"plan_sha_ok": True, "authority_recorded": True, "inputs_checked": len(INPUTS), "A_cap_R": []}


# ================================================================ load, AC-2, AC-3, AC-4
def load() -> dict[str, Any]:
    ids, y, month = {}, {}, {}
    for sp, key in (("train_stop", "L1"), ("validation", "L2")):
        lab = read_pq(key, ["case_id", "target", "date_decision"])
        if len(lab) != ROWS[sp] or not lab["case_id"].is_unique:
            raise Blocked(f"AC-2: labels {key} fail row count / uniqueness")
        ids[sp] = lab["case_id"].to_numpy(np.int64)
        y[sp] = lab["target"].to_numpy(np.int64)
        month[sp] = pd.to_datetime(lab["date_decision"]).dt.strftime("%Y-%m").to_numpy()
    if int(y["validation"].sum()) != VAL_DEFAULTS:
        raise Blocked("AC-2: VALIDATION default count differs from 9,913")
    joined: list[str] = []

    def aligned(key: str, sp: str, col: str, score: bool = True) -> np.ndarray:
        df = read_pq(key, ["case_id", col])
        index = pd.Index(df["case_id"].to_numpy(np.int64))
        if len(df) != ROWS[sp] or not index.is_unique:
            raise Blocked(f"AC-2: {key} row count {len(df)} / duplicate case_id")
        pos = index.get_indexer(ids[sp])
        if (pos < 0).any():
            raise Blocked(f"AC-2: {key} is missing {int((pos < 0).sum())} case_id")
        values = df[col].to_numpy(np.float64, na_value=np.nan)[pos]
        if score and not (np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1):
            raise Blocked(f"AC-2: {key}.{col} is not a probability in [0, 1]")
        joined.append(key)
        return values

    p1 = json.loads(read_text("P1"))["calibrators"]["platt"]
    platt = _platt(p1["A"], p1["B"])  # stored parameters, nothing is fitted
    scores: dict[str, dict[str, np.ndarray]] = {}
    for mid, kt, kv, col, *_ in PIPELINES:
        if mid == "tabm_avg3":
            scores[mid] = {sp: np.mean([aligned(f"C4{t}{s}", sp, "y_score") for s in (42, 43, 44)], axis=0)
                           for sp, t in (("train_stop", "t"), ("validation", "v"))}
            continue
        s = {"train_stop": aligned(kt, "train_stop", col), "validation": aligned(kv, "validation", col)}
        scores[mid] = {sp: platt.predict_proba(v) for sp, v in s.items()} if mid == "v5_platt" else s
    seeds = {}
    for s in _SEED_SHA:
        aligned(f"S{s}t", "train_stop", "platt_pd_cap400")
        seeds[s] = aligned(f"S{s}v", "validation", "platt_pd_cap400")
    c2v = aligned("C2v", "validation", "y_prob_platt")
    amount = aligned("X1", "validation", "requested_credit_amount", score=False)
    return {"ids": ids, "y": y, "month": month, "scores": scores, "seeds": seeds, "c2v": c2v, "amount": amount, "streams_joined": len(joined)}


def ac3(d: dict[str, Any]) -> dict[str, Any]:
    y, p = d["y"]["validation"], d["scores"]["v5_platt"]["validation"]
    out: dict[str, Any] = {}
    q1 = pd.read_csv(path_of("Q1"))
    q1 = q1[(q1["model"] == "v5_platt") & (q1["split"] == "validation")]
    ok = True
    for t in F.POLICY_THRESHOLDS:
        c = F.confusion_rates(y, p, t)
        ref = q1[np.isclose(q1["threshold"], t)]
        ok &= len(ref) == 1 and all(int(ref.iloc[0][k]) == c[k] for k in ("TP", "FP", "FN", "TN"))
    out["a_confusion"] = bool(ok)
    q2 = pd.read_csv(path_of("Q2")).set_index("tier")
    out["b_tiers"] = all(int(q2.loc[r["tier"], "n"]) == r["n"] and int(q2.loc[r["tier"], "defaults"]) == r["defaults"] for r in F.tier_table(y, p))
    tiers = np.stack([np.searchsorted(np.asarray(F.POLICY_THRESHOLDS), s, side="right") for s in d["seeds"].values()])
    disagree = int((tiers.max(0) != tiers.min(0)).sum())
    out["c_seed_tier_disagreement"] = disagree
    q3 = json.loads(read_text("Q3"))
    mature = np.isin(d["month"]["validation"], q3["months"])
    total = float(np.nansum(d["amount"][mature]))
    rel = abs(total - q3["total_exposure"]) / q3["total_exposure"]
    out["d_amount_total"] = {"n": int(mature.sum()), "relative_error": rel}
    diff = float(np.max(np.abs(p - d["c2v"])))
    out["e_platt_max_abs"] = diff
    out["pass"] = bool(out["a_confusion"] and out["b_tiers"] and disagree == 37_274 and int(mature.sum()) == q3["total_cases"] and rel <= 1e-9 and diff <= 1e-12)
    return out


def ast_constants(key: str, names: set[str]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for node in ast.walk(ast.parse(read_text(key))):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name) and target.id in names:
                    found[target.id] = ast.literal_eval(node.value)
    return found


def ac4() -> dict[str, Any]:
    k1 = ast_constants("K1", {"APPROVAL_PD_MAX", "DECLINE_PD_MIN"})
    k3 = ast_constants("K3", {"default_lgd", "senior_approval_credit_amount_threshold"})
    ok = (k1.get("APPROVAL_PD_MAX"), k1.get("DECLINE_PD_MIN")) == CURRENT == (F.POLICY_THRESHOLDS[0], F.POLICY_THRESHOLDS[-1])
    ok = ok and k3.get("default_lgd") == 0.45 and k3.get("senior_approval_credit_amount_threshold") == 100_000.0
    return {"pass": bool(ok), **k1, **k3}


def subsample(d: dict[str, Any], n: int = 5000) -> dict[str, Any]:
    idx = {sp: np.linspace(0, ROWS[sp] - 1, n).astype(np.int64) for sp in SPLITS}
    v = idx["validation"]
    return {**d, "ids": {sp: d["ids"][sp][idx[sp]] for sp in SPLITS}, "y": {sp: d["y"][sp][idx[sp]] for sp in SPLITS},
            "month": {sp: d["month"][sp][idx[sp]] for sp in SPLITS},
            "scores": {m: {sp: s[sp][idx[sp]] for sp in SPLITS} for m, s in d["scores"].items()},
            "seeds": {k: s[v] for k, s in d["seeds"].items()}, "c2v": d["c2v"][v], "amount": d["amount"][v]}


# ================================================================ tables
class Tables:
    """Collects CSV rows; records the E/A/L class of every metric column (AC-8) and nulls without a reason (AC-7)."""

    def __init__(self) -> None:
        self.rows: dict[str, list[dict[str, Any]]] = {}
        self.column_evidence: dict[str, dict[str, str]] = {}
        self.problems: list[str] = []

    def add(self, name: str, rows: list[dict[str, Any]], split: str, e: str = "", a: str = "", l: str = "") -> None:
        classes = {c: k for k, cols in (("E", e), ("A", a), ("L", l)) for c in cols.split()}
        level = "A" if a else "E" if e else "L"
        full = [{"label": LABEL, "evidence": level, "split": split, **r} for r in rows]
        columns = list(dict.fromkeys(c for r in full for c in r))
        full = [{c: r.get(c) for c in columns} for r in full]
        self.rows[name], self.column_evidence[name] = full, classes
        unlabelled = [c for c in columns if c not in ID_COLUMNS and c not in classes]
        if unlabelled:
            self.problems.append(f"AC-8 {name}: columns without E/A/L: {unlabelled}")
        money = [c for c in columns if "amount" in c and not c.endswith("_amount_proxy")]
        if money:
            self.problems.append(f"AC-8 {name}: amount columns without suffix: {money}")
        for i, r in enumerate(full):
            nulls = [c for c, v in r.items() if v is None and c != "reason_code"]
            if nulls and not r.get("reason_code"):
                self.problems.append(f"AC-7 {name} row {i}: null without reason_code: {nulls[:4]}")
                break
            if any(isinstance(v, (float, np.floating)) and not math.isfinite(v) for v in r.values()):
                self.problems.append(f"AC-7 {name} row {i}: non-finite value")
                break

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name, rows in self.rows.items():
            pd.DataFrame(rows).to_csv(directory / f"{name}.csv", index=False, encoding="utf-8")


# ================================================================ WS1
def action_counts(actions: np.ndarray) -> dict[str, int]:
    return {"n_approve": int((actions == DA.APPROVE).sum()), "n_review": int((actions == DA.REVIEW).sum()),
            "n_decline": int((actions == DA.DECLINE).sum())}


def quality(actions: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    total = int(y.sum())
    approved = actions == DA.APPROVE
    return {"bad_rate_approved": float(y[approved].mean()) if approved.any() else None,
            "capture_decline_review": float(y[~approved].sum() / total),
            "capture_decline": float(y[actions == DA.DECLINE].sum() / total)}


def provenance() -> list[dict[str, str]]:
    out = []
    for threshold, needle, key in ((0.03, "pd_score < 0.03", "K2"), (0.08, "pd_score < 0.08", "K2"), (0.15, "pd_score < 0.15", "K2")):
        log, _ = git_run("log", "--reverse", "--format=%h %ad %s", "--date=short", "-S", needle, "--", INPUTS[key][0])
        first = log[0].splitlines()[0] if log else "NOT_FOUND_IN_GIT_HISTORY"
        out.append({"threshold": threshold, "first_commit": first, "documented_basis": "NO_DOCUMENTED_BASIS",
                    "note": "DECISION_SUPPORT_SPEC.md:66,72 gắn nhãn [ASSUMPTION]; không tìm thấy phân tích chi phí hay thống kê trong docs/ và DECISIONS.md"})
    return out


def ws1(d: dict[str, Any], t: Tables) -> dict[str, Any]:
    y, p, month = d["y"]["validation"], d["scores"]["v5_platt"]["validation"], d["month"]["validation"]
    actions = DA.apply_thresholds(p, *CURRENT)
    base_rows = []
    for mth in ["ALL", *sorted(set(month))]:
        mask = np.ones(len(y), bool) if mth == "ALL" else month == mth
        for name, code in (("approve", DA.APPROVE), ("review", DA.REVIEW), ("decline", DA.DECLINE)):
            sel = mask & (actions == code)
            n = int(sel.sum())
            base_rows.append({"month": mth, "action": name, "n": n, "share": n / int(mask.sum()), "defaults": int(y[sel].sum()),
                              "default_rate": float(y[sel].mean()) if n else None,
                              "reason_code": reasons("LOW_N" if mask.sum() < LOW_N else None, None if n else "EMPTY_ACTION")})
    t.add("ws1_policy_baseline", base_rows, "validation", e="n share defaults default_rate")
    marginal = [DA.marginal_default_rate(y, p, thr) for thr in F.POLICY_THRESHOLDS]
    t.add("ws1_marginal_rate", marginal, "validation", e="threshold band_low band_high n defaults default_rate wilson_low wilson_high")
    seed_actions = np.stack([DA.apply_thresholds(s, *CURRENT) for s in d["seeds"].values()])
    disagree = int((seed_actions.max(0) != seed_actions.min(0)).sum())
    tiers = np.stack([np.searchsorted(np.asarray(F.POLICY_THRESHOLDS), s, side="right") for s in d["seeds"].values()])
    tier_dis = int((tiers.max(0) != tiers.min(0)).sum())
    seed_rows = [{"seed": str(s), **action_counts(a), "n_not_unanimous": None, "share_not_unanimous": None, "reason_code": "PER_SEED_ROW"}
                 for s, a in zip(d["seeds"], seed_actions)]
    for name, count in (("ALL_actions", disagree), ("ALL_tiers", tier_dis)):
        seed_rows.append({"seed": name, "n_approve": None, "n_review": None, "n_decline": None, "n_not_unanimous": count,
                          "share_not_unanimous": count / len(y), "reason_code": "SUMMARY_ROW"})
    t.add("ws1_seed_actions", seed_rows, "validation", e="n_approve n_review n_decline n_not_unanimous share_not_unanimous")
    implied = [{"threshold": thr, "cost_ratio_fn_over_fp": DA.implied_cost_ratio(thr), "implied_margin_at_lgd_045": DA.implied_margin(thr, 0.45),
                "action_boundary": thr in CURRENT} for thr in F.POLICY_THRESHOLDS]
    return {"provenance": provenance(), "implied_costs": implied, "baseline": base_rows, "marginal": marginal,
            "seed_action_disagreement": disagree, "seed_tier_disagreement": tier_dis}


# ================================================================ WS2
def stratified_indices(month: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([rng.choice(np.flatnonzero(month == m), int((month == m).sum()), replace=True) for m in np.unique(month)])


def ci(values: list[float]) -> tuple[float | None, float | None]:
    x = np.asarray(values, dtype=np.float64)
    return D.percentile_ci(x) if np.isfinite(x).any() else (None, None)


def ws2(d: dict[str, Any], t: Tables, b_t: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    y_ts, y_va = d["y"]["train_stop"], d["y"]["validation"]
    n_ts = len(y_ts)
    prep = {}
    for mid in CALIBRATED:
        values, inv = np.unique(d["scores"][mid]["train_stop"], return_inverse=True)
        prep[mid] = (values, inv, DA.make_groups(d["scores"][mid]["train_stop"], y_ts), DA.make_groups(d["scores"][mid]["validation"], y_va))
    draws: dict[tuple[str, str], dict[str, list[float]]] = {(m, c[0]): {"tau": [], "approval": [], "bad": [], "infeasible": []}
                                                            for m in CALIBRATED for c in CRITERIA}
    for _ in range(b_t):
        w = np.bincount(stratified_indices(d["month"]["train_stop"], rng), minlength=n_ts)
        for mid in CALIBRATED:
            values, inv, _, g_va = prep[mid]
            n_g = np.bincount(inv, weights=w, minlength=len(values)).astype(np.int64)
            bad_g = np.bincount(inv, weights=w * y_ts, minlength=len(values)).astype(np.int64)
            keep = n_g > 0
            g = DA.Groups(values[keep], n_g[keep], bad_g[keep])
            for name, crit, param in CRITERIA:
                sel = DA.select_threshold(g, crit, param)
                box = draws[(mid, name)]
                if sel["tau_apply"] is None:
                    box["infeasible"].append(1.0)
                    continue
                m = DA.binary_metrics(g_va, sel["tau_apply"])
                box["tau"].append(sel["tau_apply"])
                box["approval"].append(m["approval_rate"])
                box["bad"].append(np.nan if m["bad_rate_approved"] is None else m["bad_rate_approved"])
    rows = []
    for mid in CALIBRATED:
        _, _, g_ts, g_va = prep[mid]
        for name, crit, param in CRITERIA:
            picks = {"train_stop": (g_ts, DA.select_threshold(g_ts, crit, param)), "validation_hindsight": (g_va, DA.select_threshold(g_va, crit, param))}
            taus = [picks[k][1]["tau"] for k in picks]
            diff = abs(taus[0] - taus[1]) if None not in taus else None
            for split_name, (g_sel, sel) in picks.items():
                feasible = sel["tau_apply"] is not None
                on_sel = DA.binary_metrics(g_sel, sel["tau_apply"]) if feasible else {}
                on_val = DA.binary_metrics(g_va, sel["tau_apply"]) if feasible else {}
                violation = cp_low = None
                if crit == "sla" and feasible and on_val["n_approved"]:
                    k, n = on_val["bad_approved"], on_val["n_approved"]
                    cp_low = float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0
                    violation = bool(cp_low > float(param))
                box = draws[(mid, name)]
                boot = split_name == "train_stop"
                tau_lo, tau_hi = ci(box["tau"]) if boot else (None, None)
                ap_lo, ap_hi = ci(box["approval"]) if boot else (None, None)
                bad_lo, bad_hi = ci(box["bad"]) if boot else (None, None)
                rate = crit == "approval_rate"
                rows.append({
                    "model_id": mid, "criterion": name, "selection_split": split_name,
                    "tau": sel["tau"], "tau_abs_diff_ts_vs_val": diff,
                    "approval_rate_on_selection": on_sel.get("approval_rate"), "bad_rate_approved_on_selection": on_sel.get("bad_rate_approved"),
                    "approval_rate_on_validation": on_val.get("approval_rate"), "bad_rate_approved_on_validation": on_val.get("bad_rate_approved"),
                    "tpr_on_validation": on_val.get("tpr"), "fpr_on_validation": on_val.get("fpr"), "youden_j_on_validation": on_val.get("youden_j"),
                    "sla_cp_low_on_validation": cp_low, "sla_violation_on_validation": violation,
                    "low_n_approved": bool(feasible and crit == "sla" and on_val["n_approved"] < LOW_N),
                    "quantile": sel.get("quantile"), "n_tied_at_cutoff": sel.get("n_tied_at_cutoff"),
                    "realized_rate_minus_target": sel["realized_rate"] - float(param) if rate else None,
                    "boot_tau_low": tau_lo, "boot_tau_high": tau_hi, "boot_val_approval_low": ap_lo, "boot_val_approval_high": ap_hi,
                    "boot_val_bad_rate_low": bad_lo, "boot_val_bad_rate_high": bad_hi,
                    "boot_infeasible_replicates": len(box["infeasible"]) if boot else None,
                    "reason_code": reasons(sel["reason_code"], "REFERENCE_ONLY" if crit == "f1" else None,
                                           None if crit == "sla" else "NOT_APPLICABLE_SLA_COLUMNS",
                                           None if rate else "NOT_APPLICABLE_RATE_COLUMNS",
                                           None if boot else "NO_BOOTSTRAP_FOR_HINDSIGHT"),
                })
    t.add("ws2_statistical", rows, "validation",
          e="tau tau_abs_diff_ts_vs_val approval_rate_on_selection bad_rate_approved_on_selection approval_rate_on_validation "
            "bad_rate_approved_on_validation tpr_on_validation fpr_on_validation youden_j_on_validation sla_cp_low_on_validation "
            "sla_violation_on_validation low_n_approved quantile n_tied_at_cutoff realized_rate_minus_target boot_tau_low boot_tau_high "
            "boot_val_approval_low boot_val_approval_high boot_val_bad_rate_low boot_val_bad_rate_high boot_infeasible_replicates")
    return rows


# ================================================================ WS3 + WS4 (v5_platt), AC-5, AC-6
def policy_row(g: DA.Groups, s: DA.Scenario, cap: int, i: int, j: int, best_micro: int) -> dict[str, Any]:
    r = DA.regret(g, s, cap, i, j, best_micro)
    approved, bad = int(g.cn[i]), int(g.cb[i])
    return {"tau_a": fin(g.tau(i)), "tau_d": fin(g.tau(j)), "n_approve": approved, "n_review": r["n_review"], "n_decline": g.total - int(g.cn[j]),
            "bad_rate_approved": bad / approved if approved else None, "utility": r["utility"], "utility_per_case": r["utility"] / g.total,
            "overload": r["overload"], "regret": r["regret"], "regret_per_case": r["regret_per_case"], "regret_relative": r["regret_relative"],
            "reason_code": r["reason_code"]}


def ac5(g_va: DA.Groups, combos: list[dict[str, float]]) -> dict[str, Any]:
    fails: list[str] = []
    empty = 0
    for c in combos:
        s = scen(c)
        th = DA.bayes_thresholds(s)
        pts = DA.check_points(s)
        if not np.array_equal(DA.three_action_policy(pts, s), DA.argmax_actions(pts, s)):
            fails.append(f"(a) {c}")
        full = DA.capacity_allocate_groups(g_va, s, g_va.total)
        match = DA.apply_thresholds(g_va.values, full["tau_a"], full["tau_d"]) == DA.argmax_actions(g_va.values, s)
        if int(g_va.n[match].sum()) != g_va.total:
            fails.append(f"(b) {c}: {g_va.total - int(g_va.n[match].sum())} cases differ")
        if th["reason"]:
            empty += 1
        elif not (0.0 <= th["lo"] < th["hi"] <= 1.0 and th["t_ar"] < th["t_star"] < th["t_rd"]):
            fails.append(f"(c) {c}")
    return {"pass": not fails, "parameter_combinations": len(combos), "empty_band": empty, "cases_per_combination": g_va.total, "failures": fails[:5]}


def ws34(d: dict[str, Any], t: Tables, grid: dict[str, list[float]], ks: tuple[str, ...]) -> dict[str, Any]:
    y_va, p_va, amount, ids = d["y"]["validation"], d["scores"]["v5_platt"]["validation"], d["amount"], d["ids"]["validation"]
    g_va = DA.make_groups(p_va, y_va)
    g_ts = DA.make_groups(d["scores"]["v5_platt"]["train_stop"], d["y"]["train_stop"])
    combos = [dict(zip(("lgd", "m", "rho", "phi", "kappa"), v)) for v in product(*(grid[k] for k in ("lgd", "m", "rho", "phi", "kappa")))]
    check5 = ac5(g_va, combos)
    i_cur, j_cur = g_va.index(CURRENT[0]), g_va.index(CURRENT[1])
    ac6 = {"capacity_violations": 0, "allocation_check_failures": 0, "negative_regrets": 0, "overload_with_regret": 0}
    grid_rows, overload_rows = [], []
    sid = 0
    for c in combos:
        s = scen(c)
        th = DA.bayes_thresholds(s)
        in_band = {thr: None if th["reason"] else bool(th["lo"] <= thr < th["hi"]) for thr in CURRENT}
        for k in ks:
            sid += 1
            cap_va, cap_ts = capacity(k, g_va.total), capacity(k, g_ts.total)
            alloc = DA.capacity_allocate_groups(g_va, s, cap_va)
            hv = DA.hindsight_policy(g_va, s, cap_va)
            ht = DA.hindsight_policy(g_ts, s, cap_ts)
            ac6["capacity_violations"] += int(alloc["n_review"] > cap_va) + int(hv["n_review"] > cap_va) + int(ht["n_review"] > cap_ts)
            ac6["allocation_check_failures"] += int(not DA.check_capacity_allocation(g_va, s, cap_va, alloc))
            pol = {"current": policy_row(g_va, s, cap_va, i_cur, j_cur, hv["utility_micro"]),
                   "analytic": policy_row(g_va, s, cap_va, alloc["i"], alloc["j"], hv["utility_micro"]),
                   "ts_selected": policy_row(g_va, s, cap_va, g_va.index(ht["tau_a"]), g_va.index(ht["tau_d"]), hv["utility_micro"]),
                   "hindsight": policy_row(g_va, s, cap_va, hv["i"], hv["j"], hv["utility_micro"])}
            differs = [n for n, v in (*c.items(), ("K", k)) if v != {**BASE, "K": BASE_K}[n]]
            row: dict[str, Any] = {"scenario_id": sid, "selection_split": "train_stop,validation_hindsight", **c, "K": k, "capacity": cap_va,
                                   "oat_param": "base" if not differs else differs[0] if len(differs) == 1 else "multiple",
                                   "t_star": th["t_star"], "t_ar": th["t_ar"], "t_rd": th["t_rd"], "empty_band": bool(th["reason"]),
                                   "t003_in_band": in_band[0.03], "t015_in_band": in_band[0.15], "analytic_shadow_price": alloc["shadow_price"]}
            codes = [th["reason"], alloc["reason"]]
            for name, r in pol.items():
                for field in ("tau_a", "tau_d", "n_review", "utility", "overload", "regret", "regret_relative"):
                    row[f"{name}_{field}"] = r[field]
                if r["reason_code"]:
                    codes.append(f"{name.upper()}_{r['reason_code']}")
                if r["tau_a"] is None or r["tau_d"] is None:
                    codes.append("TAU_INF")
                if r["regret"] is not None:
                    ac6["negative_regrets"] += int(r["regret"] < -1e-9)
                if r["overload"]:
                    ac6["overload_with_regret"] += int(r["regret"] is not None)
                    overload_rows.append({"scenario_id": sid, "policy": name, **c, "K": k, "capacity": cap_va, "n_review": r["n_review"],
                                          "overload": r["overload"]})
            row["reason_code"] = reasons(*codes)
            grid_rows.append(row)
    params = "lgd m rho phi kappa"
    metric_cols = [c for c in grid_rows[0] if c not in ID_COLUMNS and c not in params.split()]
    t.add("ws4_grid", grid_rows, "validation", a=" ".join([params, *metric_cols]))

    summary = []
    for name in ("current", "analytic", "ts_selected"):
        for group in ("ALL", *ks):
            sub = [r for r in grid_rows if group in ("ALL", r["K"])]
            ok = [r for r in sub if r[f"{name}_overload"] == 0]
            reg = np.array([r[f"{name}_regret"] for r in ok]) / g_va.total
            rel = np.array([r[f"{name}_regret_relative"] for r in ok if r[f"{name}_regret_relative"] is not None])
            has, has_rel = len(reg) > 0, len(rel) > 0
            summary.append({"policy": name, "K_group": group, "n_scenarios": len(sub), "n_feasible": len(ok), "n_overload": len(sub) - len(ok),
                            "regret_per_case_min": float(reg.min()) if has else None, "regret_per_case_median": float(np.median(reg)) if has else None,
                            "regret_per_case_max": float(reg.max()) if has else None,
                            "regret_relative_median": float(np.median(rel)) if has_rel else None,
                            "regret_relative_max": float(rel.max()) if has_rel else None,
                            "share_regret_relative_le_1pct": float((rel <= 0.01).mean()) if has_rel else None,
                            "reason_code": None if has and has_rel else "NO_FEASIBLE_SCENARIO" if not has else "ZERO_REFERENCE"})
    t.add("ws4_regret", summary, "validation",
          a="n_scenarios n_feasible n_overload regret_per_case_min regret_per_case_median regret_per_case_max regret_relative_median "
            "regret_relative_max share_regret_relative_le_1pct")

    # ---- WS3 base scenario, variant N and variant W (amount proxy)
    s = scen(BASE)
    base_rows, senior_policies = [], {"current_0.03_0.15": DA.apply_thresholds(p_va, *CURRENT)}
    for k in CAPACITIES:
        cap_va, cap_ts = capacity(k, g_va.total), capacity(k, g_ts.total)
        alloc = DA.capacity_allocate_groups(g_va, s, cap_va)
        hv = DA.hindsight_policy(g_va, s, cap_va)
        ht = DA.hindsight_policy(g_ts, s, cap_ts)
        ac6["capacity_violations"] += int(alloc["n_review"] > cap_va) + int(hv["n_review"] > cap_va) + int(ht["n_review"] > cap_ts)
        ac6["allocation_check_failures"] += int(not DA.check_capacity_allocation(g_va, s, cap_va, alloc))
        for name, i, j, sel in (("current", i_cur, j_cur, "not_selected"), ("analytic", alloc["i"], alloc["j"], "not_selected"),
                                ("ts_selected", g_va.index(ht["tau_a"]), g_va.index(ht["tau_d"]), "train_stop"),
                                ("hindsight", hv["i"], hv["j"], "validation_hindsight")):
            r = policy_row(g_va, s, cap_va, i, j, hv["utility_micro"])
            code = r.pop("reason_code")
            if r["overload"]:
                ac6["overload_with_regret"] += int(r["regret"] is not None)
                if name != "current" and name != "ts_selected":
                    ac6["capacity_violations"] += 1
                overload_rows.append({"scenario_id": 0, "policy": name, **BASE, "K": k, "capacity": cap_va, "n_review": r["n_review"], "overload": r["overload"]})
            base_rows.append({"variant": "N", "policy": name, "selection_split": sel, "K": k, "capacity": cap_va, **r,
                              "shadow_price": alloc["shadow_price"] if name == "analytic" else None,
                              "review_cost_abs_amount_proxy": None, "utility_amount_proxy": None, "n_valid_amount_proxy": None,
                              "reason_code": reasons(code, alloc["reason"] if name == "analytic" else None, "VARIANT_N_NO_AMOUNT_COLUMNS",
                                                     "TAU_INF" if r["tau_a"] is None or r["tau_d"] is None else None)})
        senior_policies[f"analytic_base_K{k}"] = DA.apply_thresholds(p_va, alloc["tau_a"], alloc["tau_d"])
        if k == BASE_K:
            senior_policies["ts_selected_base_K0.20"] = DA.apply_thresholds(p_va, ht["tau_a"], ht["tau_d"])
    valid, invalid = DA.amount_validity(amount)
    insufficient = (~valid).mean() > 0.01
    w_violations = 0
    for k, c_abs in product(CAPACITIES, C_ABS):
        empty = {c: None for c in ("tau_a", "tau_d", "n_approve", "n_review", "n_decline", "bad_rate_approved", "utility", "utility_per_case",
                                   "overload", "regret", "regret_per_case", "regret_relative", "shadow_price")}
        row = {"variant": "W", "policy": "analytic_amount_proxy", "selection_split": "not_selected", "K": k, "capacity": None, **empty,
               "review_cost_abs_amount_proxy": c_abs, "utility_amount_proxy": None, "n_valid_amount_proxy": int(valid.sum()),
               "reason_code": "INSUFFICIENT_AMOUNT_COVERAGE"}
        if not insufficient:
            w = DA.capacity_allocate_weighted(p_va, amount, ids, s, c_abs, CAPACITIES[k])
            counts = action_counts(w["actions"])
            w_violations += int(counts["n_review"] > w["capacity"])
            approved = w["actions"] == DA.APPROVE
            row.update(capacity=w["capacity"], **counts, bad_rate_approved=float(y_va[approved].mean()) if approved.any() else None,
                       utility_amount_proxy=DA.realized_utility(w["actions"], y_va, s, amount=amount, c_abs=c_abs),
                       reason_code="VARIANT_W_NO_THRESHOLDS_NO_REGRET")
        base_rows.append(row)
    t.add("ws3_bayes_base", base_rows, "validation",
          e="bad_rate_approved n_valid_amount_proxy",
          a="capacity tau_a tau_d n_approve n_review n_decline utility utility_per_case overload regret regret_per_case regret_relative "
            "shadow_price review_cost_abs_amount_proxy utility_amount_proxy")
    t.add("ws3_overload", overload_rows, "validation", a=f"{params} capacity n_review overload")
    overload_keys = {(r["scenario_id"], r["policy"], r["K"]) for r in overload_rows}
    missing = sum(1 for r in grid_rows for n in ("current", "analytic", "ts_selected", "hindsight")
                  if r[f"{n}_overload"] and (r["scenario_id"], n, r["K"]) not in overload_keys)
    w_with_regret = sum(1 for r in base_rows if r["variant"] == "W" and r["regret"] is not None)
    ac6.update(overload_rows_missing=missing, w_capacity_violations=w_violations, w_rows_with_regret=w_with_regret)
    band = {"parameter_combinations": len(combos)}
    one_per_combo = {tuple(r[k] for k in ("lgd", "m", "rho", "phi", "kappa")): r for r in grid_rows}.values()
    band.update(empty_band=sum(r["empty_band"] for r in one_per_combo), t003_in_band=sum(bool(r["t003_in_band"]) for r in one_per_combo),
                t015_in_band=sum(bool(r["t015_in_band"]) for r in one_per_combo),
                both_in_band=sum(bool(r["t003_in_band"]) and bool(r["t015_in_band"]) for r in one_per_combo))
    return {"ac5": check5, "ac6": ac6, "base_rows": base_rows, "regret_summary": summary, "band_map": band, "n_scenarios": len(grid_rows),
            "oat": [r for r in grid_rows if r["oat_param"] != "multiple"], "senior_policies": senior_policies, "amount_invalid": invalid}


# ================================================================ WS5
def ws5(d: dict[str, Any], t: Tables, w34: dict[str, Any], senior_threshold: float) -> list[dict[str, Any]]:
    source = read_text("K2").splitlines()
    lines_008 = [str(i) for i, line in enumerate(source, 1) if "0.08" in line]
    lines_tier = [str(i) for i, line in enumerate(source, 1) if "_tier" in line or "RiskTier." in line]
    static = [
        ("A / R / D", "repository.py:515-526", "Khớp về nhãn: RECOMMEND_APPROVAL / REVIEW_REQUIRED / RECOMMEND_DECLINE là khuyến nghị; Maker–Checker quyết định cuối (KF-10-03)"),
        ("ranh giới 0,08", "repository.py dòng " + ",".join(lines_008), "Không đổi hành động A/R/D; chỉ tách nhãn tier MEDIUM/HIGH và dùng cho thống kê PD ≥ 0,08 trên dashboard"),
        ("nơi dùng tier", "repository.py dòng " + ",".join(lines_tier), "Liệt kê bằng grep"),
        ("năng lực K", "không có", "Không có số đo năng lực thẩm định; E10 giả định 20%"),
        ("thẩm quyền 2 cấp", "config.py:205", f"senior khi số tiền > {senior_threshold:,.0f} (so sánh nghiêm ngặt)"),
        ("guardrail cứng", "policy_guardrails.py HARD_BLOCK_CODES", "Không mô phỏng: cần dữ liệu ngoài prediction"),
        ("override, nhãn lag, hồ sơ bị từ chối", "không quan sát được", "Giới hạn dữ liệu (I7, KF-01-04)"),
    ]
    rows = [{"section": "mapping", "item": item, "system_reference": ref, "finding": finding, "n_review": None,
             "n_review_valid_amount_proxy": None, "n_review_over_senior_threshold_amount_proxy": None,
             "share_review_over_senior_threshold_amount_proxy": None, "reason_code": "TEXT_ROW"} for item, ref, finding in static]
    amount = d["amount"]
    valid, _ = DA.amount_validity(amount)
    for name, actions in w34["senior_policies"].items():
        review = actions == DA.REVIEW
        usable = review & valid
        over = int((amount[usable] > senior_threshold).sum())
        rows.append({"section": "senior_load", "item": name, "system_reference": "config.py:205", "finding": "tải senior_checker trong hàng thẩm định",
                     "n_review": int(review.sum()), "n_review_valid_amount_proxy": int(usable.sum()), "n_review_over_senior_threshold_amount_proxy": over,
                     "share_review_over_senior_threshold_amount_proxy": over / int(usable.sum()) if usable.any() else None,
                     "reason_code": None if usable.any() else "EMPTY_REVIEW_QUEUE"})
    t.add("ws5_mapping", rows, "validation", e="n_review n_review_valid_amount_proxy n_review_over_senior_threshold_amount_proxy "
                                               "share_review_over_senior_threshold_amount_proxy", l="system_reference finding")
    return rows


# ================================================================ WS6
def volumes(n: int) -> list[tuple[str, int, int]]:
    decline = math.floor(Fraction(CUR_DECLINE, N_VAL) * n)
    return [(f"review_{k}", decline, capacity(k, n)) for k in ("K_cur", "0.20", "0.10")]


UTILITY_SCENARIOS = {"base": BASE, **{f"lgd{lgd:.2f}_m{m:.2f}": {**BASE, "lgd": lgd, "m": m} for lgd, m in product((0.30, 0.60), (0.02, 0.10))}}
BOOT_METRICS = ("bad_rate_approved", "capture_decline_review", "capture_decline", "utility_base_per_case")


def volume_metrics(cw: np.ndarray, cy: np.ndarray, ys: np.ndarray, d_cnt: int, r_cnt: int) -> tuple[float, float, float, float]:
    """Metrics of Mode R from case weights in score order (copies of a case are identical, so boundary copies split freely)."""
    def defaults_in_top(k: int) -> int:
        if k == 0:
            return 0
        i = int(np.searchsorted(cw, k, side="left"))
        before_w = int(cw[i - 1]) if i else 0
        before_y = int(cy[i - 1]) if i else 0
        return before_y + (k - before_w) * int(ys[i])

    n, total = int(cw[-1]), int(cy[-1])
    in_d, in_dr = defaults_in_top(d_cnt), defaults_in_top(d_cnt + r_cnt)
    approve = n - d_cnt - r_cnt
    bad_a, bad_r = total - in_dr, in_dr - in_d
    s = BASE
    utility = (s["m"] * (approve - bad_a) - s["lgd"] * bad_a + (1 - s["phi"]) * s["m"] * (r_cnt - bad_r) - (1 - s["rho"]) * s["lgd"] * bad_r
               - s["kappa"] * r_cnt) / n
    return bad_a / approve, in_dr / total, in_d / total, utility


def ws6(d: dict[str, Any], t: Tables, n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    y, ids = d["y"]["validation"], d["ids"]["validation"]
    n = len(y)
    meta = {p[0]: {"model_id": p[0], "prob_type": p[4], "note": p[10] or "-", "pit_class": p[6], "level_v": p[7], "level_l": p[8], "level_p": p[9]}
            for p in PIPELINES}
    rows, volume_fail = [], 0
    for mid in ORDER:
        score = d["scores"][mid]["validation"]
        for volume, d_cnt, r_cnt in volumes(n):
            actions, tied = DA.equal_volume_actions(score, ids, d_cnt, r_cnt)
            counts = action_counts(actions)
            volume_fail += int(counts["n_decline"] != d_cnt or counts["n_review"] != r_cnt)
            utility = {f"utility_per_case_{k}": DA.realized_utility(actions, y, scen(v)) / n for k, v in UTILITY_SCENARIOS.items()}
            rows.append({**meta[mid], "policy": volume, **counts, "n_tied_split": tied, **quality(actions, y), **utility})
    levels = "pit_class level_v level_l level_p"
    util_cols = " ".join(f"utility_per_case_{k}" for k in UTILITY_SCENARIOS)
    t.add("ws6_equal_volume", rows, "validation", e="n_approve n_review n_decline n_tied_split bad_rate_approved capture_decline_review capture_decline",
          a=util_cols, l=levels)

    s = scen(BASE)
    pd_rows, pd_fail, neg = [], 0, 0
    cap = capacity(BASE_K, n)
    for mid in CALIBRATED:
        p = d["scores"][mid]["validation"]
        g = DA.make_groups(p, y)
        current = DA.apply_thresholds(p, *CURRENT)
        cur_counts = action_counts(current)
        pd_rows.append({**meta[mid], "policy": "current_0.03_0.15", "tau_a": CURRENT[0], "tau_d": CURRENT[1], **cur_counts, **quality(current, y),
                        "overload_vs_k020": max(0, cur_counts["n_review"] - cap), "utility_per_case": None, "regret": None, "regret_relative": None,
                        "reason_code": "VOLUMES_ONLY_NO_REGRET"})
        alloc = DA.capacity_allocate_groups(g, s, cap)
        pd_fail += int(not DA.check_capacity_allocation(g, s, cap, alloc)) + int(alloc["n_review"] > cap)
        best = DA.hindsight_policy(g, s, cap)
        r = DA.regret(g, s, cap, alloc["i"], alloc["j"], best["utility_micro"])
        neg += int(r["regret"] is None or r["regret"] < -1e-9)
        actions = DA.apply_thresholds(p, alloc["tau_a"], alloc["tau_d"])
        pd_rows.append({**meta[mid], "policy": "analytic_base_K0.20", "tau_a": fin(alloc["tau_a"]), "tau_d": fin(alloc["tau_d"]),
                        **action_counts(actions), **quality(actions, y), "overload_vs_k020": r["overload"], "utility_per_case": r["utility"] / n,
                        "regret": r["regret"], "regret_relative": r["regret_relative"],
                        "reason_code": reasons(alloc["reason"], r["reason_code"],
                                               "TAU_INF" if not (math.isfinite(alloc["tau_a"]) and math.isfinite(alloc["tau_d"])) else None)})
    t.add("ws6_pd_policy", pd_rows, "validation", e="n_approve n_review n_decline bad_rate_approved capture_decline_review capture_decline",
          a="tau_a tau_d overload_vs_k020 utility_per_case regret regret_relative", l=levels)

    d_cnt, r_cnt = volumes(n)[1][1:]
    order = {mid: np.lexsort((ids, -d["scores"][mid]["validation"])) for mid in ORDER}

    def metrics(weights: np.ndarray, mid: str) -> tuple[float, ...]:
        o = order[mid]
        w, ys = weights[o], y[o]
        return volume_metrics(np.cumsum(w), np.cumsum(w * ys), ys, d_cnt, r_cnt)

    ones = np.ones(n, dtype=np.int64)
    point = {mid: np.array(metrics(ones, mid)) for mid in ORDER}
    by_row = {r["model_id"]: r for r in rows if r["policy"] == "review_0.20"}
    point_mismatch = sum(not np.allclose(point[m], [by_row[m]["bad_rate_approved"], by_row[m]["capture_decline_review"], by_row[m]["capture_decline"],
                                                    by_row[m]["utility_per_case_base"]], rtol=0, atol=1e-12) for m in ORDER)
    draws = np.empty((n_boot, len(ORDER), len(BOOT_METRICS)))
    for b in range(n_boot):
        w = np.bincount(stratified_indices(d["month"]["validation"], rng), minlength=n)
        for k, mid in enumerate(ORDER):
            draws[b, k] = metrics(w, mid)
    boot_rows = []
    for k, mid in enumerate(ORDER[1:], 1):
        for j, name in enumerate(BOOT_METRICS):
            low, high = D.percentile_ci(draws[:, k, j] - draws[:, 0, j])
            boot_rows.append({"model_id": mid, "metric": name, "value": float(point[mid][j]), "reference_value": float(point[ORDER[0]][j]),
                              "delta_vs_v5_platt": float(point[mid][j] - point[ORDER[0]][j]), "ci_low": low, "ci_high": high, "replicates": n_boot})
    t.add("ws6_bootstrap", boot_rows, "validation", e="replicates", a="value reference_value delta_vs_v5_platt ci_low ci_high")
    month_rows = {str(m): int((d["month"]["validation"] == m).sum()) for m in np.unique(d["month"]["validation"])}
    return {"equal_volume": rows, "pd_policy": pd_rows, "bootstrap": boot_rows, "volume_failures": volume_fail, "pd_failures": pd_fail,
            "pd_negative_regret": neg, "point_mismatch": int(point_mismatch), "month_rows": month_rows}


# ================================================================ report
def num(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "có" if v else "không"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:.{digits}f}"


def pct(v: float | None) -> str:
    return "—" if v is None else f"{100 * v:.2f}%"


def report(res: dict[str, Any], t: Tables) -> str:
    w1, w34, w6 = res["ws1"], res["ws34"], res["ws6"]
    L = [f"# TASK 04 — Ngưỡng quyết định và phân tích kịch bản chi phí ({SPEC_ID})", "",
         f"**{LABEL}.** `promotion: NONE`, `policy_change: NONE`, `SCENARIO_ANALYSIS`, quyền: DEC-EXP-015. Không fit, không scoring, không đọc TEST.", "",
         "Nhãn bằng chứng: **E** = tính trực tiếp từ nhãn và điểm đã lưu; **A** = phụ thuộc tham số giả định; **L** = giới hạn dữ liệu.", "",
         "## Giới hạn diễn giải", "", DA.LIMITS_BEGIN, LIMITS_TEXT, DA.LIMITS_END, "",
         "## 1. WS1 — Ngưỡng hiện tại 0,03 / 0,08 / 0,15 (VALIDATION, `v5_platt`)", "", "### 1.1. Cơ sở tài liệu (L)", ""]
    L += md_table(["Ngưỡng", "Commit đầu tiên", "Cơ sở"], [[r["threshold"], r["first_commit"], r["documented_basis"]] for r in w1["provenance"]])
    L += [w1["provenance"][0]["note"] + ".", "", "### 1.2. Tỷ lệ chi phí ngầm định (A)", ""]
    L += md_table(["Ngưỡng t", "C_FN / C_FP = (1−t)/t", "Biên ngầm định m khi LGD = 0,45", "Ranh giới hành động"],
                  [[r["threshold"], num(r["cost_ratio_fn_over_fp"], 3), num(r["implied_margin_at_lgd_045"], 5), num(r["action_boundary"])] for r in w1["implied_costs"]])
    L += ["Hai ngưỡng 0,03 và 0,15 không thể cùng là ngưỡng Bayes nhị phân của một ma trận chi phí; chỉ mô hình ba hành động diễn giải được cả hai.", "",
          "### 1.3. Đặc trưng vận hành theo hành động (E)", ""]
    L += md_table(["Tháng", "Hành động", "Số hồ sơ", "Tỷ trọng", "Vỡ nợ", "Tỷ lệ vỡ nợ", "Ghi chú"],
                  [[r["month"], r["action"], num(r["n"]), pct(r["share"]), num(r["defaults"]), pct(r["default_rate"]), r["reason_code"] or ""] for r in w1["baseline"]])
    L += ["### 1.4. Tỷ lệ vỡ nợ của hồ sơ biên (E): p trong [t/1,1; 1,1t)", ""]
    L += md_table(["t", "n", "Tỷ lệ vỡ nợ", "Wilson 95%"],
                  [[r["threshold"], num(r["n"]), pct(r["default_rate"]), f"[{pct(r['wilson_low'])}; {pct(r['wilson_high'])}]"] for r in w1["marginal"]])
    n_val = res["n_validation"]
    L += ["### 1.5. Bất ổn quyết định theo seed (E, 5 seed TASK 03D)", "",
          f"Hồ sơ có **hành động** không giống nhau ở cả 5 seed: {w1['seed_action_disagreement']:,} / {n_val:,} = {pct(w1['seed_action_disagreement'] / n_val)}. "
          f"Hồ sơ có **tier** không giống nhau: {w1['seed_tier_disagreement']:,} / {n_val:,} = {pct(w1['seed_tier_disagreement'] / n_val)}.", "",
          "## 2. WS2 — Ngưỡng theo tiêu chí thống kê (`v5_platt`; 8 pipeline khác ở `tables/ws2_statistical.csv`)", "",
          "τ chọn trên TRAIN_STOP (kèm CI bootstrap) và τ hồi cứu trên VALIDATION; mọi chỉ số đo trên VALIDATION. Quy tắc: duyệt khi p < τ.", ""]
    v5 = [r for r in res["ws2"] if r["model_id"] == "v5_platt"]
    L += md_table(["Tiêu chí", "Chọn trên", "τ", "CI 95% của τ", "Tỷ lệ duyệt", "Tỷ lệ xấu nhóm duyệt", "TPR", "Vi phạm SLA"],
                  [[r["criterion"], r["selection_split"], num(r["tau"], 5),
                    "—" if r["boot_tau_low"] is None else f"[{r['boot_tau_low']:.5f}; {r['boot_tau_high']:.5f}]",
                    pct(r["approval_rate_on_validation"]), pct(r["bad_rate_approved_on_validation"]), pct(r["tpr_on_validation"]),
                    num(r["sla_violation_on_validation"])] for r in v5])
    L += ["`f1_reference` chỉ để tham chiếu.", "", "## 3. WS3 — Kịch bản cơ sở (A): m = 0,05; LGD = 0,45; ρ = 0,5; φ = 0,05; κ = 0,002", ""]
    th = DA.bayes_thresholds(scen(BASE))
    L += [f"Ngưỡng giải tích không ràng buộc: t* = {th['t_star']:.5f}; vùng thẩm định [{th['t_ar']:.5f}; {th['t_rd']:.5f}).", "",
          "Tiện ích tính trên một đơn vị số tiền mỗi hồ sơ. `hindsight` dùng nhãn VALIDATION nên chỉ là cận.", ""]
    L += md_table(["K", "Năng lực", "Chính sách", "τ_A", "τ_D", "Thẩm định", "Tỷ lệ xấu nhóm duyệt", "Tiện ích / hồ sơ", "Regret / hồ sơ", "Quá tải"],
                  [[r["K"], num(r["capacity"]), r["policy"], num(r["tau_a"], 5), num(r["tau_d"], 5), num(r["n_review"]), pct(r["bad_rate_approved"]),
                    num(r["utility_per_case"], 6), num(r["regret_per_case"], 6), num(r["overload"])] for r in w34["base_rows"] if r["variant"] == "N"])
    L += ["### 3.1. Biến thể W — proxy theo số tiền đề nghị (A)", "",
          f"Số tiền không hợp lệ: {w34['amount_invalid']}. Năng lực tính theo số hồ sơ. Không có regret.", ""]
    L += md_table(["K", "Chi phí thẩm định c", "Năng lực", "Duyệt", "Thẩm định", "Từ chối", "Tiện ích proxy (đơn vị tiền của cột)"],
                  [[r["K"], f"{r['review_cost_abs_amount_proxy']:,.0f}", num(r["capacity"]), num(r["n_approve"]), num(r["n_review"]), num(r["n_decline"]),
                    "—" if r["utility_amount_proxy"] is None else f"{r['utility_amount_proxy']:,.0f}"] for r in w34["base_rows"] if r["variant"] == "W"])
    b = w34["band_map"]
    L += [f"## 4. WS4 — Độ nhạy trên {w34['n_scenarios']:,} kịch bản giả định (A)", "",
          f"Trong {b['parameter_combinations']} tổ hợp (LGD, m, ρ, φ, κ): vùng thẩm định rỗng ở {b['empty_band']}; ngưỡng 0,03 nằm trong vùng ở {b['t003_in_band']}; "
          f"0,15 nằm trong vùng ở {b['t015_in_band']}; cả hai cùng nằm trong vùng ở {b['both_in_band']}.", "",
          "### 4.1. Regret theo chính sách (chỉ trên kịch bản khả thi)", ""]
    L += md_table(["Chính sách", "K", "Kịch bản", "Khả thi", "Quá tải", "Regret/hồ sơ trung vị", "Lớn nhất", "Regret tương đối trung vị", "Tỷ lệ kịch bản ≤ 1%"],
                  [[r["policy"], r["K_group"], r["n_scenarios"], r["n_feasible"], r["n_overload"], num(r["regret_per_case_median"], 6),
                    num(r["regret_per_case_max"], 6), pct(r["regret_relative_median"]), pct(r["share_regret_relative_le_1pct"])] for r in w34["regret_summary"]])
    L += ["Regret tương đối lớn khi tiện ích tham chiếu gần 0 (biên nhỏ); đọc cùng regret trên mỗi hồ sơ.", "",
          "### 4.2. Độ nhạy một tham số quanh mốc cơ sở", ""]
    L += md_table(["Tham số đổi", "m", "LGD", "ρ", "φ", "κ", "K", "t_AR", "t_RD", "Thẩm định (giải tích)", "Regret tương đối (giải tích)", "Regret tương đối (hiện tại)"],
                  [[r["oat_param"], r["m"], r["lgd"], r["rho"], r["phi"], r["kappa"], r["K"], num(r["t_ar"], 4), num(r["t_rd"], 4), num(r["analytic_n_review"]),
                    pct(r["analytic_regret_relative"]), "quá tải" if r["current_overload"] else pct(r["current_regret_relative"])] for r in w34["oat"]])
    L += ["## 5. WS5 — Đối chiếu nghiệp vụ", ""]
    L += md_table(["Thành phần", "Tham chiếu trong hệ thống", "Nhận xét"],
                  [[r["item"], r["system_reference"][:120], r["finding"]] for r in res["ws5"] if r["section"] == "mapping"])
    L += md_table(["Chính sách", "Hàng thẩm định", "Số hồ sơ vượt ngưỡng senior (proxy)", "Tỷ trọng"],
                  [[r["item"], num(r["n_review"]), num(r["n_review_over_senior_threshold_amount_proxy"]), pct(r["share_review_over_senior_threshold_amount_proxy"])]
                   for r in res["ws5"] if r["section"] == "senior_load"])
    L += ["## 6. WS6 — So sánh pipeline cùng năng lực (đầu vào TASK 05; thứ tự đăng ký, không xếp hạng)", "",
          "### 6.1. Mode R — cùng khối lượng (tỷ lệ vỡ nợ: E; tiện ích: A, kịch bản cơ sở)", ""]
    L += md_table(["Pipeline", "Xác suất", "Lớp PIT", "P", "Khối lượng", "Từ chối", "Thẩm định", "Tỷ lệ xấu nhóm duyệt", "Vỡ nợ bắt được (D∪R)", "Trong D", "Tiện ích / hồ sơ"],
                  [[r["model_id"], r["prob_type"], r["pit_class"], r["level_p"], r["policy"], num(r["n_decline"]), num(r["n_review"]), pct(r["bad_rate_approved"]),
                    pct(r["capture_decline_review"]), pct(r["capture_decline"]), num(r["utility_per_case_base"], 6)] for r in w6["equal_volume"]])
    L += ["### 6.2. Mode P — cùng quy tắc PD (9 pipeline hiệu chỉnh)", "",
          "Khối lượng khác nhau giữa các pipeline; chênh lệch không quy cho thuật toán (calibration so ở cấp pipeline).", ""]
    L += md_table(["Pipeline", "Chính sách", "Duyệt", "Thẩm định", "Từ chối", "Quá tải so K=0,20", "Tỷ lệ xấu nhóm duyệt", "Tiện ích / hồ sơ", "Regret tương đối"],
                  [[r["model_id"], r["policy"], num(r["n_approve"]), num(r["n_review"]), num(r["n_decline"]), num(r["overload_vs_k020"]),
                    pct(r["bad_rate_approved"]), num(r["utility_per_case"], 6), pct(r["regret_relative"])] for r in w6["pd_policy"]])
    L += [f"### 6.3. Chênh lệch so với `v5_platt` tại khối lượng K = 0,20 (bootstrap ghép cặp, B = {res['n_boot']:,}, CI phân vị 95%)", "",
          f"Tầng theo tháng: {w6['month_rows']}; tháng dưới 10.000 hồ sơ là `LOW_N`. Không p-value, không kiểm định.", ""]
    L += md_table(["Pipeline", "Chỉ số", "Giá trị", "Δ", "CI 95%"],
                  [[r["model_id"], r["metric"], num(r["value"], 6), f"{r['delta_vs_v5_platt']:+.6f}", f"[{r['ci_low']:+.6f}; {r['ci_high']:+.6f}]"]
                   for r in w6["bootstrap"]])
    L += ["## 7. Phạm vi kiểm bảo toàn", "",
          "Snapshot trước và sau chỉ phát hiện thay đổi trạng thái cuối trong phạm vi đã nêu: không phát hiện ghi rồi khôi phục, ghi ngoài phạm vi, "
          "thao tác đọc, hay ghi cùng kích thước khi mtime bị đặt lại ở vùng chỉ lấy metadata.", ""]
    return "\n".join(str(x) for x in L)


def plan_limits() -> str:
    text = (REPO_ROOT / PLAN).read_text(encoding="utf-8").replace("\r\n", "\n")
    section = text.split("\n## 10. ", 1)[1].split("\n## 11. ", 1)[0]
    return "\n".join(line for line in section.split("\n") if line[:2].rstrip(".").isdigit())


# ================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    smoke = ap.parse_args().smoke
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.monotonic()
    out = Path(tempfile.mkdtemp(prefix="t04_smoke_")) if smoke else REPO_ROOT / OUT
    n_boot, b_t = (20, 10) if smoke else (1000, 200)
    grid, ks = (SMOKE_GRID, SMOKE_K) if smoke else (GRID, tuple(CAPACITIES))
    res: dict[str, Any] = {"spec_id": SPEC_ID, "plan_sha256_canonical": APPROVED_PLAN_SHA256, "label": LABEL, "promotion": "NONE", "policy_change": "NONE",
                           "scenario_only": True, "authority": AUTHORITY, "smoke": smoke, "n_boot": n_boot, "n_boot_threshold": b_t, "seed": SEED,
                           "inputs": {k: {"path": rel, "sha256": sha} for k, (rel, sha) in INPUTS.items()}, "acceptance": {}}
    acc = res["acceptance"]
    try:
        pre = preflight(smoke)
    except Blocked as exc:
        print(f"BLOCKED: {exc}")
        return 2
    acc["AC-0"] = {"pass": True, **pre}
    print(f"[AC-0] plan SHA, authority, {len(INPUTS)} input SHA-256, layers: PASS", flush=True)
    status_before = worktree_status()
    snap_before: list[D.Entry] = []
    with PeakUss() as ram:
        def guard(stage: str) -> None:
            if ram.gb > USS_CAP_GB:
                raise Blocked(f"peak USS {ram.gb:.3f} GB > {USS_CAP_GB} GB after {stage}")
            if time.monotonic() - t0 > RUNTIME_CAP_S:
                raise Blocked(f"runtime > 45 min after {stage}")
            print(f"[{stage}] done ({time.monotonic() - t0:.0f} s, USS {ram.gb:.2f} GB)", flush=True)

        try:
            snap_before = take_snapshot()
            out.mkdir(parents=True, exist_ok=True)
            jdump(out / "protected_snapshot_before.json", [list(e) for e in snap_before])
            gaps = D.evidence_gaps(snap_before, WRITE_SCOPE)
            if gaps or any(D.is_restricted(e[0]) and e[1] == "sha256" for e in snap_before):
                raise Blocked(f"AC-1: snapshot S0 has gaps or hashed a restricted path: {gaps[:3]}")
            snap = {e[0]: e for e in snap_before}
            for k in ("K1", "K2", "K3"):
                rel, sha = INPUTS[k]
                if snap.get(rel, ("", "", ""))[2] != sha:
                    raise Blocked(f"AC-1: {rel} at S0 differs from the pinned SHA")
            guard("S0")
            d = load()
            acc["AC-2"] = {"pass": True, "rows": {sp: len(d["y"][sp]) for sp in SPLITS}, "validation_defaults": int(d["y"]["validation"].sum()),
                           "streams_joined": d["streams_joined"], "amount_invalid": DA.amount_validity(d["amount"])[1]}
            acc["AC-3"] = ac3(d)
            acc["AC-4"] = ac4()
            if not (acc["AC-3"]["pass"] and acc["AC-4"]["pass"]):
                raise Blocked(f"parity / constant check failed: AC-3={acc['AC-3']} AC-4={acc['AC-4']}")
            guard("AC-2..AC-4")
            if smoke:
                d = subsample(d)
            res["n_validation"] = len(d["y"]["validation"])
            rng_ws6, rng_ws2 = (np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2))
            tables = Tables()
            res["ws1"] = ws1(d, tables)
            guard("WS1")
            res["ws2"] = ws2(d, tables, b_t, rng_ws2)
            guard("WS2")
            w34 = ws34(d, tables, grid, ks)
            res["ws34"] = w34
            acc["AC-5"] = w34["ac5"]
            guard("WS3+WS4")
            res["ws5"] = ws5(d, tables, w34, acc["AC-4"]["senior_approval_credit_amount_threshold"])
            w34.pop("senior_policies")
            res["ws6"] = ws6(d, tables, n_boot, rng_ws6)
            guard("WS6")
            w6 = res["ws6"]
            counts6 = {**w34["ac6"], "mode_r_volume_failures": w6["volume_failures"], "mode_p_failures": w6["pd_failures"],
                       "mode_p_negative_or_missing_regret": w6["pd_negative_regret"], "bootstrap_point_mismatch": w6["point_mismatch"]}
            acc["AC-6"] = {"pass": not any(counts6.values()), **counts6}

            tables.write(out / "tables")
            expected = ["ws1_policy_baseline", "ws1_marginal_rate", "ws1_seed_actions", "ws2_statistical", "ws3_bayes_base", "ws3_overload",
                        "ws4_grid", "ws4_regret", "ws5_mapping", "ws6_equal_volume", "ws6_pd_policy", "ws6_bootstrap"]
            n_expected = math.prod(len(v) for v in grid.values()) * len(ks)
            missing = [n for n in expected if not (out / "tables" / f"{n}.csv").is_file()]
            ac7_problems = [p for p in tables.problems if p.startswith("AC-7")]
            acc["AC-7"] = {"pass": not missing and not ac7_problems and len(tables.rows["ws4_grid"]) == n_expected, "missing_tables": missing,
                           "grid_rows": len(tables.rows["ws4_grid"]), "grid_rows_expected": n_expected, "problems": ac7_problems[:10]}
            ac8_problems = [p for p in tables.problems if p.startswith("AC-8")]
            acc["AC-8"] = {"pass": not ac8_problems, "problems": ac8_problems}
            res["column_evidence"] = tables.column_evidence
            text = report(res, tables)
            check = DA.check_report(text, LIMITS_TEXT)
            verbatim = plan_limits() == LIMITS_TEXT
            acc["AC-9"] = {"pass": bool(check["pass"] and verbatim), **check, "limits_equal_plan_section_10": verbatim,
                           "limits_sha256": hashlib.sha256(LIMITS_TEXT.encode("utf-8")).hexdigest()}
            (out / "report.md").write_text(text, encoding="utf-8")
            order_ok = all(list(dict.fromkeys(r["model_id"] for r in tables.rows[n])) == want
                           for n, want in (("ws6_equal_volume", ORDER), ("ws6_pd_policy", CALIBRATED), ("ws6_bootstrap", ORDER[1:])))
            banned = sorted({c for n in tables.rows if n.startswith("ws6") for c in tables.rows[n][0] if any(w in c.lower() for w in ("rank", "best", "winner"))})
            acc["AC-10"] = {"pass": bool(order_ok and not banned), "order_ok": order_ok, "banned_columns": banned}
            failed = [k for k, v in acc.items() if not v["pass"]]
            if failed:
                raise Blocked(f"acceptance gate failed: {failed}: " + json.dumps({k: acc[k] for k in failed}, ensure_ascii=False, default=_py)[:1500])
            guard("outputs")
        except Exception as exc:  # any failure is a stop: keep every file, record the evidence, never retry
            res["blocked"] = str(exc) if isinstance(exc, Blocked) else f"unexpected error: {exc!r}"
            if not isinstance(exc, Blocked):
                res["traceback"] = traceback.format_exc()
        threads = blas_threads()
    bad_after = input_mismatches()
    snap_after = take_snapshot() if snap_before else []
    jdump(out / "protected_snapshot_after.json", [list(e) for e in snap_after])
    cmp_s = D.compare_snapshots(snap_before, snap_after) if snap_before else {"equal": False, "changed": [], "added": [], "removed": []}
    gaps1 = D.evidence_gaps(snap_after, WRITE_SCOPE)
    outside = [e for e in sorted(worktree_status() - status_before)
               if not (e[3:].startswith(OUT + "/") or e[3:] == CANDIDATE or e[3:].rstrip("/") == OUT)]
    acc["AC-1"] = {"pass": bool(cmp_s["equal"] and not gaps1 and not outside and not bad_after), "snapshot_equal": cmp_s["equal"],
                   "entries": len(snap_before), "changed": cmp_s["changed"][:20], "added": cmp_s["added"][:20], "removed": cmp_s["removed"][:20],
                   "evidence_gaps_s1": [list(e) for e in gaps1], "git_status_new_outside_write_scope": outside, "input_mismatches_after": bad_after,
                   "s0_digest": D.snapshot_digest(snap_before), "s1_digest": D.snapshot_digest(snap_after)}
    runtime = round(time.monotonic() - t0, 1)
    res["meta"] = {"runtime_s": runtime, "peak_uss_gb": round(ram.gb, 3), "blas_threads": threads, "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    acc["AC-11"] = {"pass": bool(ram.gb <= USS_CAP_GB and runtime <= RUNTIME_CAP_S and 1 <= threads <= 2), **res["meta"]}
    summary = {k: v["pass"] for k, v in sorted(acc.items())}
    if "blocked" in res or not all(summary.values()):
        (out / "run_blocked.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=_py), encoding="utf-8")
        print(f"BLOCKED: {res.get('blocked', summary)}")
        print(res.get("traceback", ""))
        print(f"evidence: {out}")
        return 1
    res["ws34"].pop("oat")  # kept in tables/ws4_grid.csv
    jdump(out / "results.json", res)
    if not smoke:
        files = {rel: file_sha256(REPO_ROOT / rel) for rel in CODE_FILES}
        files |= {p.relative_to(REPO_ROOT).as_posix(): file_sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
        jdump(REPO_ROOT / CANDIDATE, {
            "candidate_id": "CR_TASK04_DECISION_20261210", "task": "TASK-04", "spec_id": SPEC_ID, "plan_sha256_canonical": APPROVED_PLAN_SHA256,
            "authority": AUTHORITY, "label": LABEL, "promotion": "NONE", "policy_change": "NONE", "status": "READY_FOR_CODEX_REVIEW",
            "file_inventory": {rel: {"sha256": sha, "size_bytes": (REPO_ROOT / rel).stat().st_size} for rel, sha in files.items()},
            "not_hashed_restricted_path": {rel: "set R by path name; hash it outside the runner" for rel in R_PATH_CODE_FILES},
            "checks": summary, "checks_outside_runner": ["AC-12"], "meta": res["meta"]})
    print(json.dumps({"checks": summary, "meta": res["meta"], "out": str(out)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
