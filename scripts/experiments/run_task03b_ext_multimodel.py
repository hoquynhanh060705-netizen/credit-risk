"""TASK 03B-EXT (SPEC-TASK03B-EXT-MULTIMODEL-V3): fail-closed runner of the multi-model error analysis.

    .venv\\Scripts\\python.exe scripts/experiments/run_task03b_ext_multimodel.py

Order: AC-0 -> AC-3 -> Common -> Deep -> Pairs -> AC-4..AC-8. Reads only the allowlisted stored predictions (layer A); layer Z1 is read
only by `protected_snapshot` to hash; layer Z2 (set R: TEST / Lockbox / quarantine / MLflow) is `os.stat` only. No model is fitted,
refitted or scored. A failed gate stops the run and nothing is deleted. POST-LOCKBOX EXPLORATORY, promotion: NONE.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from credit_risk.evaluation import fundamentals_diagnostics as F  # noqa: E402
from credit_risk.evaluation import multimodel_diagnostics as D  # noqa: E402
from credit_risk.mlops.metrics import compute_credit_risk_metrics  # noqa: E402
from credit_risk.models.calibration import ProbabilityCalibrator, compute_brier_score, compute_ece, compute_log_loss  # noqa: E402
from credit_risk.models.e10_skew_fix_and_routing import regime_of  # noqa: E402
from credit_risk.models.v5_pit_remediation import file_sha256, metric_block, plan_sha256, weekly_gini  # noqa: E402
from run_task03b_diagnostics import f, md_table, num, pct, score_psi  # noqa: E402
from run_v5_sr11_7_clean import PeakUss  # noqa: E402

SPEC_ID = "SPEC-TASK03B-EXT-MULTIMODEL-V3"
LABEL = D.LABEL
PLAN = "docs/plans/plan_task03b_ext_multimodel_error_analysis.md"
APPROVED_PLAN_SHA256 = "cd544e61b677dfb1c3252ab09d7b4996841ab0129aeaf96e7999d1c43e1d2d0b"  # Human approval 2026-12-08
OUT = "reports/experiments/task03b_ext_multimodel"
CANDIDATE = "docs/handoffs/cr_task03b_ext_multimodel_candidate.json"
WRITE_SCOPE = (OUT, CANDIDATE)
CODE_FILES = ["src/credit_risk/evaluation/multimodel_diagnostics.py", "scripts/experiments/run_task03b_ext_multimodel.py", PLAN]
R_PATH_CODE_FILES = ["tests/unit/test_multimodel_diagnostics.py"]  # set R (§3.0): never read, not even to hash
Z1_DIRS = ("models", "kaggle_staging/data", "data/processed/model_runs/20261005T185700_73caf4be66", "reports", "docs", "src", "scripts", "tests")
Z2_DATA_DIR, Z1_DATA_EXCEPTION = "data/", "data/processed/model_runs/20261005T185700_73caf4be66/"

M_ = "models/challenger_v5/"
_I: dict[str, tuple[str, str]] = {
    "L1": ("kaggle_staging/data/y_train_stop_v2.parquet", "82fb5b3aebcf8aa309c16392527c0a0b369e59143152b02814e174f6b823dad9"),
    "L2": ("kaggle_staging/data/y_validation_v2.parquet", "b4d1324803e3067610e3b1c8feb802b584d1c9c4303d1fdc921e1a8c973068f6"),
    "G1": (M_ + "hetero_gnn/diagnostics_validation_e08_hetero_gnn.parquet", "bb829ae449478595af036bd770edd07b80497f70708eb0b78067c27f2f279fd0"),
    "G2": (M_ + "depth2/diagnostics_validation_p2_depth2.parquet", "ba24ce3c6ab6f68a15c361e9d786bee9632fc3947e7d147c25ce1851e44f083a"),
    "P1": (M_ + "calibrated/calibrator_params.json", "01aa15dc0921980867199b88dafde754b348e0339689138e42f217de42265121"),
    "H1f": ("data/processed/model_runs/20261005T185700_73caf4be66/predictions_validation.parquet",
            "c7e25506ca30eb98cd02e1e43dd8763030a76bdfa18d92f78435433f8ccdf01a"),
    "H2f": ("data/processed/model_runs/20261005T185700_73caf4be66/baseline_summary.json",
            "66d8340827be6064a7ef136699eba8612390de5a6afd6ef7ce62bd820f9c9852"),
    "H3f": ("models/champion_a/metrics.json", "eec9ccefc7cbb5a623367ad45d5ad91332063f44b4d3b91eab5e7fbcbed43f0e"),
    "C1t": (M_ + "predictions_train_stop_clean_3way.parquet", "f63a0e414a6600421f5846185893d34dc1519153f8c40a6ee7e0bc3ca0054578"),
    "C1v": (M_ + "predictions_validation_clean_3way.parquet", "7ac51fde80316003e0e172e7b311c2955e8c4f0ac8d10995ce0f5e6eedfe9150"),
    "C2v": (M_ + "calibrated/predictions_validation_calibrated.parquet", "7917021bd46e559882e09baa5f0e3f14bcf3a256937d621b8e66cfe55e8be3b9"),
    "C3t": (M_ + "sr11_7_clean/predictions_train_stop.parquet", "73328e70de3626dab4a135984c1c79a2e5b3e65d2d562e6e8d21af5cfe511543"),
    "C3v": (M_ + "sr11_7_clean/predictions_validation.parquet", "6862f4bc1f1864a447460e433eaa264003c86861d19a6f99a173d698b5b56f57"),
    "C4t42": (M_ + "tabm/predictions_train_stop_tabm_mini_ple_seed42.parquet", "53cc05d24b842820f5f54552aa9fb5e222e5ac42827f250570cceeacc5aa0442"),
    "C4t43": (M_ + "tabm/predictions_train_stop_tabm_mini_ple_seed43.parquet", "a5596ac83bfff8e14680eeccbbb150800672794c696563c5c3b51729484d7ee0"),
    "C4t44": (M_ + "tabm/predictions_train_stop_tabm_mini_ple_seed44.parquet", "474481f053c018f80ea90809ff1886715702b61655e1d2da84d80a707e2307b4"),
    "C4v42": (M_ + "tabm/predictions_validation_tabm_mini_ple_seed42.parquet", "b5e4ed8aade01bb3709f68fa265c66d260193bb6115680f54bb83b9e46b91f6f"),
    "C4v43": (M_ + "tabm/predictions_validation_tabm_mini_ple_seed43.parquet", "041c2f0b10a69cd45aeff4a7394577cbbf0afd4c5e96e7a39d1f4360e9257719"),
    "C4v44": (M_ + "tabm/predictions_validation_tabm_mini_ple_seed44.parquet", "a3918b8228810b75ff1eadd713d1da1f138afa3dcb0eebd6c73fda980e5bf487"),
    "C4xt": (M_ + "tabm/predictions_train_stop_tabm.parquet", "f9be98e4b25273981a807634b09218e3cc0c35e6713bdb56bc4241a6ee4890fb"),
    "C4xv": (M_ + "tabm/predictions_validation_tabm.parquet", "c31c99f74530f624af9c6e267929eca935ae72f8aacc0cf16b95ff3619b268f7"),
    "C5t": (M_ + "ensemble/predictions_train_stop_ensemble_track1_logit_stack.parquet", "0350d1abfafd885b499dcda3c29ab190039862475956d14c2ad1273a5042e309"),
    "C5v": (M_ + "ensemble/predictions_validation_ensemble_track1_logit_stack.parquet", "54b4d18ab3347389070e48bd15b8f348cb5b16d1405b82115b686b38ac2cffbd"),
    "C6t": (M_ + "depth2/predictions_train_stop_lgbm_p2_seq.parquet", "1a21ec4ffc3932c39c9d6207afa1e813267ebdab5ef367b2deb11b5945b0ef27"),
    "C6v": (M_ + "depth2/predictions_validation_lgbm_p2_seq.parquet", "b676d11b4d2fc5ad4c9c129793d9e6c037cc23f3e113db5af554f2e613005e39"),
    "C7t": (M_ + "hetero_gnn/predictions_train_stop_ens_p2_gnn_tabm.parquet", "d4b873f434b085860c8b47b3f18f2770c153d60d76ee63fce6e15f75ae2f0a8a"),
    "C7v": (M_ + "hetero_gnn/predictions_validation_ens_p2_gnn_tabm.parquet", "778111824996952300dc5a182ee676731cada2e92d3a0e993ef83e5f666cdbe7"),
    "T1t": (M_ + "pit_remediation/B/predictions_train_stop.parquet", "decc7b6cf8af59292e5ab045aa29a819d785b96e541575a3e12fe1016bb1a5e7"),
    "T1v": (M_ + "pit_remediation/B/predictions_validation.parquet", "df2a837cd8f7e311f20d9a5e2aeca2ef2657b252dc2da7816d6bc89014de6298"),
    "T2t": (M_ + "pit_remediation/B_R/predictions_train_stop.parquet", "3787bf556c6c16734d5aab20a5eb0f80de62614b18d3fc0f50293d1b647d4955"),
    "T2v": (M_ + "pit_remediation/B_R/predictions_validation.parquet", "e1bd33789b49cf8088b1794b0dc90bc32e73fdf82b882f4475984855ecf8f74b"),
    "T3t": (M_ + "pit_remediation/C/predictions_train_stop.parquet", "2b12d03362a5e7db5a0e8d5d09f6e96e05374459f56bfaaaa21a227360575533"),
    "T3v": (M_ + "pit_remediation/C/predictions_validation.parquet", "0e410b95178a5869bbf5befc126afed1d3815fefdee913fd3f4a864915a37d30"),
    "T4t": (M_ + "sequence/predictions_train_stop_lgbm_static16.parquet", "bf1baa4d70594788014456a6bf60723d0c4d239adc37e6ee6c6a66af92a42d85"),
    "T4v": (M_ + "sequence/predictions_validation_lgbm_static16.parquet", "2ffb53e8bb71dea712a35718d54a008a333836f468d79c80bc2145023476e24c"),
    "T5t": (M_ + "sequence/predictions_train_stop_lgbm_e06.parquet", "fcd9d84e32e0523a15c4144876adf47b5dcbb365fd02b46776bdc8f1db5e13f7"),
    "T5v": (M_ + "sequence/predictions_validation_lgbm_e06.parquet", "27422c4b26b3d090ca3ecee99b989d46c0b75b4e533716ad4b2a29567fee2248"),
    "T6t": (M_ + "depth2/predictions_train_stop_lgbm_p2_cba2.parquet", "e526b1a8935313d83610cde15d8a557720abc5c0ce379a64f76a6e89a721a746"),
    "T6v": (M_ + "depth2/predictions_validation_lgbm_p2_cba2.parquet", "f3598fa353e2fcbc53b1655adea7b38262759156318406ed2984c136710c9c53"),
    "T7t": (M_ + "depth2/predictions_train_stop_ens_p2_tabm.parquet", "a4a86d2a91536da1de1e24cfc91f4c85179f3ff862100a2dff92fea67b47890b"),
    "T7v": (M_ + "depth2/predictions_validation_ens_p2_tabm.parquet", "af02f1addde8e913302ae5e8c33282b1513af6b35bbe5eb8ba194ca2e39a7256"),
    "T8t": (M_ + "hetero_gnn/predictions_train_stop_lgbm_p2_graph_static.parquet", "e2a6fc7932b7e22a204fffb04e8ee24f76706e5e1530447cd716a577adc62df6"),
    "T8v": (M_ + "hetero_gnn/predictions_validation_lgbm_p2_graph_static.parquet", "a6961084699526b7acc866fdee7bea201d12869188ed16d2ac729856598f04a8"),
    "T9t": (M_ + "hetero_gnn/predictions_train_stop_lgbm_p2_e08_full.parquet", "909f1c85d4ba29f5c36bb8416149e8c7016f7bbf02d28958900391870fe5e9cd"),
    "T9v": (M_ + "hetero_gnn/predictions_validation_lgbm_p2_e08_full.parquet", "a2ce48c414097b0571416503868c9ea5210f280faca6cc9fd26fe214e8593c24"),
    "T10t": (M_ + "e10_routing/predictions_train_stop_ens_e10_static.parquet", "931baa95fe7ad6c51a60b52efd9ba43fa70578936649fcac9425bab1e6f0035e"),
    "T10v": (M_ + "e10_routing/predictions_validation_ens_e10_static.parquet", "019da72ee9d92f34936eec1cc557983047551dee7ba7129ba469af3dc9d78d27"),
    "T11t": (M_ + "e10_routing/predictions_train_stop_ens_e10_gated_lr.parquet", "e01568146bd39f2db329a608f7cdf4bc2a0ae15d4561fb802464cbd8de4e060e"),
    "T11v": (M_ + "e10_routing/predictions_validation_ens_e10_gated_lr.parquet", "40f06ea3b8d9bf55d911531418da259422ab50cccd30c8aaf515f43e4cd1cebf"),
    "R1": ("reports/experiments/e02_calibration_audit.json", "f2b8c6fe0a378ec31bf2f03298b8e621a1e909a0c06c08ae32f7fa880e019213"),
    "R2": ("reports/experiments/task03b_diagnostics/results.json", "4971ee87dde9fe9cc5ff0944c427d881e93f47e16e1db17cf5cc0fcc54cd7c98"),
    "R3": ("reports/experiments/v5_sr11_7_clean_audit.json", "85008c2add1eb84ffc04006dea4bc217feb205ba95740a39d3af21ba7aaa606e"),
    "R4": ("reports/experiments/e06_e07_sequence_audit.json", "f6ce1b53cfc47446ae3a178f0975438021fbd2fdacdb5998b343aed0aac6e8eb"),
    "R5": ("reports/experiments/e05_ensemble_audit.json", "26b667bbb065f237236b13c85919d4055083f9392292daafc66e0f725862d9ff"),
    "R6": ("reports/experiments/p2_e09_bureau_depth2_audit.json", "4761c2cc4bae52afe93dfa1e7c5c531cd8178ef14ce2522313357af01abae815"),
    "R7": ("reports/experiments/e08_hetero_gnn_audit.json", "7aa224f8c3dcf1d833d70e3d6dbf46e15b995ce90591c1b03fac131b25db219d"),
    "R8": ("reports/experiments/e10_skew_fix_and_routing_audit.json", "b6c7b527608470733261c7dd916b8f87a3c9c0c269997efd62049c4183559efb"),
    "R9": ("reports/experiments/v5_pit_remediation_audit.json", "59989a1d7885534d09e4769bbf4cd572ad0b4b474a0dd94b90d8058a72ba934a"),
}
INPUTS = _I
SPLITS = ("train_stop", "validation")
ROWS = {"train_stop": 241_856, "validation": 226_794}
VAL_DEFAULTS = 9_913
NAIVE_P = 0.030864001524148216
GROUP_COUNTS = {"NO_HISTORY_TOTAL": 9_429, "NEITHER": 7_604, "BOTH": 185_260, "ONLY_CBA": 32_201, "ONLY_PREV": 1_729}
BOOTSTRAP_B, BOOTSTRAP_SEED, REPRO_B = 2000, 20261208, 50
USS_CAP_GB, RUNTIME_CAP_S = 3.5, 120 * 60
THRESHOLDS = F.POLICY_THRESHOLDS

GROUP1 = ["naive", "lr_legacy", "champion_a_legacy"]
GROUP2 = ["v5_raw", "v5_platt", "sr11_7_platt", "tabm_avg3", "e05_logit_stack_t1", "lgbm_p2_seq", "e08_ens_p2_gnn_tabm"]
GROUP3 = ["B", "B_R", "C", "lgbm_static16", "lgbm_e06", "lgbm_p2_cba2", "ens_p2_tabm", "lgbm_p2_graph_static", "lgbm_p2_e08_full",
          "ens_e10_static", "ens_e10_gated_lr"]
GROUP_OF = {**{m: 1 for m in GROUP1}, **{m: 2 for m in GROUP2}, **{m: 3 for m in GROUP3}}
PROB_TYPE = {"naive": "hằng", "lr_legacy": "raw", "champion_a_legacy": "raw", "v5_raw": "raw", "v5_platt": "Platt", "sr11_7_platt": "Platt",
             "tabm_avg3": "raw", "e05_logit_stack_t1": "stacker", "lgbm_p2_seq": "raw", "e08_ens_p2_gnn_tabm": "stacker", "B": "Platt",
             "B_R": "Platt", "C": "Platt", "lgbm_static16": "raw", "lgbm_e06": "raw", "lgbm_p2_cba2": "raw", "ens_p2_tabm": "stacker",
             "lgbm_p2_graph_static": "raw", "lgbm_p2_e08_full": "raw", "ens_e10_static": "stacker", "ens_e10_gated_lr": "stacker"}
GOLD_SINGLE = {  # model -> (train_stop key, validation key); score column y_score
    "e05_logit_stack_t1": ("C5t", "C5v"), "lgbm_p2_seq": ("C6t", "C6v"), "e08_ens_p2_gnn_tabm": ("C7t", "C7v"), "lgbm_static16": ("T4t", "T4v"),
    "lgbm_e06": ("T5t", "T5v"), "lgbm_p2_cba2": ("T6t", "T6v"), "ens_p2_tabm": ("T7t", "T7v"), "lgbm_p2_graph_static": ("T8t", "T8v"),
    "lgbm_p2_e08_full": ("T9t", "T9v"), "ens_e10_static": ("T10t", "T10v"), "ens_e10_gated_lr": ("T11t", "T11v")}
PIT = {"B": ("T1t", "T1v"), "B_R": ("T2t", "T2v"), "C": ("T3t", "T3v")}
HYPOTHESES = [("H1", "tabm_avg3", "v5_raw"), ("H2", "e05_logit_stack_t1", "v5_platt"), ("H3", "sr11_7_platt", "v5_platt"),
              ("H4", "lgbm_p2_seq", "v5_raw"), ("H5", "e08_ens_p2_gnn_tabm", "v5_platt")]
SECONDARY = [("S1", "B", "v5_platt"), ("S2", "B_R", "B"), ("S3", "C", "B_R"), ("S4", "lgbm_e06", "lgbm_static16"), ("S5", "lgbm_p2_cba2", "v5_raw"),
             ("S6", "lgbm_p2_seq", "lgbm_p2_cba2"), ("S7", "lgbm_p2_graph_static", "lgbm_p2_seq"), ("S8", "lgbm_p2_e08_full", "lgbm_p2_graph_static"),
             ("S9", "ens_p2_tabm", "lgbm_p2_seq"), ("S10", "e08_ens_p2_gnn_tabm", "ens_p2_tabm"), ("S11", "ens_e10_static", "e08_ens_p2_gnn_tabm"),
             ("S12", "ens_e10_gated_lr", "ens_e10_static")]
PRIMARY_METRICS = ("ap", "log_loss", "brier", "ece", "gap_all", "capture10")

NOTE_IID = ("CI giả định các hồ sơ độc lập (i.i.d.). Dữ liệu không có mã khách hàng xuyên hồ sơ và các hồ sơ cùng tuần, tháng chịu chung "
            "cú sốc, nên CI có thể hẹp hơn thực tế. CI không bao gồm bất định của mô hình (tham số, hyperparameter, seed) hay của shift.")
NOTE_STOP = ("TRAIN_STOP đã được dùng để chọn hyperparameter, early stopping, fit Platt và fit stacker, nên chỉ số trên tập này có nguy cơ lạc quan "
             "(không khẳng định mọi chỉ số chắc chắn bị chệch lên).")
NOTE_DELONG = "SE, CI và p của DeLong chỉ chính xác tới 6 chữ số do helper làm tròn; khi Δ hoặc SE nhỏ cùng bậc 1e-6, kết quả bị giới hạn bởi độ chính xác này."
NOTE_LOWN = "LOW_N là cảnh báo mô tả về độ bất định lấy mẫu (n < 10.000 hoặc < 200 vỡ nợ), không phải tiêu chuẩn ý nghĩa thống kê và không dùng để loại nhóm."
NOTE_NULL = "Giá trị null kèm reason_code nghĩa là không xác định theo định nghĩa, không phải bằng 0."


class Blocked(Exception):
    """A registered gate failed: stop, keep every file, report BLOCKED."""


def inp(key: str) -> Path:
    return REPO_ROOT / INPUTS[key][0]  # the ONLY accessor of layer-A content


def read_json(key: str) -> Any:
    return json.loads(inp(key).read_text(encoding="utf-8"))


def read_pq(key: str, cols: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(inp(key), columns=cols)


def input_mismatches() -> list[str]:
    return [k for k, (rel, sha) in INPUTS.items() if not (REPO_ROOT / rel).is_file() or file_sha256(REPO_ROOT / rel) != sha]


def git_run(*args: str) -> tuple[list[str], str]:
    proc = subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True)
    return [e for e in proc.stdout.decode("utf-8").split("\0") if e], proc.stderr.decode("utf-8", errors="replace")


def worktree_status() -> set[str]:
    return set(git_run("status", "--porcelain=v1", "-z", "--untracked-files=all")[0])


def take_snapshot() -> list[D.Entry]:
    """Z1 = git candidates + listed dirs (hashed); Z2 = set R, the rest of data/, git-listed mlruns/ (os.stat only). R is filtered inside
    protected_snapshot. Collection errors are kept as 'unreadable*' entries of the snapshot."""
    listing, warnings = git_run("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    cands, errors = D.collect_candidates(REPO_ROOT, listing, Z1_DIRS)
    data_files, errors2 = D.collect_candidates(REPO_ROOT, [], ("data",))
    cands |= data_files
    meta = {c for c in cands if c.startswith(Z2_DATA_DIR) and not c.startswith(Z1_DATA_EXCEPTION)}
    entries = D.protected_snapshot(REPO_ROOT, cands - meta, WRITE_SCOPE) + D.protected_snapshot(REPO_ROOT, meta, WRITE_SCOPE, meta_only=(Z2_DATA_DIR,))
    return sorted(set(entries + errors + errors2 + D.git_warnings(warnings)))


def jdump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=_py), encoding="utf-8")


def _py(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"not JSON serialisable: {type(v)}")


# ================================================================ AC-0
def preflight() -> dict[str, Any]:
    got = plan_sha256((REPO_ROOT / PLAN).read_bytes())
    if got != APPROVED_PLAN_SHA256:
        raise Blocked(f"AC-0a: plan canonical SHA-256 {got} != approved {APPROVED_PLAN_SHA256}")
    bad = input_mismatches()
    if bad:
        raise Blocked(f"AC-0b: input SHA-256 mismatch: {bad}")
    out = REPO_ROOT / OUT
    if out.exists() and any(out.iterdir()):
        raise Blocked(f"AC-0c: output guard: {OUT} is not empty")
    if (REPO_ROOT / CANDIDATE).exists():
        raise Blocked(f"AC-0c: output guard: {CANDIDATE} already exists")
    layers = D.check_layers([rel for rel, _ in INPUTS.values()], [])
    if layers["A_in_R"]:
        raise Blocked(f"AC-0d: layer A intersects the restricted set R: {layers['A_in_R']}")
    return {"plan_sha_ok": True, "inputs_checked": len(INPUTS), "A_cap_R": layers["A_in_R"]}


# ================================================================ load + AC-3
def _platt(a: float, b: float) -> ProbabilityCalibrator:
    cal = ProbabilityCalibrator("platt")
    cal.params, cal.is_fitted = {"method": "platt", "A": a, "B": b}, True  # applies a STORED mapping; nothing is fitted
    return cal


def _frame_checks(df: pd.DataFrame, sp: str, ids: np.ndarray, y: np.ndarray, col: str) -> dict[str, Any]:
    s = df[col].to_numpy(np.float64)
    return {"rows_ok": len(df) == ROWS[sp], "unique_ids": bool(df["case_id"].is_unique), "order_ok": bool(np.array_equal(df["case_id"].to_numpy(), ids)),
            "y_true_ok": None if "y_true" not in df else bool(np.array_equal(df["y_true"].to_numpy(), y)),
            "finite_01": bool(np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1)}


def load_all() -> dict[str, Any]:
    l1, l2 = read_pq("L1"), read_pq("L2")
    y = {"train_stop": l1["target"].to_numpy(np.int32), "validation": l2["target"].to_numpy(np.int32)}
    ids = {"train_stop": l1["case_id"].to_numpy(), "validation": l2["case_id"].to_numpy()}
    dates = {"train_stop": l1["date_decision"], "validation": l2["date_decision"]}
    months = {sp: pd.to_datetime(dates[sp]).dt.strftime("%Y-%m").to_numpy() for sp in SPLITS}
    label_ok = all(len(y[sp]) == ROWS[sp] and len(np.unique(ids[sp])) == ROWS[sp] for sp in SPLITS) and int(y["validation"].sum()) == VAL_DEFAULTS
    S: dict[str, dict[str, Any]] = {}

    def add(model: str, s: dict[str, np.ndarray], checks: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
        S[model] = {"s": s, "checks": checks, **(extra or {})}

    # --- V5
    v5 = {sp: read_pq(k) for sp, k in (("train_stop", "C1t"), ("validation", "C1v"))}
    chk = {sp: _frame_checks(v5[sp], sp, ids[sp], y[sp], "y_score") for sp in SPLITS}
    raw = {sp: v5[sp]["y_score"].to_numpy(np.float64) for sp in SPLITS}
    add("v5_raw", raw, chk)
    p1 = read_json("P1")["calibrators"]["platt"]
    platt = _platt(p1["A"], p1["B"])
    add("v5_platt", {sp: platt.predict_proba(raw[sp]) for sp in SPLITS}, chk)
    c2v = read_pq("C2v")
    S["v5_platt"]["c2v_max_abs"] = float(np.max(np.abs(S["v5_platt"]["s"]["validation"] - c2v["y_prob_platt"].to_numpy(np.float64))))
    S["v5_platt"]["c2v_order_ok"] = bool(np.array_equal(c2v["case_id"].to_numpy(), ids["validation"]))
    # --- SR11-7 (Platt of R3 applied to raw_pd must reproduce calibrated_pd)
    r3 = read_json("R3")
    sr = {sp: read_pq(k) for sp, k in (("train_stop", "C3t"), ("validation", "C3v"))}
    chk = {sp: _frame_checks(sr[sp], sp, ids[sp], y[sp], "calibrated_pd") for sp in SPLITS}
    sr_platt = _platt(r3["platt"]["A"], r3["platt"]["B"])
    add("sr11_7_platt", {sp: sr[sp]["calibrated_pd"].to_numpy(np.float64) for sp in SPLITS}, chk,
        {"sr_raw": {sp: sr[sp]["raw_pd"].to_numpy(np.float64) for sp in SPLITS},
         "sr_platt_max_abs": {sp: float(np.max(np.abs(sr_platt.predict_proba(sr[sp]["raw_pd"].to_numpy(np.float64)) - sr[sp]["calibrated_pd"].to_numpy(np.float64))))
                              for sp in SPLITS}})
    # --- TabM: 3 seeds, mean of probabilities
    seeds, seed_chk = {}, {}
    for sp, tag in (("train_stop", "t"), ("validation", "v")):
        fr = [read_pq(f"C4{tag}{sd}") for sd in (42, 43, 44)]
        seeds[sp] = [d["y_score"].to_numpy(np.float64) for d in fr]
        seed_chk[sp] = {f"seed{sd}": _frame_checks(d, sp, ids[sp], y[sp], "y_score") for sd, d in zip((42, 43, 44), fr)}
    avg = {sp: D.mean_of_seeds([ids[sp]] * 3, seeds[sp]) for sp in SPLITS}
    tchk = {sp: {k: all(v[k] for v in seed_chk[sp].values() if v[k] is not None) for k in ("rows_ok", "unique_ids", "order_ok", "y_true_ok", "finite_01")} for sp in SPLITS}
    x = {sp: read_pq(k)["y_score"].to_numpy(np.float64) for sp, k in (("train_stop", "C4xt"), ("validation", "C4xv"))}
    dx = max(float(np.max(np.abs(avg[sp] - x[sp]))) for sp in SPLITS)
    add("tabm_avg3", avg, tchk, {"seeds": seeds, "tabm_file_max_abs": dx, "tabm_file_is_3seed_mean": bool(dx <= 1e-12)})
    # --- single-file Gold streams and PIT variants
    for model, (kt, kv) in GOLD_SINGLE.items():
        fr = {"train_stop": read_pq(kt), "validation": read_pq(kv)}
        add(model, {sp: fr[sp]["y_score"].to_numpy(np.float64) for sp in SPLITS}, {sp: _frame_checks(fr[sp], sp, ids[sp], y[sp], "y_score") for sp in SPLITS})
    for model, (kt, kv) in PIT.items():
        fr = {"train_stop": read_pq(kt), "validation": read_pq(kv)}
        add(model, {sp: fr[sp]["calibrated_pd"].to_numpy(np.float64) for sp in SPLITS},
            {sp: _frame_checks(fr[sp], sp, ids[sp], y[sp], "calibrated_pd") for sp in SPLITS})
    # --- legacy (VALIDATION only; join by case_id to L2)
    h1 = read_pq("H1f")
    leg = {}
    for model, src in (("naive", "naive"), ("lr_legacy", "logistic_regression"), ("champion_a_legacy", "lightgbm")):
        sub = D.legacy_filter(h1, src, ROWS["validation"])
        pos = pd.Index(sub["case_id"].to_numpy()).get_indexer(ids["validation"])
        set_ok = bool((pos >= 0).all() and len(np.unique(pos)) == ROWS["validation"])
        s_file = sub["y_score"].to_numpy(np.float64)
        y_file = sub["y_true"].to_numpy(np.int32)
        s_al = s_file[pos] if set_ok else s_file
        y_ok = bool(set_ok and np.array_equal(y_file[pos], y["validation"]))
        s_ok = bool(np.isfinite(s_file).all() and s_file.min() >= 0 and s_file.max() <= 1)
        add(model, {"validation": s_al}, {"validation": {"rows_ok": True, "unique_ids": True, "order_ok": set_ok, "y_true_ok": y_ok, "finite_01": s_ok}},
            {"legacy_file_order": (y_file, s_file)})
        leg[model] = src
    # --- history groups
    g1, g2 = read_pq("G1"), read_pq("G2")
    g_ok = bool(np.array_equal(g1["case_id"].to_numpy(), ids["validation"]) and np.array_equal(g2["case_id"].to_numpy(), ids["validation"]))
    regime = regime_of(g1["e08_k_prev"].to_numpy(), g1["e08_k_cba"].to_numpy())
    masks = {k: regime == k for k in ("BOTH", "ONLY_CBA", "ONLY_PREV", "NEITHER")}
    masks["NO_HISTORY_TOTAL"] = (g2["diag_cba2_coverage_state"].to_numpy() < 2) & (g2["diag_cbb2_coverage_state"].to_numpy() < 2)
    return {"y": y, "ids": ids, "dates": dates, "months": months, "label_ok": bool(label_ok), "streams": S, "masks": masks, "groups_ok": g_ok,
            "platt_v5": dict(p1), "legacy_source": leg}


def published_six() -> dict[str, dict[str, dict[str, float]]]:
    def pick(d: dict[str, Any]) -> dict[str, float]:
        return {"roc_auc": d["roc_auc"], "ap": d["pr_auc"], "log_loss": d["log_loss"], "brier": d["brier"], "ece": d["ece"]}

    r4, r5, r6, r7, r8 = (read_json(k) for k in ("R4", "R5", "R6", "R7", "R8"))
    src = {"tabm_avg3": r4["metrics"]["tabm_3seed_avg"], "e05_logit_stack_t1": r5["candidates"]["track1_logit_stack"],
           "lgbm_static16": r4["metrics"]["lgbm_static16"], "lgbm_e06": r4["metrics"]["lgbm_e06"],
           "lgbm_p2_cba2": r6["metrics"]["lgbm_p2_cba2"], "lgbm_p2_seq": r6["metrics"]["lgbm_p2_seq"], "ens_p2_tabm": r6["metrics"]["ens_p2_tabm"],
           "lgbm_p2_graph_static": r7["phase3"]["metrics"]["lgbm_p2_graph_static"], "lgbm_p2_e08_full": r7["phase3"]["metrics"]["lgbm_p2_e08_full"],
           "e08_ens_p2_gnn_tabm": r7["phase3"]["metrics"]["ens_p2_gnn_tabm"], "ens_e10_static": r8["metrics"]["ens_e10_static"],
           "ens_e10_gated_lr": r8["metrics"]["ens_e10_gated_lr"]}
    return {m: {sp: pick(v[sp]) for sp in SPLITS} for m, v in src.items()}


def model_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    """Unrounded; ranking on the raw score s, probability metrics on p_c (§4.0a). `ece_10` is the project's rounded helper (AC-4/AC-3)."""
    p_c = D.clip_prob(s)
    m = metric_block(y, s)
    return {"roc_auc": m["roc_auc"], "ap": m["ap"], "gini": m["gini"], "log_loss": m["log_loss"], "brier": m["brier"], "ece_10": m["ece_10"],
            "ece": D.ece_safe(y, p_c), "mean_pd": float(p_c.mean()), "default_rate": m["default_rate"], "defaults": m["defaults"], "n": m["n"]}


def ac3(data: dict[str, Any]) -> dict[str, Any]:
    y, S = data["y"], data["streams"]
    pub6 = published_six()
    r2 = {(r["model"], r["split"], r["score_type"]): r for r in read_json("R2")["p0"]["metric_table"]}
    r1 = read_json("R1")["overall_metrics"]
    r9 = read_json("R9")["metrics"]["per_model"]
    r3 = read_json("R3")
    integ: dict[str, Any] = {}
    parity_rows: list[dict[str, Any]] = []

    def cmp(model: str, sp: str, got: dict[str, float], ref: dict[str, float], tol: float, mode: str, source: str) -> bool:
        ok = True
        for k in ref:
            value = round(got[k], 6) if mode == "round6" else got["ece_10" if k == "ece" else k]
            good = abs(value - ref[k]) <= tol
            ok &= good
            parity_rows.append({"model": model, "split": sp, "metric": k, "computed": value, "published": ref[k], "source": source, "mode": mode, "pass": bool(good)})
        return ok

    for model in GROUP2 + GROUP3:
        st = S[model]
        reasons: list[str] = []
        for sp in SPLITS:
            for name, ok in st["checks"][sp].items():
                if ok is False:
                    reasons.append(f"AC-3a-c {sp}.{name}")
            s = st["s"][sp]
            st.setdefault("n_clipped", {})[sp] = D.clip_counts(s)
        par_ok = True
        mm = {sp: model_metrics(y[sp], st["s"][sp]) for sp in SPLITS}
        if model in ("v5_raw", "v5_platt"):
            kind = "raw" if model == "v5_raw" else "calibrated"
            for sp in SPLITS:
                ref = r2[("V5", sp, kind)]
                par_ok &= cmp(model, sp, mm[sp], {"roc_auc": ref["roc_auc"], "ap": ref["ap"], "log_loss": ref["log_loss"], "brier": ref["brier"], "ece": ref["ece_10"]},
                              1e-12, "exact", "R2")
            pk = "uncalibrated" if model == "v5_raw" else "platt"
            ref1 = r1[pk]
            par_ok &= cmp(model, "validation", mm["validation"], {"roc_auc": ref1["roc_auc"], "log_loss": ref1["log_loss"],
                                                                  "brier": ref1["brier_score"], "ece": ref1["ece_quantile_10"]}, 1e-12, "round6", "R1")
            if model == "v5_platt":
                if not (st["c2v_max_abs"] <= 1e-12 and st["c2v_order_ok"]):
                    reasons.append(f"AC-3e Platt(P1) vs C2v max|d|={st['c2v_max_abs']}")
        elif model in PIT:
            for sp in SPLITS:
                ref = r9[model][sp]["calibrated"]
                par_ok &= cmp(model, sp, mm[sp], {"roc_auc": ref["roc_auc"], "ap": ref["ap"], "log_loss": ref["log_loss"], "brier": ref["brier"], "ece": ref["ece_10"]},
                              1e-12, "exact", "R9")
        elif model != "sr11_7_platt":  # SR11-7 has no published 6-digit table: its gates are AC-3f below
            for sp in SPLITS:
                par_ok &= cmp(model, sp, mm[sp], pub6[model][sp], 1e-12, "round6", "R4-R8")
        if model == "sr11_7_platt":
            fch = {"platt_apply": all(v <= 1e-12 for v in st["sr_platt_max_abs"].values()),
                   "auc_val": abs(round(roc_auc_score(y["validation"], st["sr_raw"]["validation"]), 6) - 0.778418) <= 1e-12,
                   "ll_train_stop_raw": abs(compute_log_loss(y["train_stop"], st["sr_raw"]["train_stop"]) - r3["fit"]["train_stop_log_loss_raw"]) <= 1e-12}
            st["ac3f"] = fch
            for k, ok in fch.items():
                if not ok:
                    reasons.append(f"AC-3f {k}")
        if not par_ok:
            reasons.append("AC-3d parity")
        st["metrics"] = mm
        integ[model] = {"group": GROUP_OF[model], "prob_type": PROB_TYPE[model], "status": "EXCLUDED_INTEGRITY" if reasons else "INCLUDED", "reasons": reasons,
                        "parity_pass": bool(par_ok)}
    # --- AC-3g TabM
    t = S["tabm_avg3"]
    r4t = read_json("R4")["metrics"]["tabm_3seed_avg"]
    tabm_expect = {"validation": (0.779877, 0.158676, 0.157937, 0.039421, 0.009847), "train_stop": (0.780346, 0.132032, 0.133674, 0.032162, 0.004511)}
    g_ok = all(abs(round(t["metrics"][sp][k], 6) - v) <= 1e-12 for sp, vals in tabm_expect.items()
               for k, v in zip(("roc_auc", "ap", "log_loss", "brier", "ece_10"), vals)) and all(abs(r4t[sp]["roc_auc"] - tabm_expect[sp][0]) <= 1e-12 for sp in SPLITS)
    # --- AC-3h C1 (DEC-EXP-006 values are NOT reproducible; expected result)
    mp, ms = S["ens_p2_tabm"]["metrics"]["validation"], S["lgbm_p2_seq"]["metrics"]["validation"]
    rec = {("ens_p2_tabm", "ap"): round(mp["ap"], 6), ("ens_p2_tabm", "log_loss"): round(mp["log_loss"], 6), ("ens_p2_tabm", "brier"): round(mp["brier"], 6),
           ("lgbm_p2_seq", "log_loss"): round(ms["log_loss"], 6)}
    c1 = {"ens_p2_tabm": {"roc_auc": round(mp["roc_auc"], 6), "ap": rec[("ens_p2_tabm", "ap")], "log_loss": rec[("ens_p2_tabm", "log_loss")],
                          "brier": rec[("ens_p2_tabm", "brier")], "ece": round(mp["ece_10"], 6)}, "lgbm_p2_seq": {"log_loss": rec[("lgbm_p2_seq", "log_loss")]}}
    c1_ok = (c1["ens_p2_tabm"] == {"roc_auc": 0.814891, "ap": 0.183886, "log_loss": 0.150170, "brier": 0.038525, "ece": 0.004608}
             and c1["lgbm_p2_seq"]["log_loss"] == 0.150785)
    dec006 = {("ens_p2_tabm", "ap"): 0.183492, ("ens_p2_tabm", "log_loss"): 0.146816, ("ens_p2_tabm", "brier"): 0.036985, ("lgbm_p2_seq", "log_loss"): 0.147298}
    c1_rows = [{"model": m, "metric": k, "recomputed_6dp": rec[(m, k)], "dec_exp_006_value": v, "reproduced": abs(rec[(m, k)] - v) <= 1e-12} for (m, k), v in dec006.items()]
    # --- AC-3i history groups
    counts = {k: int(m.sum()) for k, m in data["masks"].items()}
    part = sum(counts[k] for k in ("BOTH", "ONLY_CBA", "ONLY_PREV", "NEITHER")) == ROWS["validation"]
    ac3i = data["groups_ok"] and counts == GROUP_COUNTS and part
    # --- legacy (Group 1)
    h2 = {m["model"]: m for m in read_json("H2f")["metrics"] if m["split"] == "validation"}
    h3 = read_json("H3f")["validation"]
    legacy_rows, leg_out = [], {}
    for model, src in (("naive", "naive"), ("lr_legacy", "logistic_regression"), ("champion_a_legacy", "lightgbm")):
        st = S[model]
        reasons = [f"AC-3a-c validation.{k}" for k, ok in st["checks"]["validation"].items() if ok is False]
        y_file, s_file = st["legacy_file_order"]
        pubs = [("H2f", h2[src])] + ([("H3f", h3)] if model == "champion_a_legacy" else [])
        statuses = []
        for source, pub in pubs:
            r = D.legacy_parity(y_file, s_file, {k: pub[k] for k in D.LEGACY_KEYS}, y["validation"], st["s"]["validation"])
            statuses.append(r["model_status"])
            for k, v in r["metrics"].items():
                legacy_rows.append({"model": model, "published_source": source, "metric": k, **v, "model_status": r["model_status"], "n_clipped_low": r["n_clipped_low"],
                                    "n_clipped_high": r["n_clipped_high"], "source_array_unchanged": r["source_unchanged"]})
            if not r["source_unchanged"]:
                reasons.append("AC-3 L32 modified the source array")
        worst = max(statuses, key=D.PARITY_RANK.__getitem__)
        if worst == "PARITY_UNEXPLAINED":
            reasons.append("PARITY_UNEXPLAINED")
        st["metrics"] = {"validation": model_metrics(y["validation"], st["s"]["validation"])}
        st["n_clipped"] = {"validation": D.clip_counts(st["s"]["validation"])}
        leg_out[model] = {"model_status": worst}
        integ[model] = {"group": 1, "prob_type": PROB_TYPE[model], "status": "EXCLUDED_INTEGRITY" if reasons else "INCLUDED", "reasons": reasons, "parity_status": worst}
        del st["legacy_file_order"]
    integ = {m: integ[m] for m in (*GROUP1, *GROUP2, *GROUP3)}
    return {"integrity": integ, "parity_rows": parity_rows, "legacy_rows": legacy_rows, "c1_rows": c1_rows,
            "checks": {"AC-3g": {"pass": bool(g_ok), "tabm_file_max_abs": t["tabm_file_max_abs"], "tabm_file_is_3seed_mean": t["tabm_file_is_3seed_mean"]},
                       "AC-3h": {"pass": bool(c1_ok), "recomputed": c1, "dec_exp_006_reproduced": False},
                       "AC-3i": {"pass": bool(ac3i), "counts": counts, "expected": GROUP_COUNTS},
                       "AC-3sr": {"pass": all(S["sr11_7_platt"]["ac3f"].values()), **S["sr11_7_platt"]["ac3f"]}}}


# ================================================================ Common / Deep
def common(data: dict[str, Any], inc: list[str]) -> dict[str, Any]:
    y, S = data["y"], data["streams"]
    rank, prob, thr, topq, undefined = [], [], [], [], []
    for model in inc:
        st = S[model]
        for sp, s in st["s"].items():
            mm, p_c = st["metrics"][sp], D.clip_prob(s)
            ks = compute_credit_risk_metrics(y[sp], s, decimals=12)["ks_statistic"]
            tag = {"model": model, "group": GROUP_OF[model], "prob_type": PROB_TYPE[model], "split": sp, "label": LABEL}
            rank.append({**tag, "n": mm["n"], "defaults": mm["defaults"], "roc_auc": mm["roc_auc"], "gini": mm["gini"], "ap": mm["ap"], "ks": ks})
            prob.append({**tag, "default_rate": mm["default_rate"], "mean_pd": mm["mean_pd"], "mean_pd_minus_rate": mm["mean_pd"] - mm["default_rate"],
                         "log_loss": mm["log_loss"], "brier": mm["brier"], "ece": mm["ece"], "n_clipped_low": st["n_clipped"][sp][0], "n_clipped_high": st["n_clipped"][sp][1]})
            if sp == "validation":
                for t in THRESHOLDS:
                    c = F.confusion_rates(y[sp], p_c, t)
                    thr.append({**tag, **c, "flag_rate": (c["TP"] + c["FP"]) / c["n"]})
                    for k in ("precision", "f1"):
                        if c[k] is None:
                            undefined.append({"model": model, "split": sp, "metric": f"{k}@{t}", "reason_code": "ZERO_DENOMINATOR"})
                for q in D.TOP_Q:
                    r = D.topq_capture(y[sp], s, q)
                    if r["reason_code"]:
                        undefined.append({"model": model, "split": sp, "metric": f"topq@{q}", "reason_code": r["reason_code"]})
                    topq.append({**tag, "q": q, **{k: r.get(k) for k in ("k", "captured", "capture", "precision", "lift", "n_tied_at_cutoff", "weight_sum")}})
    return {"ranking": rank, "probability": prob, "threshold": thr, "topq": topq, "undefined": undefined}


def deep(data: dict[str, Any], inc2: list[str]) -> dict[str, Any]:
    y, S, months = data["y"], data["streams"], data["months"]
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in ("reliability", "murphy", "monthly", "tiers", "psi", "weekly", "subgroup", "tabm_seed", "undefined")}
    yv = y["validation"]
    for model in inc2:
        st = S[model]
        tag = {"model": model, "prob_type": PROB_TYPE[model], "label": LABEL}
        for sp in SPLITS:
            p_c = D.clip_prob(st["s"][sp])
            mur = D.murphy_safe(y[sp], p_c)
            out["murphy"].append({**tag, "split": sp, **mur, "reused_from_03b": model in ("v5_raw", "v5_platt")})
            if model not in ("v5_raw", "v5_platt"):
                out["reliability"] += [{**tag, "split": sp, **r} for r in F.reliability_table(y[sp], p_c)]
        p_v = D.clip_prob(st["s"]["validation"])
        for mth in sorted(np.unique(months["validation"])):
            m = months["validation"] == mth
            rate, mean = float(yv[m].mean()), float(p_v[m].mean())
            out["monthly"].append({**tag, "split": "validation", "month": mth, "n": int(m.sum()), "defaults": int(yv[m].sum()), "default_rate": rate, "mean_pd": mean,
                                   "gap_abs": mean - rate, "gap_rel": (mean - rate) / rate, "flag": "LOW_N" if m.sum() < D.LOW_N_ROWS else ""})
        out["tiers"] += [{**tag, "split": "validation", **r} for r in F.tier_table(yv, p_v)]
        psi = score_psi(st["s"]["train_stop"], st["s"]["validation"])
        out["psi"].append({**tag, "split": "train_stop->validation", "psi": psi["psi"], "status": psi["status"]})
        for b in psi["bins"]:
            out["psi"].append({**tag, **{k: b[k] for k in ("bin", "train_stop_count", "validation_count", "psi_contribution")}, "split": "train_stop->validation"})
        sub = D.subgroup_table(yv, st["s"]["validation"], p_v, data["masks"])
        out["subgroup"] += [{**tag, "split": "validation", **r} for r in sub["rows"]]
        out["undefined"] += [{"model": model, "split": "validation", **u} for u in sub["undefined"]]
        if sub["nonfinite_count"]:
            raise Blocked(f"non-finite value in subgroup table of {model}")
    wk = weekly_gini(yv, {m: S[m]["s"]["validation"] for m in inc2}, data["dates"]["validation"])
    for m in inc2:
        w = wk["models"][m]
        out["weekly"].append({"model": m, "prob_type": PROB_TYPE[m], "split": "validation", "n_weeks": wk["n_weeks"], "mean_weekly_gini": w["mean_gini"],
                              "ols_slope": w["slope"], "label": LABEL})
    if "tabm_avg3" in inc2:
        for sp in SPLITS:
            rows = []
            for name, s in (*[(f"seed{sd}", S["tabm_avg3"]["seeds"][sp][i]) for i, sd in enumerate((42, 43, 44))], ("tabm_avg3", S["tabm_avg3"]["s"][sp])):
                mm = model_metrics(y[sp], s)
                rows.append({"variant": name, "split": sp, "roc_auc": mm["roc_auc"], "ap": mm["ap"], "log_loss": mm["log_loss"], "brier": mm["brier"], "ece": mm["ece"],
                             "label": LABEL})
            out["tabm_seed"] += rows
            for k in ("roc_auc", "ap", "log_loss", "brier", "ece"):
                v = [r[k] for r in rows[:3]]
                out["tabm_seed"].append({"variant": f"seed_range_{k}", "split": sp, k: max(v) - min(v), "min": min(v), "max": max(v), "label": LABEL})
    return out


# ================================================================ bootstrap + pairs
def bootstrap_and_pairs(data: dict[str, Any], inc: list[str], t0: float, ram: PeakUss) -> dict[str, Any]:
    y, S = data["y"]["validation"], data["streams"]
    inc2, inc3 = [m for m in GROUP2 if m in inc], [m for m in GROUP3 if m in inc]
    month_names = sorted(np.unique(data["months"]["validation"]))
    sets = {m: ("ap", "log_loss", "brier", "ece", "gap_all", "gap_m", "capture10") for m in inc2}
    sets.update({m: ("log_loss", "brier") for m in inc3})
    scores = {m: S[m]["s"]["validation"] for m in sets}

    def progress(b: int) -> None:
        el = time.monotonic() - t0
        print(f"  [bootstrap] {b}/{BOOTSTRAP_B} replicates, {el / 60:.1f} min, USS {ram.gb:.2f} GB", flush=True)
        if ram.gb >= USS_CAP_GB:
            raise Blocked(f"peak USS {ram.gb:.3f} GB >= {USS_CAP_GB} GB in bootstrap")
        if el > RUNTIME_CAP_S:
            raise Blocked(f"runtime {el / 60:.0f} min > 120 min in bootstrap")

    boot = D.paired_bootstrap(y, scores, data["months"]["validation"], sets, BOOTSTRAP_B, BOOTSTRAP_SEED, progress)
    if boot["degenerate"]:
        raise Blocked(f"bootstrap: {boot['degenerate']} degenerate replicates")
    rb = min(REPRO_B, BOOTSTRAP_B)
    rep = D.paired_bootstrap(y, scores, data["months"]["validation"], sets, rb, BOOTSTRAP_SEED)
    bitwise = all(boot["draws"][k][m][:rb].tobytes() == rep["draws"][k][m].tobytes() for k in sets for m in rep["draws"][k])
    draws, point = boot["draws"], boot["point"]
    if not all(np.isfinite(draws[k][m]).all() for k in draws for m in draws[k]):
        raise Blocked("bootstrap: non-finite draw")
    month_n = boot["month_rows"]
    ci_rows, ci_bad = [], 0
    for k in inc2:
        for m, est in point[k].items():
            lo, hi = D.percentile_ci(draws[k][m])
            v = D.validate_ci(est, lo, hi)
            ci_bad += not v["valid"]
            mth = m.removeprefix("gap_")
            ci_rows.append({"model": k, "prob_type": PROB_TYPE[k], "split": "validation", "metric": m, "estimate": est, "ci_low": lo, "ci_high": hi,
                            "ci_valid": v["valid"], "flag": "LOW_N" if (mth in month_n and month_n[mth] < D.LOW_N_ROWS) else "", "label": LABEL})
    # ---- pairs
    pairs, checks_fail = [], 0
    delong = {}
    for pid, a, b in [*HYPOTHESES, *SECONDARY]:
        primary = pid.startswith("H")
        base = {"pair": pid, "a": a, "b": b, "prob_type_a": PROB_TYPE[a], "prob_type_b": PROB_TYPE[b], "split": "validation", "label": LABEL}
        if a not in inc or b not in inc:
            why = [m for m in (a, b) if m not in inc]
            pairs.append({**base, "metric": "all", "status": "NOT_EVALUATED", "reason": f"EXCLUDED_INTEGRITY: {why}"})
            delong[pid] = None
            continue
        d = D.delong_pair(y, S[a]["s"]["validation"], S[b]["s"]["validation"])
        delong[pid] = d
        pairs.append({**base, "metric": "delta_auc", "status": "EVALUATED", "delta": d["delta_auc_internal"], "se_helper_6dp": d["se"], "ci_low": d["ci_95_low"],
                      "ci_high": d["ci_95_high"], "p_value_helper": d["p_value"], "ci_method": "DeLong (helper, 6 chữ số)", "helper_precision_ok": d["helper_precision_ok"]})
        for m in (PRIMARY_METRICS if primary else ("log_loss", "brier")):
            dd = D.delta_draws(draws, a, b, m)
            est = point[a][m] - point[b][m]
            lo, hi = D.percentile_ci(dd)
            v = D.validate_ci(est, lo, hi)
            pc = D.pairing_checks(draws, a, b, m)
            checks_fail += (not v["valid"]) + (not all(pc.values()))
            pairs.append({**base, "metric": f"delta_{m}", "status": "EVALUATED", "delta": est, "ci_low": lo, "ci_high": hi, "ci_method": "bootstrap ghép cặp",
                          "ci_valid": v["valid"], **{f"check_{k}": val for k, val in pc.items()}})
        if primary:
            for g, mask in data["masks"].items():
                ga = float(D.clip_prob(S[a]["s"]["validation"])[mask].mean() - y[mask].mean())
                gb = float(D.clip_prob(S[b]["s"]["validation"])[mask].mean() - y[mask].mean())
                pairs.append({**base, "metric": f"delta_mean_pd_minus_rate[{g}]", "status": "EVALUATED", "delta": ga - gb, "ci_method": "mô tả, không CI"})
    holm = D.holm_family({pid: (delong[pid]["p_value"] if delong[pid] else None) for pid, _, _ in HYPOTHESES})
    for r in pairs:
        if r["pair"] in holm and r["metric"] in ("delta_auc", "all"):
            r["p_holm_descriptive"], r["p_adj_holm"] = holm[r["pair"]]["p_raw"], holm[r["pair"]]["p_adj"]
    return {"B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "degenerate": boot["degenerate"], "month_rows": month_n, "ci_rows": ci_rows, "pairs": pairs,
            "holm": holm, "checks": {"AC-5": {"pass": bool(boot["degenerate"] == 0 and bitwise and ci_bad == 0 and checks_fail == 0), "reproducible_bitwise_first_50": bitwise,
                                              "invalid_single_model_ci": ci_bad, "failed_pair_checks": checks_fail}}, "delong": delong}


# ================================================================ AC-4/6 consistency
def finite_tree(obj: Any) -> bool:
    if isinstance(obj, dict):
        return all(finite_tree(v) for v in obj.values())
    if isinstance(obj, list):
        return all(finite_tree(v) for v in obj)
    return not isinstance(obj, (float, np.floating)) or bool(np.isfinite(obj))


def ac4_6(res: dict[str, Any], data: dict[str, Any], inc: list[str]) -> dict[str, Any]:
    y, S = data["y"], data["streams"]
    cm = res["common"]
    ok = all(c["n"] == ROWS["validation"] and c["TP"] + c["FN"] == VAL_DEFAULTS for c in cm["threshold"])
    ok &= all(abs(r["weight_sum"] - r["k"]) <= 1e-9 for r in cm["topq"] if r.get("k") is not None)
    for model in inc:
        rows = [r for r in cm["topq"] if r["model"] == model]
        caps = [r["capture"] for r in sorted(rows, key=lambda r: r["q"])]
        ok &= caps == sorted(caps) and all(abs(r["lift"] - r["capture"] / r["q"]) <= 1e-12 for r in rows)
    ece_ok = True
    for model in inc:
        for sp, s in S[model]["s"].items():
            p_c = D.clip_prob(s)
            if np.ptp(p_c) == 0:
                ece_ok &= abs(D.ece_safe(y[sp], p_c) - abs(p_c.mean() - y[sp].mean())) <= 1e-15
            else:
                ece_ok &= round(D.ece_safe(y[sp], p_c), 6) == compute_ece(y[sp], p_c)
    by = {}
    for m in inc:
        if m in GROUP2:
            t = [r for r in res["deep"]["tiers"] if r["model"] == m]
            ok &= sum(r["n"] for r in t) == ROWS["validation"] and sum(r["defaults"] for r in t) == VAL_DEFAULTS
    for r in res["deep"]["murphy"]:
        by.setdefault(r["split"], []).append(r["uncertainty"])
    ok &= all(max(v) - min(v) <= 1e-12 for v in by.values())
    in01 = all(0 <= r[k] <= 1 for r in cm["ranking"] for k in ("roc_auc", "ap")) and all(0 <= r["ece"] <= 1 for r in cm["probability"])
    ok &= in01 and finite_tree(res["common"]) and finite_tree(res["deep"])
    dl = [p for p in res["boot"]["pairs"] if p["metric"] == "delta_auc"]
    ac6 = all(p["helper_precision_ok"] for p in dl) and len(res["boot"]["holm"]) == 5 and all(
        res["boot"]["holm"][pid]["p_raw"] == (res["boot"]["delong"][pid]["p_value"] if res["boot"]["delong"][pid] else 1.0) for pid, _, _ in HYPOTHESES)
    return {"AC-4": {"pass": bool(ok and ece_ok), "ece_safe_equals_project_ece": bool(ece_ok)}, "AC-6": {"pass": bool(ac6), "pairs_checked": len(dl)}}


# ================================================================ figures / tables
def figures(res: dict[str, Any], data: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rel = pd.DataFrame(res["deep"]["reliability"])
    r2 = pd.DataFrame(read_json("R2")["p0"]["reliability"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, kinds, title in ((axes[0], ("raw", "stacker"), "raw và stacker"), (axes[1], ("Platt",), "Platt (calibrated)")):
        top = 0.2
        ax.plot([0, top], [0, top], "--", color="grey")
        for kind in kinds:
            for model, d in (rel[(rel["prob_type"] == kind) & (rel["split"] == "validation")].groupby("model")):
                ax.plot(d["mean_pd"], d["default_rate"], marker="o", ms=3, label=f"{model} ({kind})")
        v5 = r2[r2["score_type"] == ("calibrated" if kinds == ("Platt",) else "raw")]
        ax.plot(v5["mean_pd"], v5["default_rate"], marker="s", ms=3, color="k", label="V5 (TASK 03B)")
        ax.set(xlim=(0, top), ylim=(0, top), xlabel="PD dự báo trung bình trong bin", ylabel="Tỷ lệ vỡ nợ quan sát", title=f"Reliability VALIDATION — {title}")
        ax.legend(fontsize=7)
    fig.suptitle(f"Nhóm 2, 10 bin phân vị — {LABEL}")
    fig.tight_layout()
    fig.savefig(out / "reliability_core.png", dpi=140)
    plt.close(fig)
    mon = pd.DataFrame(res["deep"]["monthly"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for model, d in mon.groupby("model"):
        ax.plot(d["month"], 100 * d["gap_abs"], marker="o", label=f"{model} ({PROB_TYPE[model]})")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(ylabel="PD trung bình − tỷ lệ vỡ nợ (điểm %)", title=f"Gap theo tháng, VALIDATION (2020-04 là LOW_N) — {LABEL}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "monthly_gap_core.png", dpi=140)
    plt.close(fig)
    tq = pd.DataFrame(res["common"]["topq"])
    fig, ax = plt.subplots(figsize=(11, 5))
    models = list(dict.fromkeys(tq["model"]))
    x = np.arange(len(models))
    for i, q in enumerate(D.TOP_Q):
        d = tq[tq["q"] == q].set_index("model").reindex(models)
        ax.bar(x + (i - 1) * 0.27, d["capture"], 0.27, label=f"Capture@{int(q * 100)}%")
    ax.set_xticks(x, models, rotation=60, ha="right", fontsize=7)
    ax.set(ylabel="Tỷ lệ ca vỡ nợ nằm trong top-q", title=f"Capture@q, VALIDATION, điểm gốc — {LABEL}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "capture_topq.png", dpi=140)
    plt.close(fig)


def write_tables(res: dict[str, Any], out: Path) -> None:
    t = out / "tables"
    t.mkdir(parents=True, exist_ok=True)
    integ = [{"model": m, "group": v["group"], "prob_type": v["prob_type"], "status": v["status"], "reasons": "; ".join(v["reasons"]),
              "parity": v.get("parity_pass", v.get("parity_status"))} for m, v in res["integrity"].items()]
    for r in integ:
        r["label"] = LABEL
    frames = {"integrity": integ, "common_ranking": res["common"]["ranking"], "common_probability": res["common"]["probability"],
              "threshold_validation": res["common"]["threshold"], "topq_validation": res["common"]["topq"], "reliability_core": res["deep"]["reliability"],
              "murphy_core": [r for r in res["deep"]["murphy"] if not r["reused_from_03b"]], "monthly_core": res["deep"]["monthly"], "tiers_core": res["deep"]["tiers"],
              "psi_core": res["deep"]["psi"], "weekly_core": res["deep"]["weekly"], "subgroup_core": res["deep"]["subgroup"],
              "tabm_seed_sensitivity": res["deep"]["tabm_seed"], "bootstrap_model_ci": res["boot"]["ci_rows"],
              "pairs_primary": [p for p in res["boot"]["pairs"] if p["pair"].startswith("H")], "pairs_secondary": [p for p in res["boot"]["pairs"] if p["pair"].startswith("S")],
              "c1_parity": res["c1_rows"], "legacy_parity": res["legacy_rows"], "model_parity_detail": res["parity_rows"],
              "undefined_metrics": [*res["common"]["undefined"], *res["deep"]["undefined"]]}
    for name, rows in frames.items():
        pd.DataFrame(rows).to_csv(t / f"{name}.csv", index=False, encoding="utf-8")


# ================================================================ report
def tag(split: str, kind: str, group: str) -> str:
    return f"*[{split} · {kind} · {group} · {LABEL}]*"


def report(res: dict[str, Any]) -> str:
    inte, cm, dp, bt = res["integrity"], res["common"], res["deep"], res["boot"]
    inc = [m for m, v in inte.items() if v["status"] == "INCLUDED"]
    ranks = {(r["model"], r["split"]): r for r in cm["ranking"]}
    probs = {(r["model"], r["split"]): r for r in cm["probability"]}
    L = [f"# Phân tích sai số đa mô hình trên prediction đã lưu ({SPEC_ID})", "",
         f"**{LABEL}.** `promotion: NONE`. Không fit, không scoring lại mô hình; không đọc TEST, LOCKBOX hay MLflow. {D.NOTE_NOT_SELECT}", "",
         "## 0. Cách đọc báo cáo", "",
         "- Mọi con số là mô tả hồi cứu trên VALIDATION, tập đã được xem lặp lại qua E01–E10 và TASK 02. Đây không phải đánh giá độc lập mới.",
         "- **raw**: xác suất đầu ra của mô hình. **Platt**: raw đã hiệu chỉnh bằng tham số lưu sẵn. **stacker**: đầu ra của bộ gộp đã fit trên TRAIN_STOP.",
         "- Chỉ số xếp hạng (AUC, Gini, AP, KS, Capture) dùng điểm gốc đã lưu; chỉ số xác suất (LogLoss, Brier, ECE, PD trung bình) dùng xác suất kẹp vào [1e-6, 1 − 1e-6].",
         f"- {NOTE_STOP}", f"- {D.NOTE_THRESHOLD}", f"- {NOTE_LOWN}", f"- {NOTE_NULL}", f"- {NOTE_DELONG}", "",
         "## 1. Ba nhóm mô hình", "",
         "| Nhóm | Mô hình | Loại xác suất | Trạng thái |", "|---|---|---|---|"]
    for m, v in inte.items():
        L.append(f"| {v['group']} | `{m}` | {v['prob_type']} | {v['status']}{(' — ' + '; '.join(v['reasons'])) if v['reasons'] else ''} |")
    L += ["",
          "- **Nhóm 1 (tham chiếu lịch sử):** dữ liệu khác (108 biến legacy), khác PIT (NP), khác protocol. `champion_a_legacy` dừng sớm trên VAL AP và quy tắc chọn mô hình legacy dùng VAL. Không có CI, không ghép cặp.",
          "- **Nhóm 2 (Core):** Common Evaluation, chẩn đoán sâu và so sánh chính H1–H5. `sr11_7_platt` trên VAL chỉ là chẩn đoán mô tả, không thay kết quả Q2 đã đăng ký.",
          "- **Nhóm 3 (đối chứng có mục tiêu):** Common Evaluation và so sánh phụ S1–S12. Nhóm E10 (`ens_e10_static`, `ens_e10_gated_lr`) là POST-PROBE, chỉ đánh giá dự báo cơ bản, không phân tích routing.",
          "- Mọi mô hình Gold chứa 4 predictor R-P0-02 (thông tin sau thời điểm quyết định); riêng B, B_R, C đã bỏ 4 predictor CONFIRMED. Không mô hình nào được chứng nhận PIT.", ""]

    L += ["## 2. Toàn vẹn dữ liệu và đối chiếu số đã công bố", "",
          f"- Tổng số mô hình INCLUDED: {len(inc)}/21. Hàng parity chi tiết: `tables/model_parity_detail.csv`.",
          f"- **TabM:** `tabm_avg3` dựng từ trung bình cộng 3 seed đã ghim; tái lập `tabm_3seed_avg` của R4: {'đạt' if res['checks']['AC-3g']['pass'] else 'KHÔNG đạt'}. "
          f"Hai file `predictions_*_tabm.parquet` không có nguồn gốc được ghim: max |Δ| so với giá trị dựng = {res['checks']['AC-3g']['tabm_file_max_abs']:.3e}; "
          f"`tabm_file_is_3seed_mean` = {str(res['checks']['AC-3g']['tabm_file_is_3seed_mean']).lower()} (chỉ là phát hiện).",
          "- **C1 (AC-3h):** số tái lập từ file prediction đã kiểm SHA khớp audit P2/E08 (R6). Các giá trị DEC-EXP-006 **không** tái lập được:", ""]
    L += md_table(["Mô hình", "Chỉ số", "Tính lại (6 chữ số)", "DEC-EXP-006", "Tái lập"],
                  [[r["model"], r["metric"], f(r["recomputed_6dp"], 6), f(r["dec_exp_006_value"], 6), "có" if r["reproduced"] else "không"] for r in res["c1_rows"]])
    L += [f"- **Nhóm lịch sử (AC-3i):** {', '.join(f'{k} = {num(v)}' for k, v in res['checks']['AC-3i']['counts'].items())}; {'đạt' if res['checks']['AC-3i']['pass'] else 'KHÔNG đạt'}.", "",
          "### 2.1. Parity legacy (Nhóm 1)", "",
          "Hai đường tái lập protocol legacy (không kẹp): L64 = điểm float64 như lưu; L32 = bản sao float32. Dung sai đăng ký trước 1e-12 (EXACT), 1e-9 (NUMERICAL).", "",
          tag("VALIDATION", "raw / hằng", "Nhóm 1"), ""]
    L += md_table(["Mô hình", "Nguồn", "Metric", "Công bố", "L64", "L32", "dtype_effect", "clip_effect", "Trạng thái"],
                  [[r["model"], r["published_source"], r["metric"], f(r["published"], 9), f(r["L64"], 9), f(r["L32"], 9), f"{r['dtype_effect']:.2e}",
                    f"{r['clip_effect']:.2e}", r["status"]] for r in res["legacy_rows"]])
    L += [D.NOTE_LEGACY32, ""]

    def rows_for(split: str, models: list[str]) -> tuple[list[list[Any]], list[list[Any]]]:
        a, b = [], []
        for m in models:
            if (m, split) not in ranks:
                continue
            r, p = ranks[(m, split)], probs[(m, split)]
            a.append([f"`{m}`", r["group"], p["prob_type"], f(r["roc_auc"]), f(r["gini"]), f(r["ap"]), f(r["ks"])])
            b.append([f"`{m}`", r["group"], p["prob_type"], f(p["log_loss"], 6), f(p["brier"], 6), f(p["ece"], 6), pct(p["mean_pd"]), pct(p["default_rate"]),
                      f"{p['n_clipped_low']}/{p['n_clipped_high']}"])
        return a, b

    L += ["## 3. Common Evaluation", "", "Hai bảng tách **Ranking** và **Probability**. Chỉ so sánh trực tiếp các mô hình cùng loại xác suất.", ""]
    for sp, name in (("validation", "VALIDATION"), ("train_stop", "TRAIN_STOP")):
        a, b = rows_for(sp, list(inte))
        L += [f"### 3.{1 if sp == 'validation' else 2}. {name}", ""]
        if sp == "train_stop":
            L += [NOTE_STOP, "", "Nhóm 1 không có file TRAIN_STOP (chỉ VALIDATION)", ""]
        L += [tag(name, "theo cột Loại", "mọi nhóm"), "", "**Ranking** (điểm gốc)", ""]
        L += md_table(["Mô hình", "Nhóm", "Loại PD", "ROC-AUC", "Gini", "AP", "KS"], a)
        L += ["**Probability** (xác suất kẹp; cột cuối = số điểm kẹp thấp/cao)", ""]
        L += md_table(["Mô hình", "Nhóm", "Loại PD", "LogLoss", "Brier", "ECE", "PD TB", "Tỷ lệ vỡ nợ", "Kẹp"], b)
    thr = [r for r in cm["threshold"]]
    L += ["### 3.3. Ngưỡng chính sách (mô tả)", "", f"**{D.NOTE_THRESHOLD}**", "", tag("VALIDATION", "theo cột Loại", "mọi nhóm"), ""]
    L += md_table(["Mô hình", "Loại PD", "Ngưỡng", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "Tỷ lệ gắn cờ"],
                  [[f"`{r['model']}`", r["prob_type"], f(r["threshold"], 2), num(r["TP"]), num(r["FP"]), num(r["FN"]), num(r["TN"]), pct(r["precision"]), pct(r["recall"]),
                    f(r["f1"]), pct(r["flag_rate"])] for r in thr])
    L += ["### 3.4. Capture / Lift tại top-q (điểm gốc; hòa điểm chia đều trọng số)", "", tag("VALIDATION", "điểm gốc", "mọi nhóm"), ""]
    L += md_table(["Mô hình", "q", "Capture", "Precision", "Lift", "Số hồ sơ hòa tại cắt"],
                  [[f"`{r['model']}`", pct(r["q"], 0), pct(r["capture"]), pct(r["precision"]), f(r["lift"], 3), num(r["n_tied_at_cutoff"])] for r in cm["topq"]])
    L += ["![Capture](figures/capture_topq.png)", ""]

    L += ["## 4. Chẩn đoán sâu (Nhóm 2)", "",
          "V5 được tái sử dụng từ TASK 03B: reliability, Murphy, Fisher và gradient của V5 đơn lẻ không xuất lại ở đây. " + D.NOTE_FISHER, "",
          "### 4.1. Reliability", "", "![Reliability](figures/reliability_core.png)", "", "Bảng đầy đủ: `tables/reliability_core.csv` (Wilson 95%). TRAIN_STOP có nguy cơ lạc quan.", "",
          "### 4.2. Phân rã Murphy của Brier", "", tag("TRAIN_STOP và VALIDATION", "theo cột Loại", "Nhóm 2"), ""]
    L += md_table(["Mô hình", "Split", "Loại PD", "Brier", "REL", "RES", "UNC", "Phần dư"],
                  [[f"`{r['model']}`", r["split"], r["prob_type"], f(r["brier"], 6), f(r["reliability"], 6), f(r["resolution"], 6), f(r["uncertainty"], 6), f(r["residual"], 6)]
                   for r in dp["murphy"]])
    L += ["### 4.3. PD dự báo so với thực tế theo tháng", "", "Gap âm: mô hình dự báo thấp hơn thực tế. Báo cáo chỉ ghi nhận chênh lệch; nguyên nhân chưa được xác minh.", "",
          tag("VALIDATION", "theo cột Loại", "Nhóm 2"), ""]
    L += md_table(["Mô hình", "Loại PD", "Tháng", "Số hồ sơ", "Tỷ lệ vỡ nợ", "PD TB", "Gap", "Cờ"],
                  [[f"`{r['model']}`", r["prob_type"], r["month"], num(r["n"]), pct(r["default_rate"]), pct(r["mean_pd"]), pct(r["gap_abs"]), r["flag"]] for r in dp["monthly"]])
    L += ["![Theo tháng](figures/monthly_gap_core.png)", "",
          "### 4.4. Tier tại ngưỡng chính sách", "", f"**{D.NOTE_THRESHOLD}** Tier chỉ có ý nghĩa chính sách với `v5_platt` và `sr11_7_platt`.", "",
          tag("VALIDATION", "theo cột Loại", "Nhóm 2"), ""]
    L += md_table(["Mô hình", "Tier", "Số hồ sơ", "Số vỡ nợ", "Tỷ lệ vỡ nợ", "PD TB"],
                  [[f"`{r['model']}`", r["tier"], num(r["n"]), num(r["defaults"]), pct(r["default_rate"]), pct(r["mean_pd"])] for r in dp["tiers"]])
    L += ["### 4.5. Score PSI (decile TRAIN_STOP của chính điểm mô hình)", "", tag("TRAIN_STOP → VALIDATION", "điểm đã lưu", "Nhóm 2"), ""]
    L += md_table(["Mô hình", "Loại PD", "PSI", "Trạng thái"], [[f"`{r['model']}`", r["prob_type"], f(r["psi"], 6), r["status"]] for r in dp["psi"] if "psi" in r])
    L += ["### 4.6. Ổn định theo tuần (định nghĩa tuần của TASK 02; không tính Composite Stability)", "", tag("VALIDATION", "điểm gốc", "Nhóm 2"), ""]
    L += md_table(["Mô hình", "Số tuần", "Gini TB theo tuần", "Độ dốc OLS"], [[f"`{r['model']}`", r["n_weeks"], f(r["mean_weekly_gini"]), f(r["ols_slope"], 6)] for r in dp["weekly"]])
    L += ["### 4.7. Theo nhóm lịch sử tín dụng", "",
          "Nhóm là nhóm mô tả; AUC trong nhóm phụ thuộc độ đa dạng rủi ro của nhóm, không chỉ chất lượng mô hình. `NEITHER` ≡ `NO_GRAPH_NEIGHBORS`. " + NOTE_LOWN, "",
          tag("VALIDATION", "theo cột Loại", "Nhóm 2"), ""]
    L += md_table(["Mô hình", "Nhóm", "n", "Vỡ nợ", "AUC", "AP", "PD TB − thực tế", "Cờ"],
                  [[f"`{r['model']}`", r["group"], num(r["n"]), num(r["defaults"]), f(r["auc"]), f(r["ap"]), pct(r["pd_minus_rate"]), r["flag"]] for r in dp["subgroup"]])
    L += ["### 4.8. Độ nhạy huấn luyện của TabM (3 seed, mô tả, n = 3)", "", D.NOTE_SEED, "", tag("TRAIN_STOP và VALIDATION", "raw", "Nhóm 2"), ""]
    L += md_table(["Biến thể", "Split", "ROC-AUC", "AP", "LogLoss", "Brier", "ECE"],
                  [[r["variant"], r["split"], f(r.get("roc_auc")), f(r.get("ap")), f(r.get("log_loss"), 6), f(r.get("brier"), 6), f(r.get("ece"), 6)]
                   for r in dp["tabm_seed"] if not r["variant"].startswith("seed_range")])
    L += ["Khoảng dao động (max − min) của 3 seed:", ""]
    L += md_table(["Chỉ số", "Split", "Min", "Max", "Range"],
                  [[r["variant"].removeprefix("seed_range_"), r["split"], f(r["min"], 6), f(r["max"], 6), f(r[r["variant"].removeprefix("seed_range_")], 6)]
                   for r in dp["tabm_seed"] if r["variant"].startswith("seed_range")])

    L += ["## 5. Bootstrap CI một mô hình (Nhóm 2)", "",
          f"Lấy mẫu lại {num(ROWS['validation'])} hồ sơ có hoàn lại {num(bt['B'])} lần (seed {bt['seed']}), một vòng lặp chung cho mọi mô hình; số replicate thoái hóa: {bt['degenerate']}.", "",
          f"**Giới hạn:** {NOTE_IID} {D.NOTE_PAIRED}", "", tag("VALIDATION", "theo cột Loại", "Nhóm 2"), ""]
    L += md_table(["Mô hình", "Chỉ số", "Ước lượng", "CI 95% dưới", "CI 95% trên", "Cờ"],
                  [[f"`{r['model']}`", r["metric"], f(r["estimate"], 6), f(r["ci_low"], 6), f(r["ci_high"], 6), r["flag"]] for r in bt["ci_rows"]])
    L += ["CI phân vị không bắt buộc chứa ước lượng điểm, nhất là với thống kê có giá trị tuyệt đối như ECE.", ""]

    def pair_table(prefix: str, keep: tuple[str, ...]) -> list[str]:
        rows = []
        for r in bt["pairs"]:
            if not r["pair"].startswith(prefix):
                continue
            if r["status"] == "NOT_EVALUATED":
                rows.append([r["pair"], f"`{r['a']}` − `{r['b']}`", "—", "NOT_EVALUATED", "—", "—", r["reason"]])
            elif r["metric"] in keep:
                p = f"{r['p_value_helper']:.3g}" if r.get("p_value_helper") is not None else "—"
                extra = f"Holm {r['p_adj_holm']:.3g}" if r.get("p_adj_holm") is not None else ""
                rows.append([r["pair"], f"`{r['a']}` − `{r['b']}` ({r['prob_type_a']}/{r['prob_type_b']})", r["metric"].removeprefix("delta_"), f(r["delta"], 6),
                             f(r.get("ci_low"), 6), f(r.get("ci_high"), 6), (f"p {p}; {extra}" if r["metric"] == "delta_auc" else "")])
        return md_table(["ID", "a − b", "Chỉ số", "Δ", "CI dưới", "CI trên", "Ghi chú"], rows)

    L += ["## 6. So sánh chính H1–H5 (VALIDATION, mô tả)", "",
          "Mỗi dòng là một câu hỏi mô tả trên tập đã xem lặp lại, không phải kiểm định xác nhận. ΔAUC: SE, CI và p của DeLong (6 chữ số); Holm chỉ trên họ cố định m = 5 và chỉ để mô tả. Δ còn lại: bootstrap ghép cặp, không báo p. "
          "Giả thuyết `NOT_EVALUATED` không có nghĩa là không có khác biệt.", "",
          tag("VALIDATION", "theo cột Loại", "Nhóm 2"), ""]
    L += pair_table("H", ("delta_auc", "delta_ap", "delta_log_loss", "delta_brier", "delta_ece", "delta_gap_all", "delta_capture10"))
    L += ["**Diễn giải bắt buộc:** H4 không tách được depth-2 khỏi chuỗi (S6). H5 không quy được cho GNN (chuỗi S7–S10) và không lặp lại hay thay thế Q1 trên TEST. "
          "H1 và H4 so raw với raw; H3 so Platt với Platt; H2 và H5 so stacker với Platt nên chênh lệch xác suất gồm cả hiệu ứng hiệu chỉnh.", "",
          "Δ(PD TB − thực tế) theo nhóm lịch sử của H1–H5 (mô tả, không CI): `tables/pairs_primary.csv`.", ""]
    L += ["## 7. So sánh phụ S1–S12 (Nhóm 3, tách thành phần, không quy nhân quả)", "",
          "Chỉ ΔAUC (DeLong, p thô, không Holm), ΔLogLoss và ΔBrier (bootstrap ghép cặp).", "", tag("VALIDATION", "theo cột Loại", "Nhóm 3"), ""]
    L += pair_table("S", ("delta_auc", "delta_log_loss", "delta_brier"))
    L += ["**Quy tắc diễn giải:** S6 gộp +8 biến Bureau B depth-2 và +4 biến chuỗi cùng lúc; S5 + S6 không phải \"hiệu ứng depth-2\". Hiệu ứng E08 phân rã thành chuỗi S7 → S8 → S10 và phụ thuộc thứ tự thêm thành phần; "
          "chỉ S8 (cùng learner, raw) tách riêng GNN. S9 và S10 so stacker với raw hoặc giữa hai stacker nên gồm cả hiệu ứng hiệu chỉnh. S11 và S12 là POST-PROBE. "
          "S1–S3 bổ sung CI cho chênh lệch calibration mà TASK 02C chưa có và không ước lượng ảnh hưởng nhân quả của leakage.", "",
          "## 8. Bốn loại bất định", "",
          "| Loại | Đo bằng | Phạm vi |", "|---|---|---|",
          "| (i) Bất định metric | DeLong / bootstrap | VALIDATION |",
          "| (ii) Bất định calibration | Chỉ Fisher Platt V5 (trích TASK 03B) | Không đo cho mô hình khác |",
          "| (iii) Độ nhạy huấn luyện | 3 seed TabM, mô tả, n = 3 | — |",
          "| (iv) Bất định tham số | Chưa đo cho mô hình nào | Đề xuất cho TASK 03D |", "", D.NOTE_SEED, "",
          "## 9. Giới hạn", "",
          f"- Kết quả {LABEL}; không phải đánh giá độc lập mới. {D.NOTE_NOT_SELECT}",
          "- Chỉ H1, H4, S4–S8 (raw/raw) và H3, S1–S3 (Platt/Platt) có cùng loại xác suất; so sánh khác trộn chất lượng mô hình với bước hiệu chỉnh.",
          "- Nhóm 1 là NP (khác PIT), dùng 108 biến legacy và quy tắc dừng sớm trên VAL; số trong bảng chung theo protocol dự án (float64, kẹp) nên có thể khác số legacy đã công bố — chênh lệch tách thành `dtype_effect` và `clip_effect`.",
          "- Mọi mô hình Gold, trừ B, B_R, C, chứa 4 predictor R-P0-02; 18 predictor khác chưa xác định được. Không mô hình nào được chứng nhận PIT.",
          "- Không giả định định nghĩa nhãn mục tiêu. Không khẳng định cơ chế thiếu dữ liệu. Không nêu nguyên nhân của dịch chuyển theo thời gian.",
          f"- {NOTE_IID}", f"- {NOTE_STOP}", f"- {NOTE_DELONG}", "- ECE phụ thuộc cách chia bin; `pr_auc` của dự án là AP.",
          "- Không tìm và không đưa ra ngưỡng nào; không đưa kết quả vào API, monitoring hay chính sách.",
          "- Không suy diễn rằng API dùng mô hình mà alias MLflow `Challenger` trỏ tới; việc này cần xác minh riêng (runner không đọc MLflow).",
          "- Cơ chế bảo toàn file chỉ phát hiện thay đổi trạng thái cuối trong phạm vi đã nêu giữa hai snapshot; không phát hiện ghi rồi khôi phục, ghi ngoài phạm vi, thao tác đọc, hay ghi lại cùng kích thước khi mtime bị đặt lại (với lớp chỉ metadata). "
          "Với `mlruns/` chỉ các file do `git ls-files` liệt kê được ghi nhận, và chỉ ở mức metadata; thư mục này không được duyệt (walk).",
          "- Đề xuất cho TASK 03D (chưa thực hiện, cần plan và DEC riêng): đo độ nhạy huấn luyện V5 nhiều seed, bootstrap-refit, Fisher cho Platt của SR11-7, logistic regression trên Gold (với phạt L2 thì nghịch đảo Hessian không phải hiệp phương sai tần suất), calibration slope/intercept.", ""]
    return "\n".join(L)


def check_report(text: str) -> dict[str, bool]:
    return {"label": LABEL in text, "threshold_note": D.NOTE_THRESHOLD in text, "iid_note": NOTE_IID in text, "train_stop_note": NOTE_STOP in text,
            "legacy_np_es": "NP" in text and "dừng sớm trên VAL" in text, "sr11_7_descriptive": "chẩn đoán mô tả" in text, "e10_post_probe": "POST-PROBE" in text,
            "r_p0_02": "R-P0-02" in text, "interpretation_h4_h5_s6": all(k in text for k in ("H4 không tách", "H5 không quy", "S6 gộp", "S8")),
            "seed_note": D.NOTE_SEED in text, "fisher_note": D.NOTE_FISHER in text, "low_n_note": NOTE_LOWN in text, "delong_precision": NOTE_DELONG in text,
            "legacy_l32_note": D.NOTE_LEGACY32 in text, "paired_note": D.NOTE_PAIRED in text, "promotion_none": D.NOTE_PROMOTION in text}


# ================================================================ main
def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows console is cp1252; messages contain Vietnamese / math symbols
    t0 = time.monotonic()
    out = REPO_ROOT / OUT
    res: dict[str, Any] = {"spec_id": SPEC_ID, "plan_sha256_canonical": APPROVED_PLAN_SHA256, "label": LABEL, "promotion": "NONE", "checks": {},
                           "inputs": {k: {"path": rel, "sha256": sha} for k, (rel, sha) in INPUTS.items()}}
    try:
        pre = preflight()
    except Blocked as exc:
        print(f"BLOCKED: {exc}")
        return 2
    res["checks"]["AC-0"] = {"pass": True, **pre}
    print(f"[AC-0a-d] plan SHA, {len(INPUTS)} input SHA-256, output guard, layers A and R disjoint: PASS ({time.monotonic() - t0:.0f} s)", flush=True)
    status_before = worktree_status()
    snap_before: list[D.Entry] = []
    with PeakUss() as ram:
        def ram_guard(stage: str) -> None:
            if ram.gb >= USS_CAP_GB:
                raise Blocked(f"peak USS {ram.gb:.3f} GB >= {USS_CAP_GB} GB after {stage}")
            if time.monotonic() - t0 > RUNTIME_CAP_S:
                raise Blocked(f"runtime > 120 min after {stage}")

        try:
            snap_before = take_snapshot()
            out.mkdir(parents=True, exist_ok=True)
            jdump(out / "protected_snapshot_before.json", [list(e) for e in snap_before])
            bad_snap = [e for e in snap_before if D.is_restricted(e[0]) and e[1] == "sha256"]
            if bad_snap or any(len(e) != 3 for e in snap_before):
                raise Blocked(f"AC-0d: protected_snapshot hashed a restricted path or returned a non-triple: {bad_snap[:3]}")
            gaps0 = D.evidence_gaps(snap_before, WRITE_SCOPE)
            res["checks"]["AC-0"].update(snapshot_s0_entries=len(snap_before), snapshot_s0_digest=D.snapshot_digest(snap_before),
                                         evidence_gaps_s0=[list(e) for e in gaps0], git_status_entries_before=len(status_before))
            if gaps0:
                res["checks"]["AC-0"]["pass"] = False
                raise Blocked(f"AC-0e: snapshot S0 has no evidence for {len(gaps0)} path(s), first: {gaps0[:3]}")
            print(f"[AC-0e] snapshot S0: {len(snap_before)} entries ({time.monotonic() - t0:.0f} s)", flush=True)
            data = load_all()
            if not data["label_ok"]:
                raise Blocked("AC-3: labels L1/L2 fail row count / uniqueness / 9,913 defaults")
            a3 = ac3(data)
            res.update(integrity=a3["integrity"], parity_rows=a3["parity_rows"], legacy_rows=a3["legacy_rows"], c1_rows=a3["c1_rows"])
            res["checks"].update(a3["checks"])
            for v5 in ("v5_raw", "v5_platt"):
                if a3["integrity"][v5]["status"] != "INCLUDED":
                    raise Blocked(f"AC-3/§10.2: {v5} failed integrity: {a3['integrity'][v5]['reasons']}")
            excluded2 = [m for m in GROUP2 if a3["integrity"][m]["status"] != "INCLUDED"]
            if len(excluded2) > 1:
                raise Blocked(f"§10.3: more than one Group 2 model EXCLUDED_INTEGRITY: {excluded2}")
            if not all(v["pass"] for k, v in res["checks"].items() if k.startswith("AC-3")):
                raise Blocked(f"AC-3 reference checks failed: {[k for k, v in res['checks'].items() if k.startswith('AC-3') and not v['pass']]}")
            inc = [m for m in [*GROUP1, *GROUP2, *GROUP3] if a3["integrity"][m]["status"] == "INCLUDED"]
            ram_guard("AC-3")
            print(f"[AC-3] included {len(inc)}/21, excluded {[m for m in a3['integrity'] if m not in inc]} ({time.monotonic() - t0:.0f} s)", flush=True)
            res["common"] = common(data, inc)
            res["deep"] = deep(data, [m for m in GROUP2 if m in inc])
            ram_guard("Common+Deep")
            print(f"[Common+Deep] done ({time.monotonic() - t0:.0f} s, USS {ram.gb:.2f} GB)", flush=True)
            res["boot"] = bootstrap_and_pairs(data, inc, t0, ram)
            res["checks"]["AC-5"] = res["boot"]["checks"]["AC-5"]
            ram_guard("bootstrap")
            print(f"[Pairs] done ({time.monotonic() - t0:.0f} s, USS {ram.gb:.2f} GB)", flush=True)
            res["checks"].update(ac4_6(res, data, inc))
            res["conventions"] = {"clip": [D.PROB_MIN, D.PROB_MAX], "ece_bins": "10 equal-count bins; constant forecast = 1 bin (ece_safe)", "policy_thresholds": list(THRESHOLDS),
                                  "topq": list(D.TOP_Q), "bootstrap": {"B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "unit": "case_id i.i.d.", "ci": "percentile 2.5/97.5 linear"},
                                  "low_n": {"rows": D.LOW_N_ROWS, "defaults": D.LOW_N_DEFAULTS}, "holm_family_m": 5}
            write_tables(res, out)
            figures(res, data, out / "figures")
            text = report(res)
            guard = D.report_guard(text + "\n" + json.dumps({k: v["reasons"] for k, v in res["integrity"].items()}, ensure_ascii=False))
            res["checks"]["AC-7"] = {"pass": bool(guard["pass"] and all(check_report(text).values())), "guard": guard, "items": check_report(text)}
            (out / "report.md").write_text(text, encoding="utf-8")
            if not guard["pass"]:
                raise Blocked(f"§10.9 report_guard FAIL: {guard['violations']}")
            failed = [k for k, v in res["checks"].items() if not v["pass"]]
            if failed:
                raise Blocked(f"acceptance gate failed: {failed}")
            ram_guard("outputs")
        except Exception as exc:  # any failure is a stop: keep every file, record the evidence, never retry
            res["blocked"] = str(exc) if isinstance(exc, Blocked) else f"unexpected error: {exc!r}"
            if not isinstance(exc, Blocked):
                res["traceback"] = traceback.format_exc()
    bad_after = input_mismatches()
    snap_after = take_snapshot() if snap_before else []
    gaps0, gaps1 = (D.evidence_gaps(s, WRITE_SCOPE) for s in (snap_before, snap_after))
    cmp_s = D.compare_snapshots(snap_before, snap_after) if snap_before else {"equal": False, "changed": [], "added": [], "removed": []}
    jdump(out / "protected_snapshot_after.json", [list(e) for e in snap_after])
    now = worktree_status()
    outside = [e for e in sorted(now ^ status_before) if not (e[3:].startswith(OUT + "/") or e[3:] == CANDIDATE or e[3:].rstrip("/") == OUT)]
    pkl = sum(1 for _ in out.rglob("*.pkl")) if out.exists() else 0
    res["meta"] = {"runtime_s": round(time.monotonic() - t0, 1), "peak_uss_gb": round(ram.gb, 3), "pkl_files": pkl, "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    res["checks"]["AC-8"] = {"pass": bool(ram.gb < USS_CAP_GB and not bad_after and cmp_s["equal"] and not gaps0 and not gaps1 and not outside and pkl == 0 and res["meta"]["runtime_s"] <= RUNTIME_CAP_S),
                             "input_mismatches_after": bad_after, "snapshot_equal": cmp_s["equal"], "snapshot_changed": cmp_s["changed"][:20], "snapshot_added": cmp_s["added"][:20],
                             "snapshot_removed": cmp_s["removed"][:20], "snapshot_s1_digest": D.snapshot_digest(snap_after),
                             "evidence_gaps_s0": [list(e) for e in gaps0], "evidence_gaps_s1": [list(e) for e in gaps1],
                             "git_status_changes_outside_write_scope": outside}
    if "blocked" in res or not res["checks"]["AC-8"]["pass"]:
        (out / "run_blocked.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=_py), encoding="utf-8")
        print(f"BLOCKED: {res.get('blocked', 'AC-8 failed: ' + json.dumps(res['checks']['AC-8'], ensure_ascii=False, default=_py)[:600])}")
        return 1
    res.pop("parity_rows", None)  # kept in tables/model_parity_detail.csv
    jdump(out / "results.json", res)
    files = {rel: file_sha256(REPO_ROOT / rel) for rel in CODE_FILES}
    files |= {p.relative_to(REPO_ROOT).as_posix(): file_sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    jdump(REPO_ROOT / CANDIDATE, {
        "candidate_id": f"CR_TASK03B_EXT_MULTIMODEL_{datetime.now(timezone.utc):%Y%m%d}", "task": "TASK-03B-EXT", "spec_id": SPEC_ID, "plan_sha256_canonical": APPROVED_PLAN_SHA256,
        "label": LABEL, "promotion": "NONE", "file_inventory": {rel: {"sha256": sha, "size_bytes": (REPO_ROOT / rel).stat().st_size} for rel, sha in files.items()},
        "not_hashed_restricted_path": {rel: "set R of PLAN §3.0: content never read, not even to hash; hash it outside the runner" for rel in R_PATH_CODE_FILES},
        "checks": {k: v["pass"] for k, v in res["checks"].items()}, "meta": res["meta"]})
    print(json.dumps({"checks": {k: v["pass"] for k, v in res["checks"].items()}, "meta": res["meta"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
