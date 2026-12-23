"""TASK 03D (SPEC-TASK03D-PARAM-UNCERTAINTY-V3, DEC-EXP-013): fail-closed runner.

    .venv\\Scripts\\python.exe scripts/experiments/run_task03d_uncertainty.py

Order: AC-0 -> R1 -> DEC gate -> R2 -> F1 (seed 42, AC-3, then 43-46) -> F2 -> bootstrap -> AC-6..AC-8.
TRAIN_FIT / TRAIN_STOP / VALIDATION only; TEST, Lockbox and MLflow are never read. A failed gate stops the run and nothing is deleted.
POST-LOCKBOX EXPLORATORY, promotion: NONE.
"""

from __future__ import annotations

import gc
import json
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import duckdb  # noqa: E402
import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import pyarrow  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.special import expit  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from credit_risk.evaluation import fundamentals_diagnostics as F  # noqa: E402
from credit_risk.evaluation import multimodel_diagnostics as D  # noqa: E402
from credit_risk.evaluation import parameter_uncertainty as P  # noqa: E402
from credit_risk.models import v5_sr11_7_clean as S  # noqa: E402
from credit_risk.models.calibration import ProbabilityCalibrator, compute_log_loss  # noqa: E402
from credit_risk.models.train_v5 import load_verified_v5_matrices  # noqa: E402
from credit_risk.models.v5_pit_remediation import file_sha256, metric_block, plan_sha256  # noqa: E402
from run_v5_sr11_7_clean import PeakUss  # noqa: E402

Blocked = P.Blocked
SPEC_ID, DEC_ID, LABEL = "SPEC-TASK03D-PARAM-UNCERTAINTY-V3", "DEC-EXP-013", D.LABEL
PLAN = "docs/plans/plan_task03d_parameter_uncertainty.md"
APPROVED_PLAN_SHA256 = "46c8c87c7983ad5cc01c6091f330a30e64ed9818a7dadc2e9ba5a1b2e5c46518"
OUT = "reports/experiments/task03d"
MODEL_OUT = "models/challenger_v5/task03d"
CANDIDATE = "docs/handoffs/cr_task03d_candidate.json"
WRITE_SCOPE = (OUT, MODEL_OUT, CANDIDATE)
NEW_CODE = ["src/credit_risk/evaluation/parameter_uncertainty.py", "scripts/experiments/run_task03d_uncertainty.py"]
R_PATH_CODE_FILES = ["tests/unit/test_task03d_uncertainty.py"]  # set R: never read by the runner
Z1_DIRS = ("models", "kaggle_staging/data", "data/processed/model_runs/20261005T185700_73caf4be66", "reports", "docs", "src", "scripts", "tests")
Z2_DATA_DIR, Z1_DATA_EXCEPTION = "data/", "data/processed/model_runs/20261005T185700_73caf4be66/"

SEEDS = (42, 43, 44, 45, 46)
ARMS = ("cap400", "cap2000")
CAP = 2000
V5_BEST_ITERATION = 393
SPLITS = ("train_stop", "validation")
ROWS = {"train_fit": 828_906, "train_stop": 241_856, "validation": 226_794}
SR_PLATT = (0.9845707773666175, 0.15046766329800063)
BOOTSTRAP_B, BOOTSTRAP_SEED, REPRO_B = 2000, 20261208, 50
USS_CAP_GB, USS_SOFT_GB, USS_BEFORE_SEED_GB, USS_BEFORE_F2_GB = 3.5, 3.3, 1.5, 3.0
RUNTIME_CAP_S = 120 * 60
LR_P_ESTIMATE = 291
PARITY_TOL = 1e-12
METRICS = ("roc_auc", "ap", "log_loss", "brier", "ece")
VERSIONS = {"python": "3.13.15", "lightgbm": "4.7.0", "numpy": "2.5.3", "pandas": "3.0.6", "scikit-learn": "1.9.1", "scipy": "1.18.1",
            "duckdb": "1.5.6", "pyarrow": "25.0.1", "psutil": "7.2.2"}

NOTE_ANCHOR = "Seed 42 `cap400` là V5; các seed khác là mô hình mới, không thay V5."
NOTE_PIPELINES = ("Đây là so sánh **hai pipeline** trên cùng nguồn 131 predictor, không phải so sánh hai thuật toán. Chênh lệch chỉ số vì vậy "
                  "gồm hiệu ứng của mọi thành phần trong bảng, và **không** được quy cho riêng thuật toán (logistic so với cây).")
MANDATORY_NOTES = (D.NOTE_SEED, NOTE_ANCHOR, NOTE_PIPELINES)

K_ = "kaggle_staging/data/"
M_ = "models/challenger_v5/"
PR = M_ + "pit_remediation/"
INPUTS: dict[str, tuple[str, str]] = {
    "X1": (K_ + "X_train_fit_v2.parquet", "f012285a412221db41fb588dd0458733b592bfe39e4acac384ff924f1bb5ba05"),
    "X2": (K_ + "X_train_stop_v2.parquet", "ce14972386399d6079920e59614df006484d14802e45cd247f5efa561a3db632"),
    "X3": (K_ + "X_validation_v2.parquet", "af89a3da68455aaa3ddc64091e4763caf5346307335a1e29dc7396447c85db7f"),
    "Y1": (K_ + "y_train_fit_v2.parquet", "2488f6b599382066fb5d8e0d3dc1782754cf60ed06d922df039f9bdaefc88934"),
    "Y2": (K_ + "y_train_stop_v2.parquet", "82fb5b3aebcf8aa309c16392527c0a0b369e59143152b02814e174f6b823dad9"),
    "Y3": (K_ + "y_validation_v2.parquet", "b4d1324803e3067610e3b1c8feb802b584d1c9c4303d1fdc921e1a8c973068f6"),
    "D1": ("DATA_LOCK.json", "26bb7de63459f75915e3c64154ad6c11c42739f33240680da54a45393ba71a95"),
    "D2": (K_ + "matrix_manifest.json", "39e05d2c0f9a738700be6fa693ec3b8e173b29c49ceb68be5cca8cc2c51370d0"),
    "M1": (M_ + "matrix_manifest.json", "39e05d2c0f9a738700be6fa693ec3b8e173b29c49ceb68be5cca8cc2c51370d0"),
    "M2": (M_ + "categorical_vocabulary_v2.json", "03c1387519bcbc9cb7f3ad87412fe5bc4f79ef32bcfdc5480b0f0bed94309fc1"),
    "M3": (M_ + "training_config_clean_3way.json", "81c5d077f5b599d589e3c54ae3a2bf61469b3d1a268b813570834bf26947b89c"),
    "M4": (M_ + "feature_list.json", "ad865b0d5396b869c3c55d856a64ee9871ede1a04e09f06f26cc621420e6be2d"),
    "M5": (K_ + "categorical_vocabulary_v2.json", "03c1387519bcbc9cb7f3ad87412fe5bc4f79ef32bcfdc5480b0f0bed94309fc1"),
    "R2b": ("reports/experiments/task03b_diagnostics/results.json", "4971ee87dde9fe9cc5ff0944c427d881e93f47e16e1db17cf5cc0fcc54cd7c98"),
    "P1": (M_ + "predictions_train_stop_clean_3way.parquet", "f63a0e414a6600421f5846185893d34dc1519153f8c40a6ee7e0bc3ca0054578"),
    "P2": (M_ + "predictions_validation_clean_3way.parquet", "7ac51fde80316003e0e172e7b311c2955e8c4f0ac8d10995ce0f5e6eedfe9150"),
    "P3": (M_ + "calibrated/calibrator_params.json", "01aa15dc0921980867199b88dafde754b348e0339689138e42f217de42265121"),
    "S1": (M_ + "sr11_7_clean/predictions_train_stop.parquet", "73328e70de3626dab4a135984c1c79a2e5b3e65d2d562e6e8d21af5cfe511543"),
    "S2": (M_ + "sr11_7_clean/predictions_validation.parquet", "6862f4bc1f1864a447460e433eaa264003c86861d19a6f99a173d698b5b56f57"),
    "S3": (M_ + "sr11_7_clean/calibrator_params.json", "26a282644d6081da4356e5d7b35d18a04a7241c8cebbd5885e3eb7e11107d635"),
    "S4": ("reports/experiments/v5_sr11_7_clean_audit.json", "85008c2add1eb84ffc04006dea4bc217feb205ba95740a39d3af21ba7aaa606e"),
    "T1": (PR + "B/predictions_train_stop.parquet", "decc7b6cf8af59292e5ab045aa29a819d785b96e541575a3e12fe1016bb1a5e7"),
    "T2": (PR + "B/predictions_validation.parquet", "df2a837cd8f7e311f20d9a5e2aeca2ef2657b252dc2da7816d6bc89014de6298"),
    "T3": (PR + "B/calibrator_params.json", "005fbfbb830719c66ad7ae55fda9130a4235d61bc1a8e4d9f7f617cba1c610c1"),
    "T4": (PR + "B_R/predictions_train_stop.parquet", "3787bf556c6c16734d5aab20a5eb0f80de62614b18d3fc0f50293d1b647d4955"),
    "T5": (PR + "B_R/predictions_validation.parquet", "e1bd33789b49cf8088b1794b0dc90bc32e73fdf82b882f4475984855ecf8f74b"),
    "T6": (PR + "B_R/calibrator_params.json", "8d2a121c378abf43716719c416d36efe7dcc708ab1f4573121e3b4d7bfd56f02"),
    "T7": (PR + "B_R/feature_list.json", "4d26aee2651c52457e116ec0c82110340861f026a23ff3a82ec0201101091f06"),
    "T8": (PR + "C/predictions_train_stop.parquet", "2b12d03362a5e7db5a0e8d5d09f6e96e05374459f56bfaaaa21a227360575533"),
    "T9": (PR + "C/predictions_validation.parquet", "0e410b95178a5869bbf5befc126afed1d3815fefdee913fd3f4a864915a37d30"),
    "T10": (PR + "C/calibrator_params.json", "f7153c89fe2fde8c6c93a8ae2f198136d85190659b6a2e3fac7c6e0d773e6b11"),
    "T11": (PR + "features_train_fit_pit_recon.parquet", "463a502ace448a78b21d2517c29baeaf1718ae90537d7bd5626d2ebda6f66dac"),
    "T12": (PR + "features_train_stop_pit_recon.parquet", "ca75c22b2e3f9507525b14ab8422b45f13e39d874adbd5ea047d308894256083"),
    "T13": (PR + "features_validation_pit_recon.parquet", "73372e583f9529abf9fd3a6ccaaee9b656c3f92193a4b3880d096b6c22f0e8d6"),
    "R9": ("reports/experiments/v5_pit_remediation_audit.json", "59989a1d7885534d09e4769bbf4cd572ad0b4b474a0dd94b90d8058a72ba934a"),
    "H1": ("reports/tuning/hyperparameter_tuning_results.json", "12169d25911f205005d9b66e7344a62c1b10c865e96223af3b2fbc65068d6032"),
}
CODE_PINS: dict[str, tuple[str, str]] = {
    "C1": ("src/credit_risk/models/v5_sr11_7_clean.py", "a0b02513d7c65d8a5daf332768f8378408b3e35e4ecaa6bd353ce6198c1557f3"),
    "C2": ("src/credit_risk/models/train_v5.py", "6ae2794ab64033696e4367e3933d8badb7cf78a834d4833a64b08712ab2a18c8"),
    "C3": ("src/credit_risk/models/calibration.py", "fed125fa41e4f419aa6aa7d55452ba578c923dd39bff7d433db44a4a7165df8f"),
    "C4": ("src/credit_risk/models/v5_pit_remediation.py", "dfb8fe8ca8c75abc2aeae02eac6203b59997a773bf7cd066fd7848829eb9ff8a"),
    "C5": ("scripts/experiments/run_v5_sr11_7_clean.py", "66805ae1ec28de25c573b1a11cd7fc32bc3a5cd845123c1fb9106548adfab1b1"),
    "C6": ("src/credit_risk/evaluation/fundamentals_diagnostics.py", "950012ed6edd7ad1a8010a8e0e6239552154410a7822b61f6f9818772db07a5d"),
    "C7": ("src/credit_risk/evaluation/multimodel_diagnostics.py", "7837e3d10b68ca03bbf8fbeeff1972eb72d059b5f269f4fbc2d1bba0b9a25e66"),
    "C8": ("src/credit_risk/models/dataset.py", "c566735cfae3b3c1cccb07908be3488d574dd0a1efdb181e4972a11159b5a653"),
    "C9": ("src/credit_risk/models/benchmark.py", "c8c1a053e40e655c3321a97cfec093d6e7f9ef3cb374fa664b11d40af2eb932f"),
    "C10": ("src/credit_risk/models/ensemble.py", "d54f8eed4ec289442c4ca7d08fad1f45e5a142a07d065006344f9153789697a3"),
    "C11": ("src/credit_risk/mlops/metrics.py", "5b8216e6a06692205025a75be755b705f48fcda559b26660462c16f2973aa270"),
    "C12": ("src/credit_risk/mlops/stability.py", "a2692b598605ed03f2c3ee8100ff23b17ffdc27cdfe99b3cf46f6b515103d11c"),
    "C13": ("src/credit_risk/mlops/config.py", "60f07632cbc19905e4eb14466a3b508574df23269ad81e286f655fa8cd8f35b5"),
    "C14": ("src/credit_risk/__init__.py", "9d8b6f318c56cd3cf5e5b7fded7166763e2bd2fb347122031919239bac275907"),
    "C15": ("src/credit_risk/evaluation/__init__.py", "2a505dc0b3d75eeaad2c88c1d34bc0b40a1c5e6dc5dfc77b5b5fb37ae8ecaf7a"),
    "C16": ("src/credit_risk/models/__init__.py", "66b090deefc75e905e81d695ebe577a7ed200d4c0f1e9196c9e0f09672f58420"),
    "C17": ("src/credit_risk/mlops/__init__.py", "53bc738d3cac8d9aa0794616369a316fdd926c9d4bdadc02b33807c5216c6056"),
}
INPUTS |= CODE_PINS


# ================================================================ IO, snapshot, AC-0
def inp(key: str) -> Path:
    return REPO_ROOT / INPUTS[key][0]  # the only accessor of allowlisted content


def read_json(key: str) -> Any:
    return json.loads(inp(key).read_text(encoding="utf-8"))


def read_pq(key: str, cols: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(inp(key), columns=cols)


def _py(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"not JSON serialisable: {type(v)}")


def jdump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=_py), encoding="utf-8")


def sha_mismatches(root: Path, pins: Mapping[str, tuple[str, str]]) -> list[str]:
    return [k for k, (rel, sha) in pins.items() if not (root / rel).is_file() or file_sha256(root / rel) != sha]


def input_mismatches() -> list[str]:
    return sha_mismatches(REPO_ROOT, INPUTS)


def foreign_modules(modules: Mapping[str, Any], root: Path, allowed: Sequence[str]) -> list[str]:
    """AC-0b: modules loaded from inside the repository (outside .venv) that are not registered."""
    root, out = Path(root).resolve(), set()
    for m in list(modules.values()):
        file = getattr(m, "__file__", None)
        if not file:
            continue
        path = Path(file).resolve()
        if not path.is_relative_to(root):
            continue
        rel = path.relative_to(root).as_posix()
        if rel.split("/")[0] != ".venv" and rel not in allowed:
            out.add(rel)
    return sorted(out)


def registered_modules() -> list[str]:
    return [rel for rel, _ in CODE_PINS.values()] + NEW_CODE


def runtime_versions() -> dict[str, str]:
    return {"python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "duckdb": duckdb.__version__, "pyarrow": pyarrow.__version__,
            "psutil": psutil.__version__}


def git_run(*args: str) -> tuple[list[str], str]:
    proc = subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True)
    return [e for e in proc.stdout.decode("utf-8").split("\0") if e], proc.stderr.decode("utf-8", errors="replace")


def worktree_status() -> set[str]:
    return set(git_run("status", "--porcelain=v1", "-z", "--untracked-files=all")[0])


def take_snapshot() -> list[D.Entry]:
    listing, warnings = git_run("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    cands, errors = D.collect_candidates(REPO_ROOT, listing, Z1_DIRS)
    data_files, errors2 = D.collect_candidates(REPO_ROOT, [], ("data",))
    cands |= data_files
    meta = {c for c in cands if c.startswith(Z2_DATA_DIR) and not c.startswith(Z1_DATA_EXCEPTION)}
    entries = D.protected_snapshot(REPO_ROOT, cands - meta, WRITE_SCOPE) + D.protected_snapshot(REPO_ROOT, meta, WRITE_SCOPE, meta_only=(Z2_DATA_DIR,))
    return sorted(set(entries + errors + errors2 + D.git_warnings(warnings)))


def preflight() -> dict[str, Any]:
    got = plan_sha256((REPO_ROOT / PLAN).read_bytes())
    if got != APPROVED_PLAN_SHA256:
        raise Blocked(f"AC-0a: plan canonical SHA-256 {got} != approved {APPROVED_PLAN_SHA256}")
    bad = input_mismatches()
    if bad:
        raise Blocked(f"AC-0b: input SHA-256 mismatch: {bad}")
    foreign = foreign_modules(sys.modules, REPO_ROOT, registered_modules())
    if foreign:
        raise Blocked(f"AC-0b: unregistered repository modules loaded: {foreign}")
    versions = runtime_versions()
    if versions != VERSIONS:
        raise Blocked(f"AC-0b: library versions differ: { {k: (v, VERSIONS[k]) for k, v in versions.items() if v != VERSIONS[k]} }")
    for rel in (OUT, MODEL_OUT):
        if (REPO_ROOT / rel).exists() and any((REPO_ROOT / rel).iterdir()):
            raise Blocked(f"AC-0c: output guard: {rel} is not empty")
    if (REPO_ROOT / CANDIDATE).exists():
        raise Blocked(f"AC-0c: output guard: {CANDIDATE} already exists")
    restricted = D.check_layers([rel for rel, _ in INPUTS.values()], [])["A_in_R"]
    if restricted:
        raise Blocked(f"AC-0d: allowlist intersects the restricted set R: {restricted}")
    return {"plan_sha_ok": True, "inputs_checked": len(INPUTS), "versions": versions}


# ================================================================ shared helpers
def gate(ctx: dict[str, Any], ac: str, ok: bool, message: str) -> None:
    if not ok:
        ctx["res"]["acceptance"][ac] = "FAIL"
        raise Blocked(f"{ac}: {message}")


def labels(key: str) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    df = read_pq(key)
    return df["case_id"].to_numpy(), df["target"].to_numpy(np.int32), df["date_decision"]


def platt_apply(a: float, b: float, raw: np.ndarray) -> np.ndarray:
    cal = ProbabilityCalibrator("platt")
    cal.params, cal.is_fitted = {"method": "platt", "A": a, "B": b}, True  # applies a stored mapping, fits nothing
    return cal.predict_proba(raw)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    m = metric_block(y, p)
    return {"roc_auc": m["roc_auc"], "ap": m["ap"], "log_loss": m["log_loss"], "brier": m["brier"], "ece": D.ece_safe(y, D.clip_prob(p)),
            "ece_10": m["ece_10"], "mean_pd": m["mean_pd"], "default_rate": m["default_rate"], "n": m["n"]}


def uss_now_gb() -> float:
    return psutil.Process().memory_full_info().uss / 1024 ** 3


def coefficient_rows(names: Sequence[str], res: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, t, sf, ss in zip(names, res["theta"], res["se_fisher"], res["se_sandwich"]):
        rows.append({"term": name, "theta": float(t), "se_fisher": float(sf), "se_sandwich": float(ss), "fisher_low": float(t - F.Z_DELTA * sf),
                     "fisher_high": float(t + F.Z_DELTA * sf), "sandwich_low": float(t - F.Z_DELTA * ss), "sandwich_high": float(t + F.Z_DELTA * ss),
                     "se_ratio_s_over_f": float(ss / sf), "label": LABEL})
    return rows


def public(res: dict[str, Any]) -> dict[str, Any]:
    """Diagnostics of a fit without arrays; coefficients are listed separately and only when identifiable."""
    return {k: v for k, v in res.items() if k not in ("theta", "theta_scoring", "se_fisher", "se_sandwich", "cov_fisher", "cov_sandwich")}


# ================================================================ R1 (read-only)
def stage_r1(ctx: dict[str, Any]) -> dict[str, Any]:
    ids, y, _ = labels("Y2")
    ids_v = read_pq("Y3", ["case_id"])["case_id"].to_numpy()
    r9 = read_json("R9")["fits"]
    sr_ref = read_json("S4")["platt"]
    out = {}
    for name, (kt, kv, kc), ref in (("SR11-7", ("S1", "S2", "S3"), sr_ref), ("B", ("T1", "T2", "T3"), r9["B"]["platt"]),
                                    ("B_R", ("T4", "T5", "T6"), r9["B_R"]["platt"]), ("C", ("T8", "T9", "T10"), r9["C"]["platt"])):
        cal = read_json(kc)
        a, b = float(cal["A"]), float(cal["B"])
        gate(ctx, "AC-4", (a, b) == (ref["A"], ref["B"]) and (name != "SR11-7" or (a, b) == SR_PLATT), f"{name}: (A, B) differ from R3/R9")
        diffs = {}
        for sp, key, want in (("train_stop", kt, ids), ("validation", kv, ids_v)):
            df = read_pq(key)
            gate(ctx, "AC-4", np.array_equal(df["case_id"].to_numpy(), want), f"{name} {sp}: case_id order")
            diffs[sp] = float(np.max(np.abs(platt_apply(a, b, df["raw_pd"].to_numpy(np.float64)) - df["calibrated_pd"].to_numpy(np.float64))))
        gate(ctx, "AC-4", max(diffs.values()) <= PARITY_TOL, f"{name}: Platt(raw_pd) != calibrated_pd {diffs}")
        z = F.platt_logit(read_pq(kt)["raw_pd"].to_numpy(np.float64))
        grad, fisher = F.platt_gradient(z, y, a, b), F.platt_fisher(z, a, b)
        gate(ctx, "AC-4", fisher["valid"] and fisher["inversion_residual_max"] <= 1e-9, f"{name}: Fisher invalid {fisher.get('invalid_reason')}")
        out[name] = {"A": a, "B": b, "apply_max_abs_diff": diffs, "gradient": grad, "fisher": fisher, "label": LABEL}
    return out


# ================================================================ R2 (diagnostic Cox regression)
def cox_fit(X: np.ndarray, y: np.ndarray, check: Any = None) -> dict[str, Any]:
    return P.logistic_mle(X, y, check=check)


def stage_r2(ctx: dict[str, Any]) -> dict[str, Any]:
    ids, y, _ = labels("Y3")
    p3 = read_json("P3")["calibrators"]["platt"]
    v5, sr = read_pq("P2"), read_pq("S2")
    gate(ctx, "AC-4", np.array_equal(v5["case_id"].to_numpy(), ids) and np.array_equal(sr["case_id"].to_numpy(), ids), "R2 case_id order")
    out = {}
    for name, p in (("v5_platt", platt_apply(p3["A"], p3["B"], v5["y_score"].to_numpy(np.float64))),
                    ("sr11_7_platt", sr["calibrated_pd"].to_numpy(np.float64))):
        z = F.platt_logit(D.clip_prob(p))
        res = cox_fit(np.column_stack([np.ones(len(z)), z]), y, ctx["check"])
        row = {**public(res), "label": LABEL}
        if res["status"] == "IDENTIFIABLE":
            row["coefficients"] = coefficient_rows(("alpha", "beta"), res)
        out[name] = row
    ctx["res"]["acceptance"]["AC-4"] = "PASS"
    return out


# ================================================================ F1 (V5 seeds and tree cap)
def curve_points(booster: Any, caps: Sequence[int]) -> list[int]:
    """Bounded by the trees the booster holds (early stopping truncates it), not by the rounds that ran."""
    return sorted(set(range(100, booster.num_trees() + 1, 100)) | set(caps))


def stage_f1(ctx: dict[str, Any]) -> dict[str, Any]:
    ds = load_verified_v5_matrices(REPO_ROOT / K_, REPO_ROOT / "DATA_LOCK.json")
    ds.X_train_combined = ds.y_train_combined = ds.case_ids_train_combined = None
    gate(ctx, "AC-3", ds.feature_names == read_json("M4") and len(ds.feature_names) == 134, "predictor order differs from feature_list.json")
    X = {"train_stop": ds.X_stop, "validation": ds.X_val}
    y = {"train_stop": ds.y_stop, "validation": ds.y_val}
    ids = {"train_stop": ds.case_ids_stop.to_numpy(), "validation": ds.case_ids_val.to_numpy()}
    stored = {"train_stop": read_pq("P1"), "validation": read_pq("P2")}
    p3 = read_json("P3")["calibrators"]["platt"]
    for sp in SPLITS:
        gate(ctx, "AC-3", len(y[sp]) == ROWS[sp] and np.array_equal(stored[sp]["case_id"].to_numpy(), ids[sp]), f"{sp}: rows / case_id order")
    gate(ctx, "AC-3", len(ds.y_fit) == ROWS["train_fit"], "TRAIN_FIT row count")
    params = read_json("M3")["lightgbm"]
    models = REPO_ROOT / MODEL_OUT
    models.mkdir(parents=True, exist_ok=True)
    seeds: dict[str, Any] = {}
    preds: dict[tuple[int, str, str, str], np.ndarray] = {}
    for seed in SEEDS:
        gc.collect()
        pyarrow.default_memory_pool().release_unused()
        before = uss_now_gb()
        if before > USS_BEFORE_SEED_GB:
            raise Blocked(f"RAM guard: current USS {before:.3f} GB > {USS_BEFORE_SEED_GB} GB before seed {seed}")
        guard = P.guard_callback(lambda: ctx["ram"].gb, lambda: time.monotonic() - ctx["t0"], USS_SOFT_GB, RUNTIME_CAP_S)
        clf = lgb.LGBMClassifier(**{**params, "random_state": seed, "n_estimators": CAP})
        clf.fit(ds.X_fit, ds.y_fit, eval_set=[(ds.X_stop, ds.y_stop)], eval_names=["train_stop"], eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(stopping_rounds=S.PATIENCE, verbose=False), lgb.log_evaluation(period=0), guard])
        ctx["check"]()
        losses = np.asarray(clf.evals_result_["train_stop"]["binary_logloss"], dtype=np.float64)
        K = len(losses)
        caps = {"cap400": P.best_iter_within(losses, 400), "cap2000": P.best_iter_within(losses, CAP)}
        flags = (["CAP_HIT_2000"] if K == CAP and K - caps["cap2000"] < S.PATIENCE else []) + (["EARLY_STOPPED_BY_400"] if K <= 400 else [])
        info: dict[str, Any] = {"seed": seed, "iterations_run": K, **caps, "best_iteration_": int(clf.best_iteration_), "flags": flags,
                                "booster_params": dict(clf.booster_.params), "train_stop_log_loss": {a: float(losses[caps[a] - 1]) for a in ARMS},
                                "platt": {}}
        for arm in ARMS:
            for sp in SPLITS:
                preds[seed, arm, sp, "raw"] = clf.predict_proba(X[sp], num_iteration=caps[arm])[:, 1]
            cal = S.fit_platt(preds[seed, arm, "train_stop", "raw"], y["train_stop"])
            a, b = float(cal.params["A"]), float(cal.params["B"])
            for sp in SPLITS:
                preds[seed, arm, sp, "platt"] = cal.predict_proba(preds[seed, arm, sp, "raw"])
            z = F.platt_logit(preds[seed, arm, "train_stop", "raw"])
            info["platt"][arm] = {"A": a, "B": b, "gradient": F.platt_gradient(z, y["train_stop"], a, b), "fisher": F.platt_fisher(z, a, b)}
        # VALIDATION curve: descriptive only, accumulated tree blocks
        booster, score, done, curve = clf.booster_, np.zeros(len(y["validation"])), 0, []
        for k in curve_points(booster, caps.values()):
            score += booster.predict(X["validation"], start_iteration=done, num_iteration=k - done, raw_score=True)
            done = k
            p = expit(score)
            curve.append({"seed": seed, "k": k, "log_loss": compute_log_loss(y["validation"], p), "roc_auc": float(roc_auc_score(y["validation"], p)),
                          "label": LABEL})
        info["validation_curve"] = curve
        (models / f"model_seed{seed}.txt").write_text(booster.model_to_string(num_iteration=-1), encoding="utf-8")
        for sp in SPLITS:
            pd.DataFrame({"case_id": ids[sp], **{f"{kind}_pd_{arm}": preds[seed, arm, sp, kind] for arm in ARMS for kind in ("raw", "platt")}}
                         ).to_parquet(models / f"predictions_{sp}_seed{seed}.parquet", index=False)
        jdump(models / f"platt_seed{seed}.json", {arm: {"method": "platt", "A": v["A"], "B": v["B"], "num_iteration": caps[arm]}
                                                  for arm, v in info["platt"].items()})
        seeds[str(seed)] = info
        ctx["res"]["f1_seeds"] = seeds  # evidence survives a later stop
        # AC-3
        gate(ctx, "AC-3", caps["cap2000"] == info["best_iteration_"], f"seed {seed}: best_iter_within != best_iteration_ {info['best_iteration_']}")
        gate(ctx, "AC-3", K > 400 or caps["cap400"] == caps["cap2000"], f"seed {seed}: K <= 400 but the arms differ")
        mine = [v for (s, *_), v in preds.items() if s == seed]
        gate(ctx, "AC-3", all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in mine), f"seed {seed}: score outside [0, 1]")
        if seed == 42:
            parity = {sp: float(np.max(np.abs(preds[42, "cap400", sp, "raw"] - stored[sp]["y_score"].to_numpy(np.float64)))) for sp in SPLITS}
            platt = info["platt"]["cap400"]
            parity.update(platt_A=abs(platt["A"] - p3["A"]), platt_B=abs(platt["B"] - p3["B"]), cap400=caps["cap400"])
            info["v5_parity"] = parity
            gate(ctx, "AC-3", caps["cap400"] == V5_BEST_ITERATION and max(parity[k] for k in (*SPLITS, "platt_A", "platt_B")) <= PARITY_TOL,
                 f"seed 42 does not reproduce V5: {parity}")
        print(f"[F1] seed {seed}: K={K} cap400={caps['cap400']} cap2000={caps['cap2000']} {flags} "
              f"({time.monotonic() - ctx['t0']:.0f} s, USS {ctx['ram'].gb:.2f} GB)", flush=True)
        del clf, booster, score
    ctx["res"]["acceptance"]["AC-3"] = "PASS"
    del ds, X
    gc.collect()
    return f1_summary(y, preds, seeds)


def f1_summary(y: dict[str, np.ndarray], preds: dict, seeds: dict[str, Any]) -> dict[str, Any]:
    table = [{"seed": s, "arm": arm, "split": sp, "score": kind, **metrics(y[sp], preds[s, arm, sp, kind]), "label": LABEL}
             for s in SEEDS for arm in ARMS for sp in SPLITS for kind in ("raw", "platt")]
    r2b = read_json("R2b")["p1"]["bootstrap"]["ci"]
    half = {(r.get("split", "validation"), r["score_type"], r["metric"]): (r["ci_high"] - r["ci_low"]) / 2 for r in r2b}
    agg = []
    for sp in SPLITS:
        for kind, score_type in (("raw", "raw"), ("platt", "calibrated")):
            for m in METRICS:
                v = np.array([r[m] for r in table if r["arm"] == "cap400" and r["split"] == sp and r["score"] == kind])
                h = half.get((sp, score_type, "ece_10" if m == "ece" else m))
                agg.append({"split": sp, "score": kind, "metric": m, "mean": float(v.mean()), "sd_n5": float(v.std(ddof=1)), "min": float(v.min()),
                            "max": float(v.max()), "range": float(np.ptp(v)), "ci03b_half_width": h,
                            "range_over_half_width": None if not h else float(np.ptp(v) / h), "label": LABEL})
    pv = [preds[s, "cap400", "validation", "platt"] for s in SEEDS]
    sd = np.std(np.vstack(pv), axis=0, ddof=1)
    case_level = {"pd_sd_median": float(np.median(sd)), "pd_sd_p95": float(np.quantile(sd, 0.95)), "pd_sd_max": float(sd.max()),
                  "spearman": [{"seed_a": a, "seed_b": b, "rho": float(spearmanr(pv[i], pv[j]).statistic), "label": LABEL}
                               for i, a in enumerate(SEEDS) for j, b in enumerate(SEEDS) if i < j],
                  "tier_flip_share": P.tier_flip_share(pv, F.POLICY_THRESHOLDS)}
    delta = []
    for s in SEEDS:
        for sp in SPLITS:
            for kind in ("raw", "platt"):
                a, b = (next(r for r in table if (r["seed"], r["arm"], r["split"], r["score"]) == (s, arm, sp, kind)) for arm in ARMS)
                row = {"seed": s, "split": sp, "score": kind, **{f"delta_{m}": b[m] - a[m] for m in METRICS}, "label": LABEL}
                if kind == "raw":
                    if np.array_equal(preds[s, "cap400", sp, "raw"], preds[s, "cap2000", sp, "raw"]):
                        row["delong_note"] = "identical arms"
                    else:
                        d = D.delong_pair(y[sp], preds[s, "cap2000", sp, "raw"], preds[s, "cap400", sp, "raw"])
                        row.update(delong_p_raw=d["p_value"], delong_ci_low=d["ci_95_low"], delong_ci_high=d["ci_95_high"])
                delta.append(row)
    tiers = [{"seed": s, "arm": arm, "split": "validation", **r, "label": LABEL}
             for s in SEEDS for arm in ARMS for r in F.tier_table(y["validation"], preds[s, arm, "validation", "platt"])]
    return {"seeds": seeds, "metric_table": table, "seed_aggregate": agg, "case_level": case_level, "cap_delta": delta, "tiers": tiers,
            "seeds_with_cap2000_above_400": sum(seeds[str(s)]["cap2000"] > 400 for s in SEEDS)}


# ================================================================ F2 (unpenalised logistic regression, B_R)
def br_frame(x_key: str, recon_key: str, features: list[str], vocab: dict[str, list[str]]) -> tuple[pd.DataFrame, np.ndarray]:
    recon_name = "pit_applprev_applications_30d"
    df = pd.read_parquet(inp(x_key), columns=["case_id"] + [c for c in features if c != recon_name])
    ids = df.pop("case_id").to_numpy()
    rec = read_pq(recon_key)
    pos = pd.Index(rec["case_id"].to_numpy()).get_indexer(ids)
    if (pos < 0).any() or not rec["case_id"].is_unique:
        raise Blocked(f"{recon_key}: reconstruction does not cover {x_key} 1:1 by case_id")
    df[recon_name] = rec[recon_name].to_numpy(np.float32)[pos]
    for col, cats in vocab.items():
        if col in df:
            df[col] = df[col].astype(object).astype(pd.CategoricalDtype(categories=cats, ordered=False))
    return df[features], ids


def predict_chunked(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return np.concatenate([expit(X[i:i + P.CHUNK].astype(np.float64) @ theta) for i in range(0, len(X), P.CHUNK)])


def stage_f2(ctx: dict[str, Any]) -> dict[str, Any]:
    gc.collect()
    pyarrow.default_memory_pool().release_unused()
    estimate = sum(ROWS.values()) * LR_P_ESTIMATE * 4 / 1024 ** 3
    now = uss_now_gb()
    if now + estimate + 0.5 > USS_BEFORE_F2_GB:
        raise Blocked(f"RAM guard before F2: {now:.2f} + {estimate:.2f} + 0.5 GB > {USS_BEFORE_F2_GB} GB")
    features, vocab = read_json("T7"), read_json("M2")
    gate(ctx, "AC-5", len(features) == 131, "B_R feature list is not 131 predictors")
    keys = {"train_fit": ("X1", "T11", "Y1"), "train_stop": ("X2", "T12", "Y2"), "validation": ("X3", "T13", "Y3")}
    X: dict[str, np.ndarray] = {}
    y, ids, dates, spec = {}, {}, {}, {}
    for sp, (kx, kr, ky) in keys.items():  # one raw frame in memory at a time; TRAIN_FIT first
        frame, ids[sp] = br_frame(kx, kr, features, vocab)
        want, y[sp], dates[sp] = labels(ky)
        gate(ctx, "AC-5", len(frame) == ROWS[sp] and np.array_equal(ids[sp], want), f"{sp}: rows / case_id order")
        if sp == "train_fit":
            X[sp], spec = P.fit_design(frame, check=ctx["check"])
        else:
            X[sp] = P.transform(frame, spec)
        del frame
        gc.collect()
        ctx["check"]()
        gate(ctx, "AC-5", np.isfinite(X[sp]).all(), f"{sp}: non-finite design matrix")
    names = spec["columns"]
    print(f"[F2] design: p={len(names)} (dropped {len(spec['dropped'])}) ({time.monotonic() - ctx['t0']:.0f} s, USS {ctx['ram'].gb:.2f} GB)", flush=True)
    mle = P.logistic_mle(X["train_fit"], y["train_fit"], check=ctx["check"])
    theta = mle["theta_scoring"]
    pred = {sp: predict_chunked(X[sp], theta) for sp in SPLITS}
    gate(ctx, "AC-5", np.isfinite(theta).all() and all(np.isfinite(p).all() for p in pred.values()), "non-finite theta or PD")
    out: dict[str, Any] = {"fit": {**public(mle), "label": LABEL}, "columns": names, "dropped": spec["dropped"]}
    if mle["status"] == "IDENTIFIABLE":
        out["coefficients"] = coefficient_rows(names, mle)
        bands, p = {}, pred["validation"]
        order = np.argsort(p, kind="stable")
        picks = order[[int(q * (len(p) - 1)) for q in np.arange(0.1, 1.0, 0.1)]]
        rows = [{"decile": i + 1, "pd": float(p[j]), "label": LABEL} for i, j in enumerate(picks)]
        for kind in ("fisher", "sandwich"):
            eta, se = P.delta_logit_band(X["validation"], theta, mle[f"cov_{kind}"], check=ctx["check"])
            low, high = expit(eta - F.Z_DELTA * se), expit(eta + F.Z_DELTA * se)
            gate(ctx, "AC-5", np.isfinite(se).all(), f"non-finite {kind} band")
            bands[kind] = {"se_logit_median": float(np.median(se)), "se_logit_p95": float(np.quantile(se, 0.95)),
                           "pd_width_median": float(np.median(high - low)), "pd_width_p95": float(np.quantile(high - low, 0.95))}
            for row, j in zip(rows, picks):
                row.update({f"{kind}_low": float(low[j]), f"{kind}_high": float(high[j])})
        out.update(bands=bands, bands_at_deciles=rows)
    models = REPO_ROOT / MODEL_OUT
    jdump(models / "lr_design.json", {**spec, "status": mle["status"], "theta": theta.tolist() if mle["status"] == "IDENTIFIABLE" else None})
    for sp in SPLITS:
        pd.DataFrame({"case_id": ids[sp], "raw_pd": pred[sp]}).to_parquet(models / f"predictions_{sp}_lr.parquet", index=False)
    X.clear()
    gc.collect()
    out.update(compare_with_br(ctx, y, ids, dates["validation"], pred))
    ctx["res"]["acceptance"]["AC-5"] = "PASS"
    return out


def compare_with_br(ctx: dict[str, Any], y: dict, ids: dict, val_dates: pd.Series, pred: dict) -> dict[str, Any]:
    br = {"train_stop": read_pq("T4"), "validation": read_pq("T5")}
    table, delong, scores = [], [], {}
    for sp in SPLITS:
        gate(ctx, "AC-5", np.array_equal(br[sp]["case_id"].to_numpy(), ids[sp]), f"B_R {sp}: case_id order")
        streams = {"lr": pred[sp], "br_raw": br[sp]["raw_pd"].to_numpy(np.float64), "br_platt": br[sp]["calibrated_pd"].to_numpy(np.float64)}
        table += [{"model": k, "split": sp, **metrics(y[sp], v), "label": LABEL} for k, v in streams.items()]
        for other in ("br_raw", "br_platt"):
            d = D.delong_pair(y[sp], streams["lr"], streams[other])
            delong.append({"pair": f"lr - {other}", "split": sp, "delta_auc": d["delta_auc_internal"], "ci_low": d["ci_95_low"], "ci_high": d["ci_95_high"],
                           "p_value": d["p_value"], "label": LABEL})
        if sp == "validation":
            scores = streams
    months = pd.to_datetime(val_dates).dt.strftime("%Y-%m").to_numpy()
    sets = {k: ("log_loss", "brier") for k in scores}

    def progress(b: int) -> None:
        print(f"  [bootstrap] {b}/{BOOTSTRAP_B} ({time.monotonic() - ctx['t0']:.0f} s, USS {ctx['ram'].gb:.2f} GB)", flush=True)
        ctx["check"]()

    boot = D.paired_bootstrap(y["validation"], scores, months, sets, BOOTSTRAP_B, BOOTSTRAP_SEED, progress)
    rep = D.paired_bootstrap(y["validation"], scores, months, sets, REPRO_B, BOOTSTRAP_SEED)
    draws, point = boot["draws"], boot["point"]
    checks = {"no_degenerate_replicate": boot["degenerate"] == 0,
              "reproducible_bitwise": all(draws[k][m][:REPRO_B].tobytes() == rep["draws"][k][m].tobytes() for k in sets for m in rep["draws"][k]),
              "finite_and_ordered": True, "identity_zero": True, "antisymmetric": True}
    deltas = []
    for other in ("br_raw", "br_platt"):
        for m in ("log_loss", "brier"):
            est = point["lr"][m] - point[other][m]
            low, high = D.percentile_ci(D.delta_draws(draws, "lr", other, m))
            pc = D.pairing_checks(draws, "lr", other, m)
            checks["finite_and_ordered"] &= D.validate_ci(est, low, high)["valid"]
            checks["identity_zero"] &= pc["identity_zero"]
            checks["antisymmetric"] &= pc["antisym_draws"] and pc["antisym_ci"]
            deltas.append({"pair": f"lr - {other}", "metric": f"delta_{m}", "estimate": est, "ci_low": low, "ci_high": high, "label": LABEL})
    ctx["res"]["bootstrap_checks"] = checks
    gate(ctx, "AC-6", all(checks.values()), f"paired bootstrap checks failed: {checks}")
    return {"metric_table": table, "delong": delong, "bootstrap": {"B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "deltas": deltas, "checks": checks}}


# ================================================================ AC-6, report, AC-7
def ac6(ctx: dict[str, Any]) -> None:
    ref = {(r["split"], r["score_type"]): r for r in read_json("R2b")["p0"]["metric_table"] if r["model"] == "V5"}
    f1 = ctx["res"]["f1"]
    worst = 0.0
    for r in f1["metric_table"]:
        if r["seed"] == 42 and r["arm"] == "cap400":
            want = ref[r["split"], "raw" if r["score"] == "raw" else "calibrated"]
            worst = max(worst, *(abs(r[k] - want[k]) for k in ("roc_auc", "ap", "log_loss", "brier", "ece_10")), abs(round(r["ece"], 6) - want["ece_10"]))
    totals: dict[tuple[int, str], int] = {}
    for r in f1["tiers"]:
        totals[r["seed"], r["arm"]] = totals.get((r["seed"], r["arm"]), 0) + r["n"]
    ctx["res"]["ac6"] = {"v5_published_max_abs_diff": worst, "tier_totals_ok": set(totals.values()) == {ROWS["validation"]}}
    gate(ctx, "AC-6", worst <= PARITY_TOL and set(totals.values()) == {ROWS["validation"]}, f"{ctx['res']['ac6']}")
    ctx["res"]["acceptance"]["AC-6"] = "PASS"


def fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, (float, np.floating)):
        return f"{v:.3e}" if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5) else f"{v:.6f}"
    return ", ".join(map(str, v)) if isinstance(v, list) else str(v)


def md(rows: Sequence[Mapping[str, Any]], cols: Sequence[str]) -> list[str]:
    return [f"_{LABEL} · promotion: NONE_", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols),
            *["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows], ""]


def section(plan: str, start: str, end: str) -> str:
    return plan[plan.index(start):plan.index(end)].strip()


def guard_report(text: str) -> dict[str, Any]:
    for note in MANDATORY_NOTES:  # registered sentences are stripped before the scan, as C7 does with its own notes
        text = text.replace(note, " ")
    return D.report_guard(text)


def build_report(res: dict[str, Any], plan: str) -> str:
    f1, f2 = res["f1"], res["f2"]
    L = [f"# TASK 03D — Bất định tham số và độ nhạy huấn luyện ({SPEC_ID}, {DEC_ID})", "",
         f"**{LABEL}.** promotion: NONE. TEST và Lockbox không được đọc. PLAN canonical SHA-256 `{APPROVED_PLAN_SHA256}`.", "",
         "## R1. Fisher và gradient của các Platt calibrator (TRAIN_STOP, tham số đã lưu)", ""]
    L += md([{"calibrator": k, "A": v["A"], "B": v["B"], "se_A": v["fisher"]["se_A"], "se_B": v["fisher"]["se_B"], "corr": v["fisher"]["corr"],
              "grad_l2_over_n": v["gradient"]["grad_l2_over_n"], "stationarity": v["gradient"]["diagnostic_status"]} for k, v in res["r1"].items()],
            ("calibrator", "A", "B", "se_A", "se_B", "corr", "grad_l2_over_n", "stationarity"))
    L += ["SE theo độ cong, có điều kiện trên điểm cố định; không phải SE MLE đã xác thực nếu gradient không đạt.", "",
          "## R2. Calibration slope/intercept (Cox) trên VALIDATION — chỉ chẩn đoán", ""]
    rows = []
    for name, r in res["r2"].items():
        if r["status"] == "IDENTIFIABLE":
            rows += [{"model": name, "status": r["status"], **c} for c in r["coefficients"]]
        else:
            rows.append({"model": name, "status": r["status"], "term": "; ".join(r["reasons"])})
    L += md(rows, ("model", "status", "term", "theta", "se_fisher", "se_sandwich", "fisher_low", "fisher_high", "sandwich_low", "sandwich_high"))
    L += ["(α, β) không được dùng để hiệu chỉnh lại và không ghi vào artifact mô hình.", "", "## F1. V5 nhiều seed và trần cây", "",
          D.NOTE_SEED, "", NOTE_ANCHOR, "",
          "Seed đổi đồng thời lấy mẫu dựng bin, bagging và feature fraction nên đây là hiệu ứng gộp. SD với n = 5 (4 bậc tự do) rất bất định.", "",
          "### Q-CAP: số cây theo seed", ""]
    L += md(list(f1["seeds"].values()), ("seed", "iterations_run", "cap400", "cap2000", "flags"))
    L += [f"Số seed có `cap2000` > 400: {f1['seeds_with_cap2000_above_400']}/{len(SEEDS)}. `cap2000` chọn số cây bằng TRAIN_STOP; "
          "nếu có cờ `CAP_HIT_2000` thì không được gọi là số cây tối ưu.", "", "### Δ(`cap2000` − `cap400`); p DeLong thô, không Holm, chỉ mô tả", ""]
    L += md(f1["cap_delta"], ("seed", "split", "score", *(f"delta_{m}" for m in METRICS), "delong_p_raw"))
    L += ["### Q-SEED (arm `cap400`): tổng hợp qua 5 seed", ""]
    L += md(f1["seed_aggregate"], ("split", "score", "metric", "mean", "sd_n5", "min", "max", "range", "ci03b_half_width", "range_over_half_width"))
    L += ["Nửa độ rộng CI lấy từ TASK 03B (trạng thái REPORTED), chỉ để so cỡ.", "", "### Từng seed", ""]
    L += md(f1["metric_table"], ("seed", "arm", "split", "score", *METRICS))
    c = f1["case_level"]
    L += ["### Mức hồ sơ (VALIDATION, Platt, `cap400`)", ""]
    L += md([{k: v for k, v in c.items() if k != "spearman"}], ("pd_sd_median", "pd_sd_p95", "pd_sd_max", "tier_flip_share"))
    L += md(c["spearman"], ("seed_a", "seed_b", "rho"))
    L += [D.NOTE_THRESHOLD, "", "### Độ nhạy siêu tham số đã có (read-only, `H1`)", "",
          "Ma trận challenger_v2, chỉ TRAIN_STOP, cấu hình được lấy trên chính tập đó; không refit.", ""]
    L += md(read_json("H1")["all_trials"], ("trial", "stop_auc", "best_iteration"))
    fit = f2["fit"]
    L += ["## F2. Logistic regression MLE không phạt (B_R 131 biến, giữ 5 biến thuế)", "",
          f"Trạng thái: **{fit['status']}**; lý do: {fit['reasons'] or 'không'}; cờ: {fit['flags'] or 'không'}. "
          f"p = {fit['p']} (gồm intercept), n = {fit['n']}, vòng Newton {fit['iterations']}.", ""]
    cert = fit["certificate"]
    L += md([{**fit, **{f"cert_{k}": v for k, v in cert.items()}}],
            ("grad_inf_over_n", "decrement_over_2n", "condition_number", "inversion_residual_max", "cert_status", "cert_m", "cert_b", "cert_rho_norm"))
    if fit["status"] == "IDENTIFIABLE":
        ratio = np.array([r["se_ratio_s_over_f"] for r in f2["coefficients"]])
        L += [f"SE_S / SE_F: trung vị {np.median(ratio):.4f}, min {ratio.min():.4f}, max {ratio.max():.4f}. "
              "Tỷ số xa 1 là dấu hiệu sai dạng hoặc phương sai không đúng mô hình; không chứng minh nguyên nhân.", "",
              "Hệ số đầy đủ: `tables/lr_coefficients.csv`. Hệ số trên thang chuẩn hóa; hệ số và chỉ báo thiếu của biến thuế có thể phản ánh thời gian.", "",
              "### Dải PD (delta method, VALIDATION)", ""]
        L += md([{"estimator": k, **v} for k, v in f2["bands"].items()], ("estimator", "se_logit_median", "se_logit_p95", "pd_width_median", "pd_width_p95"))
        L += md(f2["bands_at_deciles"], ("decile", "pd", "fisher_low", "fisher_high", "sandwich_low", "sandwich_high"))
    else:
        L += ["Không công bố θ̂ hay SE như MLE; chỉ số dự báo dưới đây là của điểm Newton dừng lại.", ""]
    L += [f"Cột bị bỏ: {len(f2['dropped'])} (lý do từng cột trong `tables/lr_dropped_columns.csv`).", "",
          "### So sánh hai pipeline LR và B_R", "", NOTE_PIPELINES, "",
          section(plan, "- **Diễn giải so sánh LR–B_R", "- LR không dùng TRAIN_STOP"), ""]
    L += md(f2["metric_table"], ("model", "split", *METRICS))
    L += md(f2["delong"], ("pair", "split", "delta_auc", "ci_low", "ci_high", "p_value"))
    L += md(f2["bootstrap"]["deltas"], ("pair", "metric", "estimate", "ci_low", "ci_high"))
    L += [D.NOTE_PAIRED, "", section(plan, "### 4.5.", "### 4.6."), "", section(plan, "## 5. Phụ thuộc PIT", "## 6. DEC"), "",
          "## Giới hạn", "",
          "- VALIDATION đã được xem nhiều lần: mọi kết quả là mô tả.",
          "- Chưa đo bất định do refit trên mẫu bootstrap, do siêu tham số ngoài trần cây, hay phụ thuộc theo tháng.",
          f"- {D.NOTE_NOT_SELECT}", ""]
    return "\n".join(L)


def write_outputs(res: dict[str, Any], out: Path) -> None:
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    f1, f2 = res["f1"], res["f2"]
    for name, rows in (("f1_metrics", f1["metric_table"]), ("f1_seed_aggregate", f1["seed_aggregate"]), ("f1_cap_delta", f1["cap_delta"]),
                       ("f1_tiers", f1["tiers"]), ("f1_validation_curve", [r for s in f1["seeds"].values() for r in s["validation_curve"]]),
                       ("lr_coefficients", f2.get("coefficients", [])), ("lr_vs_br_metrics", f2["metric_table"]),
                       ("lr_dropped_columns", [{"column": k, "reason": v, "label": LABEL} for k, v in f2["dropped"].items()])):
        if rows:
            pd.DataFrame(rows).to_csv(tables / f"{name}.csv", index=False, encoding="utf-8")
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed, s in f1["seeds"].items():
        ax.plot([r["k"] for r in s["validation_curve"]], [r["log_loss"] for r in s["validation_curve"]], marker=".", label=f"seed {seed}")
    ax.axvline(400, color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="số cây", ylabel="LogLoss VALIDATION", title=f"{LABEL} — mô tả")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "f1_validation_curve.png", dpi=120)
    plt.close(fig)
    if "coefficients" in f2:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist([r["se_ratio_s_over_f"] for r in f2["coefficients"]], bins=40)
        ax.set(xlabel="SE sandwich / SE Fisher", ylabel="số hệ số", title=f"{LABEL} — LR B_R")
        fig.tight_layout()
        fig.savefig(figs / "f2_se_ratio.png", dpi=120)
        plt.close(fig)


def finalize(ctx: dict[str, Any]) -> None:
    res, out = ctx["res"], ctx["out"]
    ac6(ctx)
    write_outputs(res, out)
    plan = (REPO_ROOT / PLAN).read_text(encoding="utf-8").replace("\r\n", "\n")
    text = build_report(res, plan)
    guard = guard_report(text)
    (out / "report.md").write_text(text, encoding="utf-8")
    present = all(note in text for note in MANDATORY_NOTES) and section(plan, "### 4.5.", "### 4.6.") in text and section(plan, "## 5. Phụ thuộc PIT", "## 6. DEC") in text
    res["ac7"] = {"report_guard": guard, "mandatory_present": present}
    gate(ctx, "AC-7", guard["pass"] and present, f"{res['ac7']}")
    res["acceptance"]["AC-7"] = "PASS"


# ================================================================ main
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.monotonic()
    out = REPO_ROOT / OUT
    res: dict[str, Any] = {"spec_id": SPEC_ID, "decision": DEC_ID, "plan_sha256_canonical": APPROVED_PLAN_SHA256, "label": LABEL, "promotion": "NONE",
                           "acceptance": {f"AC-{i}": "NOT_RUN" for i in (0, 3, 4, 5, 6, 7, 8)}, "stages": [],
                           "inputs": {k: {"path": rel, "sha256": sha} for k, (rel, sha) in INPUTS.items()}}
    try:
        res["preflight"] = preflight()
    except Blocked as exc:
        print(f"BLOCKED: {exc}")
        return 2
    status_before = worktree_status()
    snap_before: list[D.Entry] = []
    with PeakUss() as ram:
        def check() -> None:
            if ram.gb >= USS_SOFT_GB:
                raise Blocked(f"RAM guard: peak USS {ram.gb:.3f} GB >= {USS_SOFT_GB} GB")
            if time.monotonic() - t0 > RUNTIME_CAP_S:
                raise Blocked("runtime guard: > 120 min")

        ctx = {"res": res, "ram": ram, "t0": t0, "out": out, "check": check}
        try:
            snap_before = take_snapshot()
            out.mkdir(parents=True, exist_ok=True)
            jdump(out / "protected_snapshot_before.json", [list(e) for e in snap_before])
            jdump(out / "git_status_before.json", sorted(status_before))
            gaps = D.evidence_gaps(snap_before, WRITE_SCOPE)
            gate(ctx, "AC-0", not gaps and not [e for e in snap_before if D.is_restricted(e[0]) and e[1] == "sha256"],
                 f"snapshot S0 has {len(gaps)} evidence gap(s) or hashed a restricted path: {gaps[:3]}")
            res["acceptance"]["AC-0"] = "PASS"
            print(f"[AC-0] PASS, snapshot {len(snap_before)} entries ({time.monotonic() - t0:.0f} s)", flush=True)
            res["r1"] = stage_r1(ctx)
            jdump(out / "results_r1.json", res["r1"])
            res["stages"].append("R1")
            decisions = REPO_ROOT / "DECISIONS.md"
            res["decisions_sha256_at_run"] = file_sha256(decisions)
            try:
                P.check_dec(decisions.read_text(encoding="utf-8"), DEC_ID, APPROVED_PLAN_SHA256)
            except ValueError as exc:
                raise Blocked(f"DEC_GATE_BLOCKED: {exc}") from exc
            res["stages"].append("DEC")
            for name, stage in (("r2", stage_r2), ("f1", stage_f1), ("f2", stage_f2)):
                res[name] = stage(ctx)
                jdump(out / f"results_{name}.json", res[name])
                res["stages"].append(name.upper())
                check()
                print(f"[{name.upper()}] done ({time.monotonic() - t0:.0f} s, USS {ram.gb:.2f} GB)", flush=True)
            finalize(ctx)
        except Exception as exc:  # any failure stops: keep every file, record the evidence, never retry
            res["blocked"] = str(exc) if isinstance(exc, Blocked) else f"unexpected error: {exc!r}"
            if not isinstance(exc, Blocked):
                res["traceback"] = traceback.format_exc()
    out.mkdir(parents=True, exist_ok=True)
    bad_after = input_mismatches()
    snap_after = take_snapshot() if snap_before else []
    gaps0, gaps1 = (D.evidence_gaps(s, WRITE_SCOPE) for s in (snap_before, snap_after))
    cmp_s = D.compare_snapshots(snap_before, snap_after) if snap_before else {"equal": False, "changed": [], "added": [], "removed": []}
    jdump(out / "protected_snapshot_after.json", [list(e) for e in snap_after])
    outside = [e for e in sorted(worktree_status() ^ status_before) if not D.in_write_scope(e[3:], WRITE_SCOPE)]
    pkl = sum(1 for rel in (OUT, MODEL_OUT) if (REPO_ROOT / rel).exists() for _ in (REPO_ROOT / rel).rglob("*.pkl"))
    foreign = foreign_modules(sys.modules, REPO_ROOT, registered_modules()) if snap_before and "blocked" not in res else []
    res["meta"] = {"runtime_s": round(time.monotonic() - t0, 1), "peak_uss_gb": round(ram.gb, 3), "pkl_files": pkl,
                   "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    ac8 = {"input_mismatches_after": bad_after, "snapshot_equal": cmp_s["equal"], "snapshot_changed": cmp_s["changed"][:20],
           "snapshot_added": cmp_s["added"][:20], "snapshot_removed": cmp_s["removed"][:20], "evidence_gaps_s0": [list(e) for e in gaps0],
           "evidence_gaps_s1": [list(e) for e in gaps1], "git_status_changes_outside_write_scope": outside, "foreign_modules_after": foreign}
    ok8 = bool(ram.gb < USS_CAP_GB and res["meta"]["runtime_s"] <= RUNTIME_CAP_S and not bad_after and cmp_s["equal"] and not gaps0 and not gaps1
               and not outside and pkl == 0 and not foreign)
    res["ac8"] = ac8
    res["acceptance"]["AC-8"] = "PASS" if ok8 else "FAIL"
    if "blocked" in res or not ok8:
        jdump(out / "run_blocked.json", res)
        print(f"BLOCKED: {res.get('blocked', 'AC-8 failed: ' + json.dumps(ac8, ensure_ascii=False)[:800])}")
        return 1
    jdump(out / "results.json", res)
    files = [*NEW_CODE, PLAN]
    files += sorted(p.relative_to(REPO_ROOT).as_posix() for rel in (OUT, MODEL_OUT) for p in (REPO_ROOT / rel).rglob("*") if p.is_file())
    jdump(REPO_ROOT / CANDIDATE, {
        "candidate_id": f"CR_TASK03D_{datetime.now(timezone.utc):%Y%m%d}", "task": "TASK-03D", "spec_id": SPEC_ID, "decision": DEC_ID,
        "plan_sha256_canonical": APPROVED_PLAN_SHA256, "label": LABEL, "promotion": "NONE",
        "file_inventory": {rel: {"sha256": file_sha256(REPO_ROOT / rel), "size_bytes": (REPO_ROOT / rel).stat().st_size} for rel in files},
        "not_hashed_restricted_path": {rel: "set R: never read by the runner; hash it outside" for rel in R_PATH_CODE_FILES},
        "acceptance": res["acceptance"], "meta": res["meta"]})
    print(json.dumps({"acceptance": res["acceptance"], "meta": res["meta"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
