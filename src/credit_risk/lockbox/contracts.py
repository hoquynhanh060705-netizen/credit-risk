"""Lockbox contracts (SPEC-LOCKBOX-EVAL-V1.1, DEC-FINAL-TEST-001): perimeter, blind-label barrier, SHA-256 pins, the 6 streams.

Nothing in this package names the quarantined split: every function takes `split_name` as data. A real run on any split other than
TRAIN_STOP / VALIDATION is refused until DECISIONS.md records DEC-FINAL-TEST-001 as ACCEPTED (fast_check G15 must also allowlist the entry points).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
SPEC_PATH = "docs/plans/plan_lockbox_evaluation.md"
SPEC_ID = "SPEC-LOCKBOX-EVAL-V1.1"
SPEC_SHA256 = "1fc73876b5478e607e43d586b9b97a52e74b4c33e146a666183da7522b257290"
DEC_ID = "DEC-FINAL-TEST-001"
LOCKED_SILVER_RELEASE = "SREL_20261110_train_v2"
DRY_RUN_SPLITS = frozenset({"TRAIN_STOP", "VALIDATION"})
LABEL_COLUMNS = frozenset({"target", "y_true"})
USS_CAP_GB = 3.5
PARITY_TOL = 1e-6

V5 = "models/challenger_v5/"
E08_SCALERS = V5 + "hetero_gnn/e08_scalers.json"
E08_AUDIT = "reports/experiments/e08_hetero_gnn_audit.json"
VAL_SHIFTS = V5 + "lockbox_val_shifts.json"
VAL_SHIFTS_SHA256 = "84d27552149c4fceb2e8018fef88c5d2c50ac70e5e21f5ec5d6c1bbbedd24470"  # frozen at Step 4, before Phase 5A
# P99 (TRAIN_FIT) levels of the 9 monotone features; SHA-256 from the approved docs/handoffs/cr_v5_sr11_7_clean_candidate.json
SR_AUDIT = "reports/experiments/v5_sr11_7_clean_audit.json"
SR_AUDIT_SHA256 = "85008c2add1eb84ffc04006dea4bc217feb205ba95740a39d3af21ba7aaa606e"
LOCKBOX_TEST_DIR = V5 + "lockbox_test/"
BLIND_METADATA = LOCKBOX_TEST_DIR + "test_blind_metadata.parquet"
TEST_MANIFEST = "reports/lockbox/test_predictions_manifest.json"
FINAL_REPORT = "reports/lockbox/lockbox_final_report"
PREDICTION_COLUMNS = ["case_id", "date_decision", "y_score"]
BLIND_METADATA_COLUMNS = ["case_id", "date_decision", "WEEK_NUM", "k_prev", "k_cba", "regime", "is_no_history_total", "is_no_graph_neighbors"]


def phase5a_prediction_file(stream: str) -> str:
    return LOCKBOX_TEST_DIR + f"predictions_test_{stream}.parquet"

# Every artifact a phase loads. Each SHA-256 equals the approved candidate manifest of its experiment, except the three TabM weight files,
# which no manifest lists and which are pinned here for the first time.
ARTIFACT_PINS: dict[str, str] = {
    V5 + "categorical_vocabulary_v2.json": "03c1387519bcbc9cb7f3ad87412fe5bc4f79ef32bcfdc5480b0f0bed94309fc1",
    V5 + "feature_list.json": "ad865b0d5396b869c3c55d856a64ee9871ede1a04e09f06f26cc621420e6be2d",
    V5 + "model.txt": "58979fd0db31df6e7f84fbbe6cbd9b8a8993393ca9bc75a029c625a65cdcf8bd",
    V5 + "calibrated/calibrator_params.json": "01aa15dc0921980867199b88dafde754b348e0339689138e42f217de42265121",
    V5 + "sr11_7_clean/model.txt": "17d7f360908d06a2b3ad12018c1fc6c223edcc3d4c0255251938c24d7f3b9792",
    V5 + "sr11_7_clean/calibrator_params.json": "26a282644d6081da4356e5d7b35d18a04a7241c8cebbd5885e3eb7e11107d635",
    V5 + "sr11_7_clean/feature_list.json": "6cb5e99d3d20b4a44173244471db1a8640117388b80db152265004ed8038509f",
    V5 + "sequence/sequence_preprocessor_meta.json": "23dae32e6bf72cc072f9cddb5fc9eef1608a9856c3c1305adce905a4ba73a7a1",
    V5 + "sequence/e06_gru_fold0.pt": "f98276b765bac0846160e2858b8f528dc8a73a0535909e295d7b3a08af81b5ae",
    V5 + "sequence/e06_gru_fold1.pt": "4a13f1dfc915071909b53ec8b6e2d646125223907793b290ad609a49aa3377b3",
    V5 + "sequence/e06_gru_fold2.pt": "3e176b8afdc0fd27c8f2cc1dea5a7a34a258ebfe72b197e4652f98b9e15d9154",
    V5 + "sequence/e06_gru_fold3.pt": "3f35e20d4ee2e26435f295c1bda334cd1bbeeac26db2b442530238dc12669a95",
    V5 + "sequence/e06_gru_fold4.pt": "4fe1d088b5cfa1abfd1c733d2ab2e32d622ebf6fc4f448635f62272aca0904e5",
    V5 + "hetero_gnn/sequence_preprocessor_meta_e08.json": "23dae32e6bf72cc072f9cddb5fc9eef1608a9856c3c1305adce905a4ba73a7a1",
    V5 + "hetero_gnn/e08_sup_fold0.pt": "9bdc0e0cca02039d73b1bc659f2bd5dc5fa083aa941194f6fb87bb41a015c0db",
    V5 + "hetero_gnn/e08_sup_fold1.pt": "5a9f8580a6bb9721fe9708a498fea4010bb7202d91c5e33040ad76f2338398e6",
    V5 + "hetero_gnn/e08_sup_fold2.pt": "f2b7dd350935ee8b6ea20e7568e422fed69fd13feeab55ad47a75799a9745f1b",
    V5 + "hetero_gnn/e08_sup_fold3.pt": "3923c7cf5c042ab5c1837b7d612d1b649b30bdc37f4425a0766e1725356c7e39",
    V5 + "hetero_gnn/e08_sup_fold4.pt": "801748c6d190be2c8277a32fb8cabdda756e6e182926fbe4c525945a972397f5",
    V5 + "hetero_gnn/selected_e08_model.json": "6d026d1a68bbdf4c60ec14905160254c1c8fbec84650d23c1d626c6ecfed9f7f",
    V5 + "hetero_gnn/model_lgbm_p2_e08_full.txt": "788e99eb1fd0f25607d781831b3720dfe3bfd320b34c229ea417e67ac5a91467",
    V5 + "depth2/model_lgbm_p2_seq.txt": "cba8e8b2bd00869dfffc936fa15164285f5e82984017e7a745dc856e381525b9",
    V5 + "depth2/selected_p2_model.json": "0ba8f9f96cfb1ee5bcf58473d736d4c3a61185a370f187ecc91013769218848d",
    V5 + "e10_routing/model_lgbm_e10_no_emb.txt": "137b5a8ec2245e210e7171e4aaa854398e4b52f7e9008faddff8beef1334d7a0",
    V5 + "e10_routing/selected_e10_model.json": "8f9b711f6fc285f3e56cccbe28b3f656ac8fcd8e3e8eb1f71a83c117d2848cb4",
    V5 + "e10_routing/gated_lr_e10.json": "a5b1e71b7927f3d76a9b592ea6714f12de461e56ea4c905c492d11ff54d820de",
    V5 + "tabm/preprocessor_meta.json": "4b395360d6d39c639e79e5e78a3b35fd371220ed7f6a76d7770055937f489c52",
    V5 + "tabm/preprocessor_arrays.npz": "8ba5dec403701022eb8e4bdc1e1634d548d168f21403e7c3f6e8fa185aafd520",
    V5 + "tabm/selected_variant.json": "7c98cc9d47e6f300ec66f5f0d6de33e21ffc29e73c71cc80185ea6befe27e70a",
    V5 + "tabm/tabm_model_tabm_mini_ple_seed42.pt": "6c420016e0caa9da6fef3f9bd5e900b9c18fffe1fe29bddd0f148eebab574c97",
    V5 + "tabm/tabm_model_tabm_mini_ple_seed43.pt": "81909d24656cf6003724f567e16cbf7838aac79de6b8f9b8899ac3727b7841fe",
    V5 + "tabm/tabm_model_tabm_mini_ple_seed44.pt": "ce20972e1db68a032c3b80e3604344c707945aa7384f60df4ed2c155f6668ab6",
    E08_AUDIT: "7aa224f8c3dcf1d833d70e3d6dbf46e15b995ce90591c1b03fac131b25db219d",
    E08_SCALERS: "00bb21addc2f0b30229a4cdb8c48839689961ea116b79b2f7134d626065ef968",  # L6: extracted once from E08_AUDIT phase2
}

# The 6 prediction streams of the Lockbox (SPEC section 2) and their Dry-Run references: (file, column, apply the V5 Platt map first).
STREAMS: tuple[str, ...] = ("v5_clean_platt", "v5_sr11_7_clean_platt", "p2_e09_ens_p2_tabm", "e08_ens_p2_gnn_tabm", "e10_ens_e10_static",
                            "e10_ens_e10_gated_lr")
REFERENCES: dict[str, dict[str, tuple[str, str, bool]]] = {
    "v5_clean_platt": {"VALIDATION": (V5 + "calibrated/predictions_validation_calibrated.parquet", "y_prob_platt", False),
                       "TRAIN_STOP": (V5 + "predictions_train_stop_clean_3way.parquet", "y_score", True)},
    "v5_sr11_7_clean_platt": {sp: (V5 + f"sr11_7_clean/predictions_{sp.lower()}.parquet", "calibrated_pd", False) for sp in DRY_RUN_SPLITS},
    "p2_e09_ens_p2_tabm": {sp: (V5 + f"depth2/predictions_{sp.lower()}_ens_p2_tabm.parquet", "y_score", False) for sp in DRY_RUN_SPLITS},
    "e08_ens_p2_gnn_tabm": {sp: (V5 + f"hetero_gnn/predictions_{sp.lower()}_ens_p2_gnn_tabm.parquet", "y_score", False) for sp in DRY_RUN_SPLITS},
    "e10_ens_e10_static": {sp: (V5 + f"e10_routing/predictions_{sp.lower()}_ens_e10_static.parquet", "y_score", False) for sp in DRY_RUN_SPLITS},
    "e10_ens_e10_gated_lr": {sp: (V5 + f"e10_routing/predictions_{sp.lower()}_ens_e10_gated_lr.parquet", "y_score", False) for sp in DRY_RUN_SPLITS},
}


class LockboxPerimeterError(PermissionError):
    """A split, a path or a column would cross the Lockbox perimeter."""


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pins(pins: dict[str, str], root: Path = REPO_ROOT) -> None:
    """Fail closed on the first missing file or SHA-256 mismatch."""
    for rel, expected in pins.items():
        path = Path(root) / rel
        if not path.is_file():
            raise FileNotFoundError(f"pinned Lockbox artifact missing: {rel}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"{rel}: SHA-256 {actual} != pinned {expected}")


def normalize_split(split_name: str) -> str:
    norm = str(split_name).strip().upper()
    if not re.fullmatch(r"[A-Z0-9_]+", norm):
        raise LockboxPerimeterError(f"invalid split name {split_name!r}")
    return norm


def real_data_root(repo_root: Path = REPO_ROOT) -> Path:
    """The data root of the locked Silver release (the folder that holds 06_metadata), from DATA_LOCK.json."""
    lock = json.loads((Path(repo_root) / "DATA_LOCK.json").read_text(encoding="utf-8"))
    manifest = (Path(repo_root) / lock["silver"]["manifest_path"]).resolve()
    return next(p.parent for p in manifest.parents if p.name == "06_metadata")


def decision_status(decision_id: str = DEC_ID, decisions_path: Path | None = None) -> str:
    """`Status:` word of one DECISIONS.md entry (e.g. PROPOSED / ACCEPTED); fail closed when the entry is missing."""
    text = (decisions_path or REPO_ROOT / "DECISIONS.md").read_text(encoding="utf-8")
    m = re.search(rf"^## {re.escape(decision_id)}\b(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    if not m:
        raise LockboxPerimeterError(f"{decision_id} is not recorded in DECISIONS.md")
    status = re.search(r"^- Status:\s*([A-Z_]+)", m.group(1), flags=re.M)
    if not status:
        raise LockboxPerimeterError(f"{decision_id} has no Status line")
    return status.group(1)


def authorize_split(split_name: str, silver_release_id: str, data_root: Path | str, decisions_path: Path | None = None) -> str:
    """TRAIN_STOP / VALIDATION are always allowed. Any other split on the real data (locked release or real data root) needs DEC ACCEPTED.

    Synthetic fixtures (another release id under another data root) may exercise the same code path; that is how the Phase 5A
    branch is smoke-tested before a single real quarantined row is read.
    """
    split = normalize_split(split_name)
    if split in DRY_RUN_SPLITS:
        return split
    real = silver_release_id == LOCKED_SILVER_RELEASE or Path(data_root).resolve() == real_data_root().resolve()
    if real and decision_status(DEC_ID, decisions_path) != "ACCEPTED":
        raise LockboxPerimeterError(f"{DEC_ID} is not ACCEPTED: scoring split {split} on the real data is refused (Step 3 = Dry-Run only)")
    return split


def assert_blind(obj: pd.DataFrame | Iterable[str], where: str) -> None:
    """M5: no label column may exist in any Phase 5A frame or file."""
    cols = set(obj.columns) if isinstance(obj, pd.DataFrame) else set(obj)
    leaked = LABEL_COLUMNS & cols
    if leaked:
        raise LockboxPerimeterError(f"label column(s) {sorted(leaked)} in {where} (blind scoring)")


def extract_e08_scalers(audit_path: Path | str = REPO_ROOT / E08_AUDIT) -> dict[str, Any]:
    """L6: the cba (10-d) and case (8-d) scalers that E08 fitted on TRAIN_FIT, copied verbatim from the locked audit (phase2)."""
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    cba, case = audit["phase2"]["cba_scaler"], audit["phase2"]["case_scaler"]
    if not (len(cba["mean"]) == len(cba["std"]) == 10 and len(case["mean"]) == len(case["std"]) == 8):
        raise ValueError("E08 audit scalers do not have the 10 (cba) / 8 (case) dimensions")
    return {"source": E08_AUDIT, "source_sha256": sha256_file(audit_path), "fit_split": "TRAIN_FIT",
            "cba_scaler": {"mean": cba["mean"], "std": cba["std"]}, "case_scaler": {"mean": case["mean"], "std": case["std"]}}


def load_e08_scalers(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """The locked scaler artifact; it must still equal a fresh extraction from the pinned audit."""
    path = Path(repo_root) / E08_SCALERS
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored != extract_e08_scalers(Path(repo_root) / E08_AUDIT):
        raise ValueError(f"{E08_SCALERS} differs from the scalers recorded in {E08_AUDIT}")
    return stored
