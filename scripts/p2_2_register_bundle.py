"""P2.2 Runner: Register verified `ModelBundle` into isolated P2 MLflow store (`05_artifacts/mlflow_p2`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from credit_risk.mlops.bundle import load_model_bundle
from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.tracker import CreditRiskTracker

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_DIR = ROOT / "models/bundles/lgbm_106_comp106_v1"
DEFAULT_P2_MLFLOW_DIR = ROOT / "05_artifacts/mlflow_p2"
SUITE_RESULTS = ROOT / "reports/experiments/pit1_completion_suite/results.json"
OUT_REPORT = ROOT / "reports/benchmarks/phase2/p2_2_registry.json"


def register_p2_bundle_in_store(
    *,
    bundle_dir: Path,
    mlflow_dir: Path,
    model_name: str = "CreditRiskPIT1Comp106",
    alias: str = "Candidate",
    experiment_name: str = "credit_risk_fti_p2",
) -> dict[str, str]:
    bundle = load_model_bundle(bundle_dir)
    resolved_mlflow = mlflow_dir.resolve()
    protected = (ROOT / "05_artifacts" / "mlflow", ROOT / "mlflow.db", ROOT / "mlruns")
    for p in protected:
        p_res = p.resolve()
        if resolved_mlflow.is_relative_to(p_res) or p_res.is_relative_to(resolved_mlflow):
            raise RuntimeError(
                f"Refusing to write P2 registry inside or overlapping protected historical MLflow path '{p}': {mlflow_dir}"
            )

    cfg = MLflowConfig(
        repo_root=ROOT,
        sqlite_db_path=mlflow_dir / "mlflow.db",
        artifact_root=mlflow_dir / "artifacts",
        default_experiment_name=experiment_name,
    )
    tracker = CreditRiskTracker(cfg)

    meta = bundle.metadata
    prep = bundle.preprocessing
    with tracker.start_run(
        run_name=f"import_{meta.get('source_model_name', 'lgbm_106')}_{prep.get('profile_name', 'comp_106')}",
        gold_release_id=str(prep.get("cohort_release_id", "FREL_20261229_p1_3")),
        split_name="TRAIN_FIT",
        tags={
            "training_mode": str(meta.get("training_mode", "import_existing")),
            "profile_name": str(prep.get("profile_name", "comp_106")),
            "cache_key": str(prep.get("cache_key", "")),
            "bundle_manifest_sha256": bundle.manifest_sha256,
            "pit_policy_hash": str(prep.get("pit_policy_hash", "")),
            "source_lock_sha256": str(prep.get("source_lock_sha256", "")),
            "promotion": "NONE",
            "serving_bound": "false",
            "test_rows": "0",
        },
        experiment_name=experiment_name,
    ) as run:
        tracker.log_params(
            {
                "n_features": len(bundle.feature_order),
                "n_categorical": len(bundle.vocabulary),
                "calibration_method": bundle.calibrator.method if bundle.calibrator else "none",
                "platt_A": bundle.calibrator.params.get("A") if bundle.calibrator else None,
                "platt_B": bundle.calibrator.params.get("B") if bundle.calibrator else None,
            }
        )
        if SUITE_RESULTS.is_file():
            suite = json.loads(SUITE_RESULTS.read_text(encoding="utf-8"))
            lgbm_metrics = next((m for m in suite.get("metrics", []) if m.get("model") == "lgbm_106"), None)
            if lgbm_metrics:
                tracker.log_metrics(
                    {
                        "val_roc_auc": lgbm_metrics["val_roc_auc"],
                        "val_pr_auc": lgbm_metrics["val_pr_auc"],
                        "val_log_loss": lgbm_metrics["val_log_loss"],
                        "val_brier": lgbm_metrics["val_brier"],
                        "val_ece10": lgbm_metrics["val_ece10"],
                    }
                )
        tracker.log_model_bundle(bundle_dir, artifact_path="model_bundle")
        mv = tracker.register_model_bundle(
            run_id=run.info.run_id,
            model_name=model_name,
            alias=alias,
            artifact_path="model_bundle",
            description="Imported DEC-EXP-023 lgbm_106 ModelBundle bound to FREL_20261229_p1_3/comp_106 (promotion=NONE).",
            tags={
                "bundle_manifest_sha256": bundle.manifest_sha256,
                "cohort_release_id": str(prep.get("cohort_release_id", "")),
                "promotion": "NONE",
            },
        )

    # Round-trip load verification from Registry alias
    reloaded = tracker.load_registered_bundle(model_name=model_name, alias=alias)
    if reloaded.manifest_sha256 != bundle.manifest_sha256:
        raise RuntimeError("Reloaded registered bundle manifest SHA-256 mismatch")

    return {
        "mlflow_store": str(mlflow_dir),
        "tracking_uri": cfg.tracking_uri,
        "experiment_name": experiment_name,
        "run_id": str(run.info.run_id),
        "model_name": model_name,
        "model_version": str(mv.version),
        "alias": alias,
        "bundle_manifest_sha256": bundle.manifest_sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--mlflow-dir", type=Path, default=DEFAULT_P2_MLFLOW_DIR)
    args = parser.parse_args()

    res = register_p2_bundle_in_store(bundle_dir=args.bundle_dir, mlflow_dir=args.mlflow_dir)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"P2.2 complete: {res['model_name']}@{res['alias']} v{res['model_version']} in {res['mlflow_store']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
