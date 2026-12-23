"""Generate candidate manifest for Challenger V4 training and benchmark snapshot."""

import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    file_keys = [
        "docs/spec_gold_feature_wave4.md",
        "src/credit_risk/gold/feature_wave4.py",
        "src/credit_risk/models/__init__.py",
        "src/credit_risk/models/dataset.py",
        "src/credit_risk/models/train_challenger.py",
        "src/credit_risk/models/benchmark.py",
        "src/credit_risk/models/tuner.py",
        "src/credit_risk/models/cli.py",
        "tests/unit/test_challenger_training.py",
        "reports/tuning/hyperparameter_tuning_results.json",
        "reports/benchmarks/challenger_v2_vs_champion_a_audit.md",
        "reports/benchmarks/challenger_v2_vs_champion_a_audit.json",
        "models/challenger_v2/feature_list.json",
        "models/challenger_v2/training_config_clean_3way.json",
        "models/challenger_v2/training_config_sample_parity.json",
        "models/challenger_v2/metrics_clean_3way.json",
        "models/challenger_v2/metrics_sample_parity.json",
        "models/challenger_v2/model.txt",
        "models/challenger_v2/model_clean_3way.txt",
        "models/challenger_v2/model_sample_parity.txt",
        "models/challenger_v2/predictions_validation_clean_3way.parquet",
        "models/challenger_v2/predictions_validation_sample_parity.parquet",
        "05_artifacts/mlflow/mlflow.db",
        "docs/audits/challenger_v4_training_20261112/pytest.log",
        "docs/audits/challenger_v4_training_20261112/pytest.xml",
        "docs/audits/challenger_v4_training_20261112/pytest_exit_code.txt",
    ]

    manifest: dict[str, dict[str, str | int]] = {}
    combined_hash = hashlib.sha256()

    for rel_path in sorted(file_keys):
        p = root / rel_path
        if not p.exists():
            raise FileNotFoundError(f"Missing file for candidate manifest: {p}")
        h = sha256_file(p)
        size = p.stat().st_size
        manifest[rel_path] = {"sha256": h, "bytes": size}
        combined_hash.update(f"{rel_path}:{h}\n".encode("utf-8"))

    candidate_digest = combined_hash.hexdigest()
    out_dir = root / "docs/audits/challenger_v4_training_20261112"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_payload = {
        "candidate_id": "CHALLENGER-V4-TUNING-TRAINING-BENCHMARK-WAVE4",
        "candidate_digest": candidate_digest,
        "n_files": len(manifest),
        "files": manifest,
    }

    manifest_path = out_dir / "candidate_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, indent=2)

    print(f"Candidate manifest generated successfully!")
    print(f"Files count: {len(manifest)}")
    print(f"Candidate digest: {candidate_digest}")
    print(f"Saved to: {manifest_path}")


if __name__ == "__main__":
    main()
