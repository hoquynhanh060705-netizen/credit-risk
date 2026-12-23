"""Materialize composite Gold Wave 4 release (GREL_20261112_foundation_w4)."""

from pathlib import Path
import time
from credit_risk.gold.storage import GoldStorageResolver
from credit_risk.silver.storage import SilverStorageResolver
from credit_risk.gold.feature_wave4 import publish_gold_wave4_release


def main() -> None:
    print("Starting Gold Wave 4 publication...")
    t0 = time.time()
    data_root = (Path.cwd().parent / "credit-risk-data").resolve()
    print(f"Data root: {data_root}")
    gres = GoldStorageResolver(data_root=data_root)
    sres = SilverStorageResolver(base_dir=data_root)

    manifest = publish_gold_wave4_release(
        gold_release_id="GREL_20261112_foundation_w4",
        silver_release_id="SREL_20261110_train_v2",
        base_wave3_release_id="GREL_20261112_foundation_w3",
        gold_resolver=gres,
        silver_resolver=sres,
    )
    t1 = time.time()
    print(f"Gold Wave 4 materialized in {t1 - t0:.2f}s!")
    print(f"Release ID: {manifest['gold_release_id']}")
    print(f"Feature groups: {manifest['feature_groups']}")
    print(f"Total artifacts in manifest: {len(manifest['artifacts'])}")


if __name__ == "__main__":
    main()
