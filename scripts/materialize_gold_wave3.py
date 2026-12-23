"""Materialize composite Gold Wave 3 release (GREL_20261112_foundation_w3)."""

import time
from credit_risk.gold.storage import GoldStorageResolver
from credit_risk.silver.storage import SilverStorageResolver
from credit_risk.gold.feature_wave3 import publish_gold_wave3_release


def main() -> None:
    print("Starting Gold Wave 3 publication...")
    t0 = time.time()
    from pathlib import Path
    data_root = (Path.cwd().parent / "credit-risk-data").resolve()
    print(f"Data root: {data_root}")
    gres = GoldStorageResolver(data_root=data_root)
    sres = SilverStorageResolver(base_dir=data_root)

    manifest = publish_gold_wave3_release(
        gold_release_id="GREL_20261112_foundation_w3",
        silver_release_id="SREL_20261110_train_v2",
        base_wave2_release_id="GREL_20261112_foundation_w2",
        gold_resolver=gres,
        silver_resolver=sres,
    )
    t1 = time.time()
    print(f"Gold Wave 3 materialized in {t1 - t0:.2f}s!")
    print(f"Release ID: {manifest['gold_release_id']}")
    print(f"Feature groups: {manifest['feature_groups']}")
    print(f"Total artifacts in manifest: {len(manifest['artifacts'])}")


if __name__ == "__main__":
    main()
