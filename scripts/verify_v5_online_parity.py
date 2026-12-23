"""G1.5: online/offline parity of Challenger V5 on a stratified VALIDATION sample (gate: max_abs_diff <= 1e-6).

Online path = the serving code: `DualModelEngine._row_to_matrix` + `cast_v5_numeric` + `lgb.Booster(model_str=...)`.
Offline reference = `y_score` of predictions_validation_clean_3way.parquet (and, for synthetic unseen-category rows,
the DataFrame/pandas-categorical path of the same booster).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from credit_risk.api.service import DualModelEngine  # noqa: E402
from credit_risk.models.dataset import get_feature_metadata, load_gold_split  # noqa: E402
from credit_risk.models.matrix_builder import cast_v5_numeric  # noqa: E402

TOLERANCE = 1e-6
V5_DIR = REPO_ROOT / "models" / "challenger_v5"


def online_scores(raw: pd.DataFrame, predictors: list[str], vocab: dict[str, list[str]], booster: lgb.Booster) -> np.ndarray:
    """Serving path, one row at a time: float32 cast -> _row_to_matrix -> Booster.predict."""
    meta = get_feature_metadata(wave=4)
    cast = cast_v5_numeric(raw, meta.numeric_columns)
    engine = DualModelEngine.__new__(DualModelEngine)  # _row_to_matrix uses no engine state
    return np.array([
        float(booster.predict(engine._row_to_matrix(cast.iloc[i], predictors, vocab))[0]) for i in range(len(cast))
    ])


def main() -> int:
    lock = json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))
    release_dir = (REPO_ROOT / lock["gold_rev1"]["manifest_path"]).resolve().parent
    booster = lgb.Booster(model_str=(V5_DIR / "model.txt").read_text(encoding="utf-8"))
    predictors = json.loads((V5_DIR / "feature_list.json").read_text(encoding="utf-8"))
    vocab = json.loads((V5_DIR / "categorical_vocabulary_v2.json").read_text(encoding="utf-8"))

    x, _, case_ids, _ = load_gold_split("validation", release_dir=release_dir)
    preds = pd.read_parquet(V5_DIR / "predictions_validation_clean_3way.parquet").set_index("case_id")["y_score"]
    meta = get_feature_metadata(wave=4)

    rng = np.random.default_rng(42)
    null_counts = x.isna().sum(axis=1).to_numpy()
    idx_null = np.argsort(-null_counts)[:100]  # most NULL-heavy rows
    idx_marital = np.flatnonzero(x["marital_status"].notna().to_numpy())
    idx_marital = rng.choice(idx_marital, size=min(150, len(idx_marital)), replace=False)  # revived marital_status
    idx_rand = rng.choice(len(x), size=250, replace=False)
    idx = np.unique(np.concatenate([idx_null, idx_marital, idx_rand]))
    sample = x.iloc[idx].reset_index(drop=True)
    sample_ids = case_ids.iloc[idx].to_numpy()

    online = online_scores(sample, predictors, vocab, booster)
    offline = preds.loc[sample_ids].to_numpy()
    diff_real = float(np.max(np.abs(online - offline)))

    # Synthetic unseen categories: the offline reference is the DataFrame path (unseen -> NaN) of the same booster.
    synth = sample.head(60).copy()
    for col in meta.categorical_columns:
        synth.loc[synth.index[::3], col] = "UNSEEN_LEVEL_X"
    online_u = online_scores(synth, predictors, vocab, booster)
    df_off = cast_v5_numeric(synth, meta.numeric_columns)
    for col in meta.categorical_columns:
        df_off[col] = df_off[col].astype(object).where(df_off[col].isin(vocab[col])).astype(
            pd.CategoricalDtype(categories=vocab[col], ordered=False))
    for col in meta.boolean_columns:
        df_off[col] = df_off[col].astype(bool)
    offline_u = booster.predict(df_off[predictors])
    diff_unseen = float(np.max(np.abs(online_u - offline_u)))

    max_abs_diff = max(diff_real, diff_unseen)
    print(f"real rows: {len(sample)} (NULL-heavy {len(idx_null)}, marital_status non-null {len(idx_marital)}, random 250 "
          f"- overlaps merged) max_abs_diff={diff_real:.3e}")
    print(f"synthetic unseen-category rows: {len(synth)} max_abs_diff={diff_unseen:.3e}")
    print(f"max_abs_diff = {max_abs_diff:.3e} (gate <= {TOLERANCE:.0e}: {'PASS' if max_abs_diff <= TOLERANCE else 'FAIL'})")
    return 0 if max_abs_diff <= TOLERANCE else 1


if __name__ == "__main__":
    raise SystemExit(main())
