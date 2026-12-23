import json
from pathlib import Path

from credit_risk.gold import feature_contract as fc
from scripts.experiments.run_pit1_completion_experiments import define_feature_sets


def test_define_feature_sets_nesting_and_counts():
    cols124 = [
        c.name
        for c in fc.CONTRACT
        if c.name in fc.PHYSICAL_COLUMNS
        and c.name not in ("housing_type", "ratio_annuity_to_monthly_income")
    ]
    fsets = define_feature_sets(cols124)
    assert len(fsets["Clean38"]) == 38
    assert len(fsets["Comp106"]) == 106
    assert len(fsets["Comp124"]) == 124
    assert set(fsets["Clean38"]) < set(fsets["Comp106"]) < set(fsets["Comp124"])
    assert not (set(fsets["Comp106"]) & fc.UNRESOLVED18)
    assert not (set(fsets["Comp124"]) & fc.CONFIRMED4)
    assert not (set(fsets["Comp124"]) & fc.TAX5)


def test_completion_manifest_matches_feature_sets():
    mpath = Path("data/processed/gold_pit1_completion/matrix/matrix_manifest.json")
    if not mpath.is_file():
        return
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    fsets = define_feature_sets(manifest["columns"])
    assert len(fsets["Comp106"]) == 106
