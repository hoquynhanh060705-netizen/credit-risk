"""Focused checks for the metadata-only catalog builder."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from credit_risk.metadata.catalog import (
    _d01_declared_columns, _find_raw, _verified_membership_source, _write,
    build_catalog, validate_catalog, validate_profile_contracts,
)
from credit_risk.silver.contracts import get_all_table_contracts


def test_small_fixture_integrity_and_unmapped_issue() -> None:
    entities = [{"entity_id": "table:a"}]
    fields = [{"field_id": "raw:a.x"}]
    features = [{"feature_id": "gold:f", "lineage_status": "CODE_GROUNDED"}]
    edges = [{"feature_id": "gold:f", "source_id": "raw:a.x"}]
    validate_catalog(entities, fields, features, edges, [], (1, 1, 1))
    with pytest.raises(ValueError, match="unknown source"):
        validate_catalog(entities, fields, features, [{"feature_id": "gold:f", "source_id": "raw:a.z"}], [], (1, 1, 1))
    features[0]["lineage_status"] = "UNMAPPED"
    with pytest.raises(ValueError, match="no issue"):
        validate_catalog(entities, fields, features, [], [], (1, 1, 1))
    validate_catalog(entities, fields, features, [], [{"subject_id": "gold:f"}], (1, 1, 1))


def test_small_fixture_parquet_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    rows = [{"id": "b", "meaning": "Không có bản ghi"}, {"id": "a", "meaning": "NULL khác 0"}]
    _write(first, rows, ("id", "meaning"), "id")
    _write(second, list(reversed(rows)), ("id", "meaning"), "id")
    assert first.read_bytes() == second.read_bytes()
    assert pq.read_table(first).to_pylist()[0]["id"] == "a"
    assert _d01_declared_columns('D01_NUMERIC_COLUMNS: tuple[str, ...] = ("x", "y")') == {"x", "y"}
    assert _find_raw("AVG(x) AS f", ("a",), {"a": {"x", "y"}}) == {("a", "x")}


def test_contract_drift_and_membership_code_mutation() -> None:
    contract = get_all_table_contracts()["base"]
    profile = {"base": {"depth": contract.depth, "required_keys": list(contract.required_keys),
                        "columns": {name: {"BIGINT": "int64", "DOUBLE": "double", "VARCHAR": "string", "BOOLEAN": "bool"}[dtype]
                                    for name, dtype in contract.schema.items()}}}
    validate_profile_contracts(profile, {"base": contract})
    profile["base"]["columns"]["case_id"] = "string"
    with pytest.raises(ValueError, match="drift"):
        validate_profile_contracts(profile, {"base": contract})
    code_root = Path(__file__).resolve().parents[3]
    code = (code_root / "src/credit_risk/gold/feature_wave4.py").read_text(encoding="utf-8")
    expr = "CASE WHEN t.case_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_tax_records"
    assert _verified_membership_source("has_tax_records", "d08_cashflow_liquidity", code, expr) == "tax_registry_c_1"
    assert not _verified_membership_source("has_tax_records", "d08_cashflow_liquidity", code.replace("LEFT OUTER JOIN tax_agg t ON", "INNER JOIN tax_agg t ON"), expr)


def test_pinned_catalog_repeat_build_without_payload_scan(tmp_path: Path) -> None:
    code_root = Path(__file__).resolve().parents[3]
    data_root = code_root.parent / "credit-risk-data"
    standalone = tmp_path / "standalone"
    needed = ["configs/business_source_registry.json",
              "docs/gold_layer_preparation_spec.md",
              "reports/data_dictionary_audit_20261009T002947+0700/raw_data_dictionary.csv",
              "reports/business_domain_research/_shared/DOMAIN_REGISTRY.csv",
              "src/credit_risk/gold/aggregator.py",
              *(f"src/credit_risk/gold/feature_wave{n}.py" for n in (1, 2, 3, 4))]
    for relative in needed:
        target = standalone / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(code_root / relative, target)
    assert not (standalone.parent / "credit_risk_data_foundation_erd_updated").exists()
    args = dict(code_root=standalone, data_root=data_root,
                silver_release_id="SREL_20261110_train_v2",
                gold_release_id="GREL_20261112_foundation_w4")
    first, second = tmp_path / "first", tmp_path / "second"
    assert build_catalog(**args, output_root=first)["gold_features"] == 134
    assert build_catalog(**args, output_root=second)["raw_fields"] == 503
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()
    report = json.loads((first / "coverage.json").read_text(encoding="utf-8"))
    assert not report["gold_unmapped"]
    assert report["counts"]["reference_codebook"] == 0
    features = {row["feature_name"]: row for row in pq.read_table(first / "gold_features.parquet").to_pylist()}
    assert features["debt_service_ratio"]["semantic_status"] == "NEEDS_BUSINESS_EVIDENCE"
    assert features["ratio_total_debt_to_annual_income"]["pit_status"] == "PRODUCTION_PIT_NOT_VERIFIED"
    edges = pq.read_table(first / "feature_lineage.parquet").to_pylist()
    raw = {row["field_id"]: row for row in pq.read_table(first / "raw_fields.parquet").to_pylist()}
    assert raw["raw:static_0.case_id"]["description_en"]
    assert raw["raw:static_0.case_id"]["description_kind"] == "KAGGLE_PAGE_PARAPHRASE"
    assert raw["raw:static_0.case_id"]["semantic_status"] != "NO_DESCRIPTION"
    assert any(edge["feature_id"] == "gold:has_tax_records" and edge["source_id"] == "table:tax_registry_c_1" for edge in edges)
    assert any(edge["feature_id"] == "gold:ratio_total_debt_to_annual_income" and edge["source_id"] == "raw:person_1.mainoccupationinc_384A" for edge in edges)
    for issue in pq.read_table(first / "open_issues.parquet").to_pylist():
        for reference in issue["evidence_ref"].split("|"):
            if reference.startswith("https://"):
                continue
            local = reference.split(":", 1)[0] if reference.startswith("src/") else reference
            assert (standalone / local).is_file() or (data_root / local).is_file(), issue
    wave4 = standalone / "src/credit_risk/gold/feature_wave4.py"
    wave4.write_text(wave4.read_text(encoding="utf-8").replace("LEFT OUTER JOIN tax_agg t ON", "INNER JOIN tax_agg t ON"), encoding="utf-8")
    mutated = tmp_path / "mutated"
    build_catalog(**args, output_root=mutated)
    changed = {row["feature_name"]: row for row in pq.read_table(mutated / "gold_features.parquet").to_pylist()}
    assert changed["has_tax_records"]["lineage_status"] == "UNMAPPED"
    assert any(row["subject_id"] == "gold:has_tax_records" for row in pq.read_table(mutated / "open_issues.parquet").to_pylist())
