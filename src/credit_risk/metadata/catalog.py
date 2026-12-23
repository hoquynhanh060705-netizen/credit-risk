"""Build evidence-scoped business catalogs without reading record payloads."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from credit_risk.silver.contracts import get_all_table_contracts


KAGGLE_DATA = "https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/data"
REVIEW = "PENDING_INDEPENDENT_REVIEW"
PIT = "PRODUCTION_PIT_NOT_VERIFIED"
SPECIAL = {
    "case_id": ("Credit case identifier used to join related tables.", "Mã hồ sơ tín dụng để nối bảng; không phải mã khách hàng xuyên thời gian.", "IDENTIFIER"),
    "date_decision": ("Date of the loan approval decision.", "Ngày quyết định khoản vay; mốc T0, không chứng minh mọi nguồn đã sẵn có tại T0.", "TIME_ANCHOR"),
    "WEEK_NUM": ("Week index used for aggregation and temporal evaluation.", "Tuần dùng cho tổng hợp và đánh giá độ ổn định.", "COHORT"),
    "MONTH": ("Month index used for aggregation.", "Tháng dùng cho tổng hợp.", "COHORT"),
    "target": ("Default outcome for a credit case, determined after an unspecified period.", "Nhãn vỡ nợ của hồ sơ, xác định sau một khoảng thời gian chưa nêu cụ thể; cấm làm predictor.", "OUTCOME"),
    "num_group1": ("First historical-record index for depth one and two tables.", "Chỉ số bản ghi lịch sử cấp 1; không chứng minh thứ tự thời gian.", "GROUP_INDEX"),
    "num_group2": ("Second historical-record index for depth two tables.", "Chỉ số bản ghi lịch sử cấp 2; không chứng minh thứ tự thời gian.", "GROUP_INDEX"),
}
GROUP_SOURCES = {
    "d01_applprev": ("applprev_1",),
    "d02_bureau_summary": ("static_0", "static_cb_0"),
    "d03_profile": ("base", "person_1", "static_0"),
    "d04_bureau_b": ("credit_bureau_b_1",),
    "d05_bureau_a": ("credit_bureau_a_1",),
    "d06_person": ("person_1",),
    "d07_static_app": ("static_0",),
    "d08_cashflow_liquidity": ("debitcard_1", "deposit_1", "tax_registry_c_1"),
    "d09_financial_ratios": (),
}
MEMBERSHIP_BINDINGS = {
    # feature: source table, SQL alias, source view, joined relation
    "has_d02_bureau_records": ("static_cb_0", "cb", "view_scb", "{view_scb} cb"),
    "has_d03_person_records": ("person_1", "p", "view_p1", ") p"),
    "has_debitcard": ("debitcard_1", "b", "view_deb", "deb_agg b"),
    "debitcard_record_count": ("debitcard_1", "b", "view_deb", "deb_agg b"),
    "has_deposit": ("deposit_1", "p", "view_dep", "dep_agg p"),
    "deposit_record_count": ("deposit_1", "p", "view_dep", "dep_agg p"),
    "has_tax_records": ("tax_registry_c_1", "t", "view_tax", "tax_agg t"),
    "tax_record_count": ("tax_registry_c_1", "t", "view_tax", "tax_agg t"),
}
SOURCE_FUNCTION = {
    "d02_bureau_summary": "build_d02_bureau_summary_table",
    "d03_profile": "build_d03_profile_table",
    "d08_cashflow_liquidity": "build_d08_cashflow_liquidity_table",
}
CODE_FILES = {
    "d01_applprev": "src/credit_risk/gold/feature_wave1.py",
    "d02_bureau_summary": "src/credit_risk/gold/feature_wave2.py",
    "d03_profile": "src/credit_risk/gold/feature_wave2.py",
    "d04_bureau_b": "src/credit_risk/gold/feature_wave3.py",
    "d05_bureau_a": "src/credit_risk/gold/feature_wave3.py",
    "d06_person": "src/credit_risk/gold/feature_wave3.py",
    "d07_static_app": "src/credit_risk/gold/feature_wave3.py",
    "d08_cashflow_liquidity": "src/credit_risk/gold/feature_wave4.py",
    "d09_financial_ratios": "src/credit_risk/gold/feature_wave4.py",
}
DOMAIN_NAMES = {
    "D01": "Delinquency & Repayment", "D02": "Repayment Capacity & Affordability",
    "D03": "Existing Debt Exposure & Leverage", "D04": "Credit History Depth",
    "D05": "Previous Application Behavior", "D06": "Credit Seeking & Inquiries",
    "D07": "Employment & Income Stability", "D08": "Applicant & Household Profile",
}
AUDIT_GROUP = {
    "base": "base", "static": "static_0", "static_cb": "static_cb_0",
    "applprev": "applprev_1", "person": "person_1",
    "bureau_a": "credit_bureau_a_1", "bureau_b": "credit_bureau_b_1",
    "bureau_a_depth2": "credit_bureau_a_2",
}


def _json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...], sort_key: str) -> None:
    if rows:
        keys = [row[sort_key] for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate {sort_key} in {path.name}")
    schema = pa.schema([pa.field(col, pa.string()) for col in columns])
    ordered = sorted(rows, key=lambda row: row[sort_key])
    table = pa.Table.from_pylist([{col: str(row.get(col, "")) for col in columns} for row in ordered], schema=schema)
    pq.write_table(table, path, compression="zstd", use_dictionary=False)


def _code_line(code: str, feature: str) -> tuple[int, str]:
    pattern = re.compile(r"\bAS\s+" + re.escape(feature) + r"\b", re.IGNORECASE)
    for number, line in enumerate(code.splitlines(), 1):
        if pattern.search(line):
            return number, line.strip().rstrip(",")
    return 0, ""


def _find_raw(expression: str, allowed: tuple[str, ...], columns_by_table: dict[str, set[str]]) -> set[tuple[str, str]]:
    found = set()
    for table in allowed:
        for field in columns_by_table[table] - {"case_id"}:
            if re.search(r"(?<![A-Za-z0-9_])" + re.escape(field) + r"(?![A-Za-z0-9_])", expression):
                found.add((table, field))
    return found


def _d01_declared_columns(code: str) -> set[str]:
    match = re.search(r"D01_NUMERIC_COLUMNS:[^\n]*=\s*\((.*?)\)", code, re.DOTALL)
    if not match:
        raise ValueError("D01 numeric source declaration missing")
    return set(re.findall(r'"([A-Za-z0-9_]+)"', match.group(1)))


def _function_source(code: str, function_name: str) -> str:
    start = re.search(r"^def " + re.escape(function_name) + r"\(", code, re.MULTILINE)
    if not start:
        return ""
    next_function = re.search(r"^def \w+\(", code[start.end():], re.MULTILINE)
    return code[start.start():start.end() + next_function.start()] if next_function else code[start.start():]


def _verified_membership_source(name: str, group: str, code: str, expression: str) -> str:
    """Return a source table only when feature expression and source join agree."""
    binding = MEMBERSHIP_BINDINGS.get(name)
    if not binding or group not in SOURCE_FUNCTION:
        return ""
    table, alias, view, join = binding
    body = _function_source(code, SOURCE_FUNCTION[group])
    if not body or f'table_name="{table}"' not in body or f"{{{view}}}" not in body:
        return ""
    if group == "d03_profile":
        if "LEFT OUTER JOIN (" not in body or f"SELECT * FROM {{{view}}}" not in body or join + " ON" not in body:
            return ""
    elif "LEFT OUTER JOIN " + join + " ON" not in body:
        return ""
    if group == "d08_cashflow_liquidity" and f"FROM {{{view}}}" not in body:
        return ""
    expected = (f"COUNT(*) AS {name}" if name.endswith("_record_count") else f"CASE WHEN {alias}.case_id IS NOT NULL")
    return table if expected in expression else ""


def validate_profile_contracts(tables: dict, contracts: dict) -> None:
    """Fail closed if observed profile differs from canonical Silver table contracts."""
    if set(tables) != set(contracts):
        raise ValueError("Profile and Silver contract table inventory disagree")
    type_map = {"int64": "BIGINT", "double": "DOUBLE", "string": "VARCHAR", "bool": "BOOLEAN"}
    for name, profile in tables.items():
        contract = contracts[name]
        observed_schema = {field: type_map.get(dtype, f"UNKNOWN:{dtype}") for field, dtype in profile["columns"].items()}
        expected_grain = ",".join(contract.grain.replace(" ", "").split(","))
        if (int(profile["depth"]) != contract.depth
                or tuple(profile["required_keys"]) != tuple(contract.required_keys)
                or ",".join(contract.primary_key) != expected_grain
                or observed_schema != dict(contract.schema)):
            raise ValueError(f"Profile/Silver contract drift in {name}")


def validate_catalog(entities: list[dict[str, str]], fields: list[dict[str, str]],
                     features: list[dict[str, str]], lineage: list[dict[str, str]],
                     issues: list[dict[str, str]], expected_counts: tuple[int, int, int]) -> None:
    """Validate referential integrity; expected counts are injectable for small fixtures."""
    if (len(entities), len(fields), len(features)) != expected_counts:
        raise ValueError("Catalog cardinality does not match pinned inputs")
    entity_ids = {row["entity_id"] for row in entities}
    field_ids = {row["field_id"] for row in fields}
    feature_ids = {row["feature_id"] for row in features}
    issue_subjects = {row["subject_id"] for row in issues}
    if len(entity_ids) != len(entities) or len(field_ids) != len(fields) or len(feature_ids) != len(features):
        raise ValueError("Duplicate catalog ID")
    if any(row["source_id"] not in entity_ids | field_ids | feature_ids or row["feature_id"] not in feature_ids for row in lineage):
        raise ValueError("Feature lineage refers to an unknown source")
    for feature in features:
        linked = any(edge["feature_id"] == feature["feature_id"] for edge in lineage)
        if feature["lineage_status"] == "CODE_GROUNDED" and not linked:
            raise ValueError(f"Grounded feature has no lineage: {feature['feature_id']}")
        if feature["lineage_status"] == "UNMAPPED" and feature["feature_id"] not in issue_subjects:
            raise ValueError(f"Unmapped feature has no issue: {feature['feature_id']}")


def build_catalog(*, code_root: Path, data_root: Path, silver_release_id: str,
                  gold_release_id: str, output_root: Path) -> dict[str, int]:
    """Build a catalog using manifests, dictionaries, source code and train_fit footers only."""
    silver_manifest_path = data_root / "06_metadata/manifests/silver_releases" / silver_release_id / "release_manifest.json"
    gold_dir = data_root / "03_gold/foundation/releases" / gold_release_id
    gold_manifest_path = gold_dir / "gold_release_manifest.json"
    profile_path = data_root / "06_metadata/profiling/PROF_20261030_METADATA/all_17_tables_metadata.json"
    definitions_path = data_root / "06_metadata/schemas/feature_definitions.csv"
    logical_registry_path = code_root / "configs/business_source_registry.json"
    audit_path = code_root / "reports/data_dictionary_audit_20261009T002947+0700/raw_data_dictionary.csv"
    domain_path = code_root / "reports/business_domain_research/_shared/DOMAIN_REGISTRY.csv"
    silver, gold, profile = _json(silver_manifest_path), _json(gold_manifest_path), _json(profile_path)
    logical_registry = {row["logical_table"]: row for row in _json(logical_registry_path)["tables"]}
    if silver.get("silver_release_id") != silver_release_id or silver.get("status") != "FULL_COMMITTED":
        raise ValueError("Pinned Silver release is not FULL_COMMITTED")
    if gold.get("gold_release_id") != gold_release_id or gold.get("source_silver_release_id") != silver_release_id or gold.get("status") != "COMMITTED":
        raise ValueError("Gold release does not match pinned Silver release")
    if PIT not in silver.get("inherited_pit_status", "") or PIT not in gold.get("temporal_pit_status", ""):
        raise ValueError("PIT status must remain unverified")
    tables = profile["tables"]
    if set(tables) != set(silver["committed_tables"]):
        raise ValueError("Profile and Silver table inventory disagree")
    if set(tables) != set(logical_registry):
        raise ValueError("Logical source registry and physical table inventory disagree")
    validate_profile_contracts(tables, get_all_table_contracts())
    definitions = {row["Variable"]: row["Description"] for row in _csv(definitions_path)}
    audit = {(AUDIT_GROUP[row["source_group"]], row["raw_column"]): row for row in _csv(audit_path) if row["source_group"] in AUDIT_GROUP}
    columns_by_table = {table: set(record["columns"]) for table, record in tables.items()}
    version = f"{silver_release_id}|{gold_release_id}"
    manifest_ref = gold_manifest_path.relative_to(data_root).as_posix()
    entities, fields, features, lineage, issues = [], [], [], [], []
    def issue(issue_id: str, subject: str, problem: str, evidence: str, needed: str) -> None:
        issues.append(dict(issue_id=issue_id, subject_id=subject, problem=problem, evidence_ref=evidence,
                           closure_evidence_needed=needed, status="OPEN", review_status=REVIEW, source_version=version))
    for table_name, record in sorted(tables.items()):
        depth = int(record["depth"])
        keys = "case_id" if depth == 0 else "case_id,num_group1" if depth == 1 else "case_id,num_group1,num_group2"
        design = logical_registry[table_name]
        entities.append(dict(entity_id=f"table:{table_name}", table_name=table_name, grain=f"candidate:{keys}",
                             depth=str(depth), source_class=design["source_class"],
                             business_description_vi=design.get("grain_hint", ""), provider_status="UNVERIFIED", owner_status="UNKNOWN",
                             evidence_ref=f"{profile_path.relative_to(data_root).as_posix()}|{silver_manifest_path.relative_to(data_root).as_posix()}|{logical_registry_path.relative_to(code_root).as_posix()}|{KAGGLE_DATA}",
                             definition_status="PHYSICAL_STRUCTURE_VERIFIED_LOGICAL_DESIGN_REVIEW", review_status=REVIEW, source_version=version))
        for field, dtype in sorted(record["columns"].items()):
            prior = audit.get((table_name, field), {})
            special = SPECIAL.get(field)
            definition = definitions.get(field, "") or (special[0] if special else "")
            description = prior.get("explanation_vi", "") or (special[1] if special else "")
            role = special[2] if special else prior.get("role", "PREDICTOR_CANDIDATE")
            confidence = ("AUDIT_" + prior["confidence"] + "_CONCEPT_SCHEMA_ONLY") if prior else ("KAGGLE_SPECIAL_COLUMN_PARAPHRASE_ONLY" if special else "OFFICIAL_DESCRIPTION_ONLY" if definition else "NO_DESCRIPTION")
            description_kind = "OFFICIAL_CSV_VERBATIM" if field in definitions else "KAGGLE_PAGE_PARAPHRASE" if special else "MISSING"
            fields.append(dict(field_id=f"raw:{table_name}.{field}", table_name=table_name, field_name=field,
                               physical_type=dtype, description_en=definition, description_kind=description_kind,
                               business_description_vi=description,
                               role=role, semantic_status=confidence, pit_status=PIT,
                               evidence_ref=(f"{audit_path.relative_to(code_root).as_posix()}|" + prior.get("evidence", "") + "|" if prior else "") + f"{definitions_path.relative_to(data_root).as_posix()}|{profile_path.relative_to(data_root).as_posix()}|{KAGGLE_DATA}",
                               review_status=REVIEW, source_version=version))
    domain_registry = {row["domain_id"]: row for row in _csv(domain_path)}
    if set(domain_registry) != set(DOMAIN_NAMES):
        raise ValueError("BRRP domain registry differs from D01-D08")
    terms = [dict(term_id=f"brrp:{domain}", namespace="BRRP", name_en=name,
                  definition_vi="Miền nghiên cứu nghiệp vụ; không đồng nhất với nhóm feature Gold cùng số thứ tự.",
                  evidence_ref="reports/business_domain_research/_shared/RESEARCH_PROTOCOL.md|reports/business_domain_research/_shared/DOMAIN_REGISTRY.csv",
                  semantic_status=domain_registry[domain]["research_status"],
                  review_status=domain_registry[domain]["independent_review_status"], source_version=version)
             for domain, name in DOMAIN_NAMES.items()]
    for state, meaning in (
        ("NO_RECORD", "Không có bản ghi nguồn hợp lệ sau lọc; giá trị đo giữ NULL, bộ đếm bằng 0."),
        ("ALL_NULL", "Có bản ghi nguồn nhưng trường đo không có giá trị hữu hạn."),
        ("ALL_ZERO", "Có ít nhất một giá trị hữu hạn và tất cả bằng 0."),
        ("MIXED_FINITE", "Có giá trị hữu hạn gồm số 0 và số khác 0; có thể kèm NULL."),
    ):
        terms.append(dict(term_id=f"missingness:{state}", namespace="MISSINGNESS", name_en=state,
                          definition_vi=meaning, evidence_ref="docs/gold_layer_preparation_spec.md",
                          semantic_status="PROJECT_CONTRACT", review_status=REVIEW, source_version=version))
    for group in gold["feature_groups"]:
        terms.append(dict(term_id=f"gold:{group}", namespace="GOLD_GROUP", name_en=group,
                          definition_vi="Nhóm feature vật lý Gold; không phải mã miền BRRP.",
                          evidence_ref=manifest_ref, semantic_status="TECHNICAL_GROUP", review_status=REVIEW, source_version=version))
    source_code = {group: (code_root / CODE_FILES[group]).read_text(encoding="utf-8") for group in gold["feature_groups"]}
    d01_columns = _d01_declared_columns(source_code["d01_applprev"])
    group_features: dict[str, list[str]] = {}
    for group in gold["feature_groups"]:
        parquet_path = gold_dir / "feature_tables" / group / "train_fit.parquet"
        feature_names = pq.ParquetFile(parquet_path).schema_arrow.names
        if "target" in feature_names or "target_amount" in feature_names:
            raise ValueError(f"Forbidden target in {group}")
        group_features[group] = [name for name in feature_names if name != "case_id"]
    all_features = {name for names in group_features.values() for name in names}
    if sum(map(len, group_features.values())) != len(all_features):
        raise ValueError("Duplicate Gold feature names across groups")
    source_resolved: dict[str, set[tuple[str, str]]] = {}
    for group, names in group_features.items():
        schema = pq.ParquetFile(gold_dir / "feature_tables" / group / "train_fit.parquet").schema_arrow
        for name in names:
            code_ref = CODE_FILES[group]
            number, expression = _code_line(source_code[group], name)
            raw = _find_raw(expression, GROUP_SOURCES[group], columns_by_table)
            upstream = set()
            if group == "d01_applprev":
                if name in {"has_d01_applprev_records", "d01_applprev_record_count"}:
                    raw = set()
                    expression = "presence / COUNT(*) after creationdate_885D <= date_decision"
                    code_ref = "src/credit_risk/gold/aggregator.py"
                    number = 106
                else:
                    generated = re.fullmatch(r"d01_applprev_(.+)_(nonnull_count|sum|avg|min|max)", name)
                    if generated and generated.group(1) in d01_columns and generated.group(1) in columns_by_table["applprev_1"]:
                        field, op = generated.groups()
                        raw = {("applprev_1", field)}
                        sql_op = "COUNT" if op == "nonnull_count" else op.upper()
                        expression = f"{sql_op}(finite {field}) after creationdate_885D <= date_decision"
                        number = {"nonnull_count": 124, "sum": 125, "avg": 126, "min": 127, "max": 128}[op]
                        code_ref = "src/credit_risk/gold/aggregator.py"
            if group == "d09_financial_ratios" and expression:
                upstream = {prior for prior in source_resolved if re.search(r"(?<![A-Za-z0-9_])" + re.escape(prior) + r"(?![A-Za-z0-9_])", expression)}
                raw = set().union(*(source_resolved[prior] for prior in upstream)) if upstream else set()
            # COUNT(*) and presence flags depend on source-table membership, not a fabricated source column.
            membership_table = _verified_membership_source(name, group, source_code[group], expression)
            if group == "d01_applprev" and name in {"has_d01_applprev_records", "d01_applprev_record_count"}:
                membership_table = "applprev_1"
            if not raw and not upstream and not membership_table and expression and len(GROUP_SOURCES[group]) == 1 and ("COUNT(*)" in expression or "case_id IS NOT NULL" in expression):
                single = GROUP_SOURCES[group][0]
                if f'table_name="{single}"' in source_code[group] or group == "d01_applprev":
                    membership_table = single
            status = "CODE_GROUNDED" if raw or upstream or membership_table else "UNMAPPED"
            if status == "UNMAPPED":
                issue(f"lineage:{name}", f"gold:{name}", "Thiếu lineage cột nguồn được đối chiếu với mã.", code_ref,
                      "Đối chiếu biểu thức SQL/generator và cột nguồn, có kiểm duyệt độc lập.")
            flag = "NEEDS_BUSINESS_EVIDENCE" if name in {"main_monthly_income", "debt_service_ratio", "credit_to_income_ratio", "ratio_total_debt_to_annual_income", "ratio_annuity_to_monthly_income"} else "TECHNICAL_DEFINITION_ONLY"
            feature_id = f"gold:{name}"
            features.append(dict(feature_id=feature_id, feature_name=name, feature_group=group,
                                 physical_type=str(schema.field(name).type),
                                 expression=expression, lineage_status=status, semantic_status=flag,
                                 pit_status=PIT, evidence_ref=f"{code_ref}:{number}|{manifest_ref}", review_status=REVIEW, source_version=version))
            if membership_table:
                lineage.append(dict(lineage_id=f"{feature_id}->table:{membership_table}", feature_id=feature_id,
                                    source_id=f"table:{membership_table}", dependency_type="TABLE_MEMBERSHIP", evidence_ref=f"{code_ref}:{number}",
                                    status=status, review_status=REVIEW, source_version=version))
            if group == "d01_applprev" and status == "CODE_GROUNDED":
                for table, field in (("applprev_1", "creationdate_885D"), ("base", "date_decision")):
                    lineage.append(dict(lineage_id=f"{feature_id}->pit:raw:{table}.{field}", feature_id=feature_id,
                                        source_id=f"raw:{table}.{field}", dependency_type="PIT_FILTER_INPUT",
                                        evidence_ref="src/credit_risk/gold/feature_wave1.py:39|src/credit_risk/gold/pit_filter.py",
                                        status=status, review_status=REVIEW, source_version=version))
            for table, field in sorted(raw):
                lineage.append(dict(lineage_id=f"{feature_id}->raw:{table}.{field}", feature_id=feature_id,
                                    source_id=f"raw:{table}.{field}", dependency_type="TRANSITIVE_RAW" if upstream else "DIRECT_RAW",
                                    evidence_ref=f"{code_ref}:{number}", status=status, review_status=REVIEW, source_version=version))
            for prior in sorted(upstream):
                lineage.append(dict(lineage_id=f"{feature_id}->gold:{prior}", feature_id=feature_id,
                                    source_id=f"gold:{prior}", dependency_type="IMMEDIATE_GOLD", evidence_ref=f"{code_ref}:{number}",
                                    status=status, review_status=REVIEW, source_version=version))
            source_resolved[name] = raw
    for issue_id, subject, problem, evidence, needed in (
        ("MDM-001", "entity:customer", "Không có khóa khách hàng xuyên thời gian đáng tin cậy.", KAGGLE_DATA, "Nguồn định danh và quy tắc đối soát được phê duyệt."),
        ("REF-001", "reference:codebook", "Chưa có codebook giá trị phân loại được xác minh.", "06_metadata/schemas/feature_definitions.csv", "Codebook của bên cung cấp, hiệu lực và người duyệt."),
        ("GOV-001", "catalog:all", "Thiếu data owner/steward được xác nhận cho nguồn và định nghĩa nghiệp vụ.", "configs/business_source_registry.json", "Chỉ định và duyệt owner/steward theo nguồn và miền nghiệp vụ."),
        ("SEM-001", "raw:person_1.mainoccupationinc_384A", "Kỳ hạn, đơn vị tiền tệ, gross/net của thu nhập chưa được chứng minh.", "06_metadata/schemas/feature_definitions.csv", "Hợp đồng dữ liệu của bên cung cấp nêu đơn vị và kỳ hạn."),
        ("SEM-002", "gold:debt_service_ratio", "Tên DSR/DTI cần căn cứ tử số, mẫu số và kỳ hạn tương thích.", "src/credit_risk/gold/feature_wave2.py", "Định nghĩa nghiệp vụ và xác minh kỳ hạn/đơn vị."),
        ("SEM-003", "gold:bureau_total_queries", "Nguồn bureau trong bộ Kaggle chưa chứng minh là CIC Việt Nam.", KAGGLE_DATA, "Hợp đồng hoặc tài liệu bên cung cấp xác nhận nguồn."),
        ("SEM-004", "catalog:raw_fields", "Một số cột mới chỉ có mô tả tiếng Anh; chưa có diễn giải tiếng Việt đã thẩm định.", "06_metadata/schemas/feature_definitions.csv", "Bản dịch có dẫn nguồn và người duyệt theo từng cột."),
        ("PIT-001", "catalog:all", "Thời điểm nguồn sẵn có trước T0 chưa được xác minh.", manifest_ref, "Event/update/ingest timestamps hoặc chứng cứ availability tại T0."),
        ("MISSING-001", "catalog:all", "NULL, không có bản ghi, số 0 và giá trị không hợp lệ phải phân biệt.", "docs/gold_layer_preparation_spec.md", "Xác nhận quy tắc nghiệp vụ theo nguồn và kiểm định 4 trạng thái."),
    ):
        issue(issue_id, subject, problem, evidence, needed)
    validate_catalog(entities, fields, features, lineage, issues, (17, 503, 134))
    output_root.mkdir(parents=True, exist_ok=True)
    specs = {
        "entities": (entities, ("entity_id", "table_name", "grain", "depth", "source_class", "business_description_vi", "provider_status", "owner_status", "evidence_ref", "definition_status", "review_status", "source_version"), "entity_id"),
        "raw_fields": (fields, ("field_id", "table_name", "field_name", "physical_type", "description_en", "description_kind", "business_description_vi", "role", "semantic_status", "pit_status", "evidence_ref", "review_status", "source_version"), "field_id"),
        "business_terms": (terms, ("term_id", "namespace", "name_en", "definition_vi", "evidence_ref", "semantic_status", "review_status", "source_version"), "term_id"),
        "gold_features": (features, ("feature_id", "feature_name", "feature_group", "physical_type", "expression", "lineage_status", "semantic_status", "pit_status", "evidence_ref", "review_status", "source_version"), "feature_id"),
        "feature_lineage": (lineage, ("lineage_id", "feature_id", "source_id", "dependency_type", "evidence_ref", "status", "review_status", "source_version"), "lineage_id"),
        "reference_codebook": ([], ("code_id", "code_set", "code_value", "meaning_en", "meaning_vi", "valid_from", "valid_to", "evidence_ref", "semantic_status", "review_status", "source_version"), "code_id"),
        "open_issues": (issues, ("issue_id", "subject_id", "problem", "evidence_ref", "closure_evidence_needed", "status", "review_status", "source_version"), "issue_id"),
    }
    for name, (rows, columns, key) in specs.items():
        _write(output_root / f"{name}.parquet", rows, columns, key)
    report = {
        "catalog_version": "1.0", "silver_release_id": silver_release_id, "gold_release_id": gold_release_id,
        "pit_status": PIT, "counts": {name: len(rows) for name, (rows, _, _) in specs.items()},
        "gold_unmapped": sorted(row["feature_name"] for row in features if row["lineage_status"] == "UNMAPPED"),
        "raw_description_missing": sorted(row["field_id"] for row in fields if not row["description_en"] and row["field_name"] not in SPECIAL),
        "official_description_field_pairs": sum(row["description_kind"] == "OFFICIAL_CSV_VERBATIM" for row in fields),
        "special_field_pairs": sum(row["field_name"] in SPECIAL for row in fields),
        "vietnamese_description_field_pairs": sum(bool(row["business_description_vi"]) for row in fields),
        "input_sha256": {"silver_manifest": _hash(silver_manifest_path), "gold_manifest": _hash(gold_manifest_path),
                         "profile": _hash(profile_path), "definitions": _hash(definitions_path), "raw_dictionary": _hash(audit_path),
                         "domain_registry": _hash(domain_path), "logical_registry": _hash(logical_registry_path),
                         **{CODE_FILES[group]: _hash(code_root / CODE_FILES[group]) for group in gold["feature_groups"]},
                         "src/credit_risk/gold/aggregator.py": _hash(code_root / "src/credit_risk/gold/aggregator.py")},
    }
    (output_root / "coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report["counts"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build read-only business metadata catalogs")
    parser.add_argument("--silver-release-id", required=True)
    parser.add_argument("--gold-release-id", required=True)
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    data_root = args.data_root or args.code_root.parent / "credit-risk-data"
    output_root = args.output_root or data_root / "06_metadata/business/v1"
    print(build_catalog(code_root=args.code_root, data_root=data_root,
                        silver_release_id=args.silver_release_id, gold_release_id=args.gold_release_id,
                        output_root=output_root))


if __name__ == "__main__":
    main()
