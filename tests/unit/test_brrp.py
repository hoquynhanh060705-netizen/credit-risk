"""Synthetic-only BRRP contracts; no project data or legacy artifacts read."""
import csv
import json
from pathlib import Path

import pytest

from credit_risk.brrp import (
    BASE, CANDIDATE_FILE, DOMAINS, EVIDENCE_FILE, INVENTORY_FILE, ISSUE_FILE,
    MARKDOWN_FILES, REGISTRY_FILE, SCHEMAS, TEMPLATE_SECTIONS, Validator, main,
)


def write_csv(root, relative, schema, rows):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(SCHEMAS[schema]))
        writer.writeheader()
        writer.writerows(rows)


def evidence(**changes):
    row = dict.fromkeys(SCHEMAS[EVIDENCE_FILE], "")
    row.update(evidence_id="E1", domain_id="D03", claim_id="Q1", source_table="synthetic",
               source_field="value", evidence_kind="COMPUTED_EVIDENCE", split="TRAIN",
               population_id="P1", population_definition="Synthetic TRAIN membership",
               grain="case_id", filter_predicate="value IS NOT NULL", metric_type="COUNT",
               metric_name="observed", result_value="4", result_unit="COUNT",
               null_handling_mode="PRESERVE_NULL", script_path="reports/query.sql",
               artifact_path="reports/result.json", evidence_status="VERIFIED",
               semantic_check_status="NOT_CHECKED", review_status="PENDING")
    row.update(changes)
    return row


@pytest.fixture
def package(tmp_path):
    root = tmp_path
    (root / "reports").mkdir()
    for name in ("query.sql", "result.json", "review.md"):
        (root / "reports" / name).write_text("synthetic fixture", encoding="utf-8")
    registry = []
    for domain in DOMAINS:
        row = dict.fromkeys(SCHEMAS[REGISTRY_FILE], "")
        row.update(domain_id=domain, domain_name="Synthetic " + domain,
                   research_status="RESEARCH_OPEN", experiment_gate_summary="BLOCKED",
                   migration_status="NATIVE" if domain == "D03" else "NOT_STARTED",
                   independent_review_status="NOT_REVIEWED")
        registry.append(row)
    inventory = dict.fromkeys(SCHEMAS[INVENTORY_FILE], "")
    inventory.update(inventory_id="I1", domain_id="D03", source_table="synthetic", source_field="value",
                     depth="1", metadata_reference="reports/review.md", selection_reason="Synthetic scope",
                     grain="case_id,num_group1", t0_availability="NOT_CHECKED", pit_status="BLOCKED",
                     semantic_check_status="NOT_CHECKED", fanout_status="NOT_CHECKED", evidence_ids="E1")
    candidate = dict.fromkeys(SCHEMAS[CANDIDATE_FILE], "")
    candidate.update(candidate_id="C1", domain_id="D03", claim_id="Q1", business_question="Synthetic question",
                     formula="MAX(value)", inventory_ids="I1", evidence_ids="E1", decision="ADD",
                     pit_status="BLOCKED", semantic_check_status="NOT_CHECKED", experiment_gate="BLOCKED",
                     blockers="PIT unknown", review_status="PENDING")
    data = {REGISTRY_FILE: registry, INVENTORY_FILE: [inventory], EVIDENCE_FILE: [evidence()], CANDIDATE_FILE: [candidate]}
    shared = Path(BASE) / "_shared"
    for folder in (shared / "templates", Path(BASE) / "D03"):
        (root / folder).mkdir(parents=True)
        for name in MARKDOWN_FILES:
            (root / folder / name).write_text("\n".join(TEMPLATE_SECTIONS[name]), encoding="utf-8")
    for name in ("RESEARCH_PROTOCOL.md", "EVIDENCE_RULES.md"):
        (root / shared / name).write_text("# Synthetic protocol\n", encoding="utf-8")
    for name in (INVENTORY_FILE, EVIDENCE_FILE, CANDIDATE_FILE):
        write_csv(root, shared / "templates" / name, name, [])
    return root, data


def run(package, *, template=False):
    root, data = package
    for name, rows in data.items():
        folder = Path(BASE) / ("_shared" if name == REGISTRY_FILE else "D03")
        write_csv(root, folder / name, name, rows)
    return Validator(root).validate(template_only=template, domain=None if template else "D03")


def has(result, check, status):
    return any(f["check"] == check and f["status"] == status for f in result["findings"])


def test_valid_schema_remains_semantically_unchecked(package):
    result = run(package)
    assert result["automated_status"] == "PASS"
    assert result["domain_status"] == "NOT_CHECKED"
    assert result["experiment_authorized"] is False


def test_bad_header(package):
    root, _ = package
    run(package)
    (root / BASE / "D03" / EVIDENCE_FILE).write_text("evidence_id,wrong\nE1,x\n", encoding="utf-8")
    assert has(Validator(root).validate(domain="D03"), "schema", "FAIL")


@pytest.mark.parametrize("change", [{"evidence_id": ""}, {"domain_id": "D09"},
                                  {"evidence_status": "CLOSED"}, {"split": "TEST"},
                                  {"split": "VALIDATION"}, {"source_field": ""}])
def test_missing_ids_required_fields_and_enums(package, change):
    package[1][EVIDENCE_FILE][0].update(change)
    assert run(package)["automated_status"] == "FAIL"


def test_duplicate_id(package):
    package[1][EVIDENCE_FILE].append(evidence())
    assert has(run(package), "unique_id", "FAIL")


@pytest.mark.parametrize("numerator,denominator,value,failed", [
    ("1", "4", "25", False), ("1", "4", "26", True), ("0", "0", "0", True),
    ("5", "4", "125", True), ("-1", "4", "-25", True), ("1", "4", "25.0000005", False),
])
def test_proportion(package, numerator, denominator, value, failed):
    package[1][EVIDENCE_FILE][0].update(metric_type="PROPORTION", numerator=numerator,
        denominator=denominator, result_value=value, result_unit="PERCENT")
    assert (run(package)["automated_status"] == "FAIL") == failed


@pytest.mark.parametrize("sample,failed", [("", True), ("0", True), ("2", False)])
def test_distribution_sample(package, sample, failed):
    package[1][EVIDENCE_FILE][0].update(metric_type="DISTRIBUTION_STAT", sample_size=sample,
                                      result_value="-1.5", result_unit="stored_units")
    assert (run(package)["automated_status"] == "FAIL") == failed


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-1", "1.2"])
def test_invalid_counts(package, value):
    package[1][EVIDENCE_FILE][0]["result_value"] = value
    assert has(run(package), "numeric", "FAIL")


def test_count_not_assumed_subset(package):
    package[1][EVIDENCE_FILE][0].update(result_value="12", denominator="2")
    assert run(package)["automated_status"] == "PASS"


def partition_rows(total="10"):
    common = dict(partition_group_id="G1", partition_coverage_status="COMPLETE",
                  partition_expected_members="2", population_count=total, null_or_excluded_count="1")
    return [evidence(**common, partition_member_id="A", result_value="4"),
            evidence(**common, evidence_id="E2", partition_member_id="B", result_value="5")]


@pytest.mark.parametrize("total,failed", [("10", False), ("11", True)])
def test_partition_arithmetic_and_semantics(package, total, failed):
    package[1][EVIDENCE_FILE] = partition_rows(total)
    result = run(package)
    assert has(result, "partition_arithmetic", "FAIL" if failed else "PASS")
    assert has(result, "partition_disjoint_exhaustive", "NOT_CHECKED")


@pytest.mark.parametrize("change", [{"partition_member_id": "A"}, {"population_id": "other"},
                                  {"null_or_excluded_count": "2"}, {"partition_expected_members": "3"}])
def test_partition_identity(package, change):
    package[1][EVIDENCE_FILE] = partition_rows()
    package[1][EVIDENCE_FILE][1].update(change)
    assert run(package)["automated_status"] == "FAIL"


def test_partial_partition_no_arithmetic_pass(package):
    package[1][EVIDENCE_FILE] = partition_rows()
    for row in package[1][EVIDENCE_FILE]:
        row["partition_coverage_status"] = "PARTIAL"
    assert has(run(package), "partition_arithmetic", "NOT_CHECKED")


@pytest.mark.parametrize("reference", ["", "MISSING", "E1"])
def test_zero_fill_requires_external_justification(package, reference):
    package[1][EVIDENCE_FILE][0].update(null_handling_mode="EXPLICIT_ZERO_FILL_WITH_FLAG",
                                      justification_evidence_id=reference)
    assert run(package)["automated_status"] == "FAIL"


@pytest.mark.parametrize("field,value", [("evidence_ids", "MISSING"), ("inventory_ids", "MISSING"),
                                        ("claim_id", "MISSING")])
def test_cross_file_reference(package, field, value):
    package[1][CANDIDATE_FILE][0][field] = value
    assert run(package)["automated_status"] == "FAIL"


def test_blocked_pit_cannot_be_eligible(package):
    package[1][CANDIDATE_FILE][0]["experiment_gate"] = "ELIGIBLE"
    assert has(run(package), "eligibility", "FAIL")


def test_missing_evidence_cannot_be_eligible(package):
    package[1][CANDIDATE_FILE][0].update(evidence_ids="", experiment_gate="ELIGIBLE")
    assert has(run(package), "eligibility", "FAIL")


def test_blocking_major_prevents_completion(package):
    root, data = package
    data[REGISTRY_FILE][2].update(research_status="RESEARCH_COMPLETED", report_reference="reports/review.md",
        unresolved_critical_major_count="0", issue_register_reference=f"{BASE}/D03/{ISSUE_FILE}")
    issue = dict(issue_id="M1", domain_id="D03", severity="MAJOR", status="OPEN",
                 blocks_main_conclusion="YES", description="synthetic blocker", evidence_ids="E1", resolution_reference="")
    write_csv(root, Path(BASE) / "D03" / ISSUE_FILE, ISSUE_FILE, [issue])
    result = run(package)
    assert has(result, "issue_reconciliation", "FAIL")
    assert has(result, "completion", "FAIL")


def test_unknown_issue_count_not_trusted(package):
    package[1][REGISTRY_FILE][2].update(research_status="RESEARCH_COMPLETED", report_reference="reports/review.md",
                                      unresolved_critical_major_count="0")
    result = run(package)
    assert has(result, "issue_reconciliation", "NOT_CHECKED")
    assert result["domain_status"] == "NOT_CHECKED"


def test_bounded_completion_can_keep_blocked_candidates(package):
    root, data = package
    data[REGISTRY_FILE][2].update(research_status="RESEARCH_COMPLETED", report_reference="reports/review.md",
        unresolved_critical_major_count="0", issue_register_reference=f"{BASE}/D03/{ISSUE_FILE}")
    write_csv(root, Path(BASE) / "D03" / ISSUE_FILE, ISSUE_FILE, [])
    result = run(package)
    assert result["automated_status"] == "PASS"
    assert result["experiment_authorized"] is False


def test_independent_approval_needs_signoff(package):
    package[1][REGISTRY_FILE][2]["independent_review_status"] = "APPROVED"
    assert has(run(package), "signoff", "FAIL")


@pytest.mark.parametrize("path", ["../escape", "C:/outside.txt", "/absolute", "reports/no-such-file", "reports/../reports/review.md"])
def test_invalid_paths(package, path):
    package[1][EVIDENCE_FILE][0]["artifact_path"] = path
    assert has(run(package), "path", "FAIL")


def test_no_payload_open_for_issue_register(package):
    root, data = package
    (root / "data").mkdir()
    payload = root / "data" / "test.csv"
    payload.write_text("DO NOT READ", encoding="utf-8")
    data[REGISTRY_FILE][2]["issue_register_reference"] = "data/test.csv"
    assert has(run(package), "path", "FAIL")


def test_empty_templates_are_not_domain_pass(package):
    result = run(package, template=True)
    assert result["automated_status"] == "PASS"
    assert result["domain_status"] == "NOT_CHECKED"
    package[1][EVIDENCE_FILE] = []
    assert has(run(package), "nonempty", "FAIL")


def test_depth2_requires_path(package):
    package[1][INVENTORY_FILE][0]["depth"] = "2"
    assert has(run(package), "aggregation_path", "FAIL")


def test_inference_cannot_be_verified(package):
    package[1][EVIDENCE_FILE][0]["evidence_kind"] = "UNVERIFIED_ASSUMPTION"
    assert has(run(package), "provenance", "FAIL")


def test_legacy_domain_is_not_revalidated(package):
    package[1][REGISTRY_FILE][2]["migration_status"] = "PENDING_BACKFILL"
    assert has(run(package), "migration", "NOT_CHECKED")


def test_cli_json_and_exit_status(package, capsys):
    run(package)
    assert main(["--repo-root", str(package[0]), "--domain", "D03"]) == 0
    assert json.loads(capsys.readouterr().out)["domain_status"] == "NOT_CHECKED"
    package[1][EVIDENCE_FILE][0]["evidence_id"] = ""
    run(package)
    assert main(["--repo-root", str(package[0]), "--domain", "D03"]) == 1
    assert json.loads(capsys.readouterr().out)["automated_status"] == "FAIL"


def test_blank_markdown_template_fails(package):
    root, _ = package
    (root / BASE / "_shared" / "templates" / MARKDOWN_FILES[0]).write_text("", encoding="utf-8")
    assert has(run(package, template=True), "template", "FAIL")


def test_verified_number_needs_script_provenance(package):
    package[1][EVIDENCE_FILE][0]["script_path"] = ""
    assert has(run(package), "provenance", "FAIL")


def test_source_pass_needs_reviewed_evidence(package):
    package[1][INVENTORY_FILE][0]["pit_status"] = "PASS"
    assert has(run(package), "source_gate_evidence", "FAIL")


def test_declared_eligible_never_proves_pit_or_authorization(package):
    _, data = package
    data[EVIDENCE_FILE][0].update(semantic_check_status="PASS", review_status="APPROVED",
                                 reviewer="Synthetic reviewer", review_reference="reports/review.md")
    data[INVENTORY_FILE][0].update(pit_status="PASS", semantic_check_status="PASS", t0_availability="PASS")
    data[CANDIDATE_FILE][0].update(pit_status="PASS", semantic_check_status="PASS", experiment_gate="ELIGIBLE",
                                  blockers="", review_status="APPROVED", reviewer="Synthetic reviewer",
                                  review_reference="reports/review.md")
    data[REGISTRY_FILE][2]["experiment_gate_summary"] = "ELIGIBLE"
    result = run(package)
    assert result["automated_status"] == "PASS"
    assert has(result, "pit_validity", "NOT_CHECKED")
    assert result["domain_status"] == "NOT_CHECKED"
    assert result["experiment_authorized"] is False


def test_row_width_fails(package):
    root, _ = package
    run(package)
    path = root / BASE / "D03" / EVIDENCE_FILE
    with path.open("a", encoding="utf-8") as stream:
        stream.write("truncated,row\n")
    assert has(Validator(root).validate(domain="D03"), "schema", "FAIL")


def test_foreign_domain_reference_fails(package):
    package[1][EVIDENCE_FILE][0]["domain_id"] = "D04"
    assert has(run(package), "domain", "FAIL")


def test_summary_does_not_override_candidate(package):
    package[1][REGISTRY_FILE][2]["experiment_gate_summary"] = "ELIGIBLE"
    assert has(run(package), "experiment_summary", "FAIL")


def test_failed_relational_evidence_cannot_support_source_pass(package):
    package[1][EVIDENCE_FILE][0].update(metric_type="RELATIONAL_INTEGRITY", result_value="FAIL",
        result_unit="STATUS", review_status="APPROVED", reviewer="Synthetic reviewer", review_reference="reports/review.md")
    package[1][INVENTORY_FILE][0]["fanout_status"] = "PASS"
    assert has(run(package), "source_gate_evidence", "FAIL")


def test_missing_domain_file_fails(package):
    root, _ = package
    run(package)
    (root / BASE / "D03" / EVIDENCE_FILE).unlink()
    assert has(Validator(root).validate(domain="D03"), "path", "FAIL")


def test_issue_resolution_needs_reference(package):
    root, data = package
    data[REGISTRY_FILE][2].update(unresolved_critical_major_count="0",
        issue_register_reference=f"{BASE}/D03/{ISSUE_FILE}")
    issue = dict(issue_id="M1", domain_id="D03", severity="MAJOR", status="RESOLVED",
                 blocks_main_conclusion="YES", description="synthetic issue", evidence_ids="E1", resolution_reference="")
    write_csv(root, Path(BASE) / "D03" / ISSUE_FILE, ISSUE_FILE, [issue])
    assert has(run(package), "issue_resolution", "FAIL")


def test_fraction_unit(package):
    package[1][EVIDENCE_FILE][0].update(metric_type="PROPORTION", numerator="1", denominator="4",
                                      result_value="0.25", result_unit="FRACTION")
    assert run(package)["automated_status"] == "PASS"


def test_declared_blocker_cannot_complete_without_issue_register(package):
    package[1][REGISTRY_FILE][2].update(research_status="RESEARCH_COMPLETED", report_reference="reports/review.md",
                                      unresolved_critical_major_count="1")
    assert has(run(package), "completion", "FAIL")
