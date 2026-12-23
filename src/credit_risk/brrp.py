"""BRRP 1.1 structural/arithmetic validation. Never executes evidence or reads RAW."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path, PureWindowsPath

BASE = "reports/business_domain_research"
DOMAINS = tuple(f"D{i:02}" for i in range(1, 9))
CHECK = ("PASS", "NOT_CHECKED", "BLOCKED")
REVIEW = ("NOT_REVIEWED", "PENDING", "APPROVED", "REJECTED")
EXPERIMENT = ("ELIGIBLE", "CONDITIONAL", "BLOCKED")
RESEARCH = ("RESEARCH_OPEN", "RESEARCH_COMPLETED", "RESEARCH_BLOCKED_WITH_EVIDENCE")
EVIDENCE_FILE = "03_EVIDENCE_MANIFEST.csv"
INVENTORY_FILE = "02_RAW_INVENTORY_AND_PIT.csv"
CANDIDATE_FILE = "05_CANDIDATE_REGISTRY.csv"
REGISTRY_FILE = "DOMAIN_REGISTRY.csv"
ISSUE_FILE = "ISSUE_REGISTER.csv"
MARKDOWN_FILES = ("01_BUSINESS_AND_RAW_VERIFICATION.md", "04_GAP_ANALYSIS.md", "06_DOMAIN_DECISION.md")
TEMPLATE_SECTIONS = {
    MARKDOWN_FILES[0]: ("## 1. Business Definition", "## 2. RAW Discovery", "## 3. RAW Verification",
                        "### Temporal coverage stability on TRAIN", "## 4. Temporal & Leakage Gate"),
    MARKDOWN_FILES[1]: ("## 5. Business Gap Analysis", "## 6. Champion Gap Analysis"),
    MARKDOWN_FILES[2]: ("## 7. Candidate & Domain Decision", "## Issues and residual limitations",
                        "## Evidence review and next action"),
}
TOLERANCE = Decimal("0.000001")  # absolute, in the declared result unit


@dataclass(frozen=True)
class Field:
    required: bool = True
    kind: str = "text"
    choices: tuple[str, ...] = ()


def enum(*values: str, required: bool = True) -> Field:
    return Field(required, "text", values)


TEXT = Field()
OPTIONAL = Field(False)
INTEGER = Field(False, "integer")
PATH = Field(False, "path")
SCHEMAS = {
    EVIDENCE_FILE: {
        **dict.fromkeys(("evidence_id", "claim_id", "source_table", "source_field"), TEXT),
        "domain_id": enum(*DOMAINS),
        "evidence_kind": enum("PROVIDER_DOCUMENTATION", "RAW_OBSERVATION", "COMPUTED_EVIDENCE", "BUSINESS_INFERENCE", "UNVERIFIED_ASSUMPTION"),
        "split": enum("TRAIN", "NOT_APPLICABLE"),
        **dict.fromkeys(("population_id", "population_definition", "grain", "filter_predicate"), TEXT),
        "metric_type": enum("COUNT", "PROPORTION", "DISTRIBUTION_STAT", "SCHEMA_CHECK", "RELATIONAL_INTEGRITY"),
        "metric_name": TEXT,
        "numerator": INTEGER, "denominator": INTEGER, "sample_size": INTEGER,
        "result_value": TEXT, "result_unit": TEXT,
        "partition_group_id": OPTIONAL, "partition_member_id": OPTIONAL,
        "partition_coverage_status": enum("COMPLETE", "PARTIAL", required=False),
        "partition_expected_members": INTEGER, "population_count": INTEGER,
        "null_or_excluded_count": INTEGER,
        "null_handling_mode": enum("PRESERVE_NULL", "EXPLICIT_ZERO_FILL_WITH_FLAG", "FILTER_OUT", "NOT_APPLICABLE"),
        "justification_evidence_id": OPTIONAL,
        "script_path": PATH, "artifact_path": PATH,
        "evidence_status": enum("VERIFIED", "UNVERIFIED", "BLOCKED"),
        "semantic_check_status": enum(*CHECK), "review_status": enum(*REVIEW),
        "reviewer": OPTIONAL, "review_reference": PATH,
    },
    INVENTORY_FILE: {
        "inventory_id": TEXT, "domain_id": enum(*DOMAINS),
        "source_table": TEXT, "source_field": TEXT, "depth": enum("0", "1", "2"),
        "metadata_reference": Field(True, "path"), "selection_reason": TEXT,
        "grain": TEXT, "t0_availability": enum(*CHECK), "pit_status": enum(*CHECK),
        "semantic_check_status": enum(*CHECK), "aggregation_path": OPTIONAL,
        "fanout_status": enum(*CHECK), "evidence_ids": OPTIONAL,
    },
    CANDIDATE_FILE: {
        "candidate_id": TEXT, "domain_id": enum(*DOMAINS), "claim_id": TEXT,
        "business_question": TEXT, "formula": TEXT, "inventory_ids": TEXT,
        "evidence_ids": OPTIONAL, "champion_reference": PATH,
        "decision": enum("KEEP", "REDESIGN", "ADD", "DROP", "BLOCKED"),
        "pit_status": enum(*CHECK), "semantic_check_status": enum(*CHECK),
        "experiment_gate": enum(*EXPERIMENT), "blockers": OPTIONAL,
        "review_status": enum(*REVIEW), "reviewer": OPTIONAL, "review_reference": PATH,
    },
    REGISTRY_FILE: {
        "domain_id": enum(*DOMAINS), "domain_name": TEXT,
        "research_status": enum(*RESEARCH), "experiment_gate_summary": enum(*EXPERIMENT),
        "report_reference": PATH,
        "migration_status": enum("NOT_STARTED", "PENDING_BACKFILL", "NATIVE"),
        "independent_review_status": enum(*REVIEW), "independent_signoff_by": OPTIONAL,
        "independent_signoff_reference": PATH, "unresolved_critical_major_count": INTEGER,
        "unresolved_blockers": OPTIONAL, "issue_register_reference": PATH,
    },
    ISSUE_FILE: {
        "issue_id": TEXT, "domain_id": enum(*DOMAINS),
        "severity": enum("CRITICAL", "MAJOR", "MINOR"),
        "status": enum("OPEN", "RESOLVED", "WITHDRAWN"),
        "blocks_main_conclusion": enum("YES", "NO"),
        "description": TEXT, "evidence_ids": OPTIONAL, "resolution_reference": PATH,
    },
}
IDS = {EVIDENCE_FILE: "evidence_id", INVENTORY_FILE: "inventory_id",
       CANDIDATE_FILE: "candidate_id", REGISTRY_FILE: "domain_id", ISSUE_FILE: "issue_id"}


@dataclass
class Finding:
    status: str
    check: str
    location: str
    message: str


class Validator:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.findings: list[Finding] = []

    def add(self, status: str, check: str, location: str, message: str) -> None:
        self.findings.append(Finding(status, check, location, message))

    def require(self, condition: bool, check: str, location: str, message: str) -> None:
        self.add("PASS" if condition else "FAIL", check, location, message)

    def path(self, value: str, location: str, *, structured: bool = False) -> Path | None:
        """Check references without opening them; structured inputs stay under reports."""
        relative = Path(value)
        resolved = (self.root / relative).resolve()
        valid = bool(value) and not relative.is_absolute() and not PureWindowsPath(value).drive
        valid = valid and "\\" not in value and ".." not in relative.parts and ":" not in value
        valid = valid and resolved.is_relative_to(self.root) and resolved.is_file()
        if structured:
            valid = valid and resolved.is_relative_to(self.root / "reports") and resolved.suffix == ".csv"
        self.require(valid, "path", location, "Existing repository-relative file required")
        return resolved if valid else None

    def read(self, path: Path, schema_name: str, domain: str | None = None,
             allow_empty: bool = False) -> list[dict[str, str]]:
        location = str(path)
        checked = self.path(path.as_posix(), location, structured=True)
        if checked is None:
            return []
        try:
            with checked.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                if reader.fieldnames != list(SCHEMAS[schema_name]):
                    self.add("FAIL", "schema", location, "Header must exactly match BRRP schema/order")
                    return []
                rows = list(reader)
        except (OSError, UnicodeError, csv.Error) as exc:
            self.add("FAIL", "schema", location, str(exc))
            return []
        self.require(allow_empty or bool(rows), "nonempty", location, "Domain data cannot be header-only")
        seen: set[str] = set()
        clean = []
        for index, raw in enumerate(rows, 2):
            loc = f"{location}:{index}"
            if None in raw or any(v is None for v in raw.values()):
                self.add("FAIL", "schema", loc, "Wrong CSV row width")
                continue
            row = {k: v.strip() for k, v in raw.items()}
            for name, spec in SCHEMAS[schema_name].items():
                value = row[name]
                if spec.required and not value:
                    self.add("FAIL", "required", loc, name)
                if value and spec.choices and value not in spec.choices:
                    self.add("FAIL", "enum", loc, name)
                if value and spec.kind in ("integer", "number"):
                    self.number(value, loc, integer=spec.kind == "integer")
                if value and spec.kind == "path":
                    self.path(value, loc + ":" + name)
            ident = row[IDS[schema_name]]
            self.require(bool(ident) and ident not in seen, "unique_id", loc, ident)
            seen.add(ident)
            if domain:
                self.require(row["domain_id"] == domain, "domain", loc, domain)
            clean.append(row)
        self.add("PASS", "header", location, "Exact schema header")
        return clean

    def number(self, value: str, loc: str, *, integer: bool = False) -> Decimal | None:
        try:
            result = Decimal(value)
            valid = result.is_finite()
            if valid and integer:
                valid = result >= 0 and result == result.to_integral_value()
            if not valid:
                raise ValueError
            return result
        except (InvalidOperation, ValueError):
            self.add("FAIL", "numeric", loc, "Finite number required; counts must be nonnegative integers")
            return None

    def markdown(self, path: Path, name: str) -> None:
        checked = self.path(path.as_posix(), name)
        if checked is None:
            return
        try:
            content = checked.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            self.add("FAIL", "template", name, str(exc))
            return
        headings = set(content.splitlines())
        self.require(all(section in headings for section in TEMPLATE_SECTIONS[name]),
                     "template", name, "Required protocol sections present; contents not semantically verified")

    def refs(self, value: str, known: dict, loc: str, *, required: bool = False) -> list[str]:
        ids = value.split(";") if value else []
        self.require((not required or bool(ids)) and len(set(ids)) == len(ids)
                     and all(i in known for i in ids), "reference", loc, value)
        return [i for i in ids if i in known]

    @staticmethod
    def usable_evidence(row: dict) -> bool:
        """Structural prerequisites only; does not verify evidence content."""
        return (row["evidence_status"] == "VERIFIED" and row["review_status"] == "APPROVED"
                and (row["metric_type"] not in ("SCHEMA_CHECK", "RELATIONAL_INTEGRITY")
                     or row["result_value"] == "PASS"))

    def review(self, row: dict, loc: str, *, domain: bool = False) -> None:
        status, person, reference = (("independent_review_status", "independent_signoff_by", "independent_signoff_reference")
                                     if domain else ("review_status", "reviewer", "review_reference"))
        if row[status] == "APPROVED":
            self.require(bool(row[person]) and bool(row[reference]), "signoff", loc,
                         "APPROVED requires named independent reviewer and reference")
        self.add("NOT_CHECKED", "review_independence", loc, "Identity/independence and sign-off content need external review")

    def evidence(self, rows: list[dict]) -> dict:
        known = {r["evidence_id"]: r for r in rows}
        partitions = defaultdict(list)
        for row in rows:
            loc = row["evidence_id"]
            metric = row["metric_type"]
            self.review(row, loc)
            computed = row["evidence_kind"] in ("RAW_OBSERVATION", "COMPUTED_EVIDENCE")
            if computed:
                self.require(row["split"] == "TRAIN", "split", loc, "Observed/computed evidence must use pinned TRAIN")
            if row["evidence_status"] == "VERIFIED":
                self.require(bool(row["artifact_path"]) and (not computed or bool(row["script_path"]))
                             and row["evidence_kind"] not in ("BUSINESS_INFERENCE", "UNVERIFIED_ASSUMPTION"),
                             "provenance", loc, "VERIFIED needs appropriate provenance; inference is not verification")
            if row["semantic_check_status"] == "PASS":
                self.require(row["review_status"] == "APPROVED" and bool(row["review_reference"]),
                             "semantic_declaration", loc, "Semantic PASS requires independent review reference")
            if row["justification_evidence_id"]:
                self.refs(row["justification_evidence_id"], known, loc)
            if row["null_handling_mode"] == "EXPLICIT_ZERO_FILL_WITH_FLAG":
                refs = self.refs(row["justification_evidence_id"], known, loc, required=True)
                self.require(loc not in refs, "zero_fill", loc, "Justification must not be self-reference")
            if metric in ("COUNT", "PROPORTION", "DISTRIBUTION_STAT"):
                result = self.number(row["result_value"], loc, integer=metric == "COUNT")
                if metric == "COUNT":
                    self.require(row["result_unit"] == "COUNT", "unit", loc, "COUNT requires COUNT unit; no subset assumption")
                elif metric == "PROPORTION":
                    n = self.number(row["numerator"], loc, integer=True)
                    d = self.number(row["denominator"], loc, integer=True)
                    self.require(row["result_unit"] in ("FRACTION", "PERCENT"), "unit", loc, "FRACTION or PERCENT required")
                    valid = n is not None and d is not None and d > 0 and n <= d
                    self.require(valid, "proportion_bounds", loc, "0 <= numerator <= denominator; denominator > 0")
                    if valid and result is not None:
                        expected = n / d * (100 if row["result_unit"] == "PERCENT" else 1)
                        self.require(abs(expected - result) <= TOLERANCE, "proportion_arithmetic", loc, "Absolute tolerance 1e-6 in result unit")
                else:
                    sample = self.number(row["sample_size"], loc, integer=True)
                    self.require(sample is not None and sample > 0, "sample_size", loc, "Distribution requires sample_size > 0")
            elif metric in ("SCHEMA_CHECK", "RELATIONAL_INTEGRITY"):
                self.require(row["result_unit"] == "STATUS" and row["result_value"] in ("PASS", "FAIL", "NOT_CHECKED"),
                             "metric_status", loc, "Check metrics use STATUS with PASS/FAIL/NOT_CHECKED")
            group = row["partition_group_id"]
            fields = ("partition_member_id", "partition_coverage_status", "partition_expected_members", "population_count")
            if group:
                self.require(metric == "COUNT" and all(row[k] for k in (*fields, "null_or_excluded_count")),
                             "partition_schema", loc, "Partition requires COUNT, member/coverage/expected/population/excluded")
                partitions[group].append(row)
            elif any(row[k] for k in fields):
                self.add("FAIL", "partition_schema", loc, "Partition fields require group ID")
        for group, members in partitions.items():
            self.partition(group, members)
        return known

    def partition(self, group: str, rows: list[dict]) -> None:
        same = ("domain_id", "claim_id", "split", "population_id", "population_definition", "grain",
                "partition_coverage_status", "partition_expected_members", "population_count", "null_or_excluded_count")
        consistent = all(len({r[k] for r in rows}) == 1 for k in same)
        unique = len({r["partition_member_id"] for r in rows}) == len(rows)
        self.require(consistent and unique, "partition_identity", group, "One population and unique members per partition")
        first = rows[0]
        if first["partition_coverage_status"] != "COMPLETE":
            self.add("NOT_CHECKED", "partition_arithmetic", group, "Partial partition cannot prove complete sum")
            return
        values = [self.number(r["result_value"], group, integer=True) for r in rows]
        total = self.number(first["population_count"], group, integer=True)
        missing = self.number(first["null_or_excluded_count"], group, integer=True)
        expected = self.number(first["partition_expected_members"], group, integer=True)
        if all(v is not None for v in [*values, total, missing, expected]):
            self.require(consistent and unique and expected == len(rows) and sum(values) + missing == total,
                         "partition_arithmetic", group, "Sum of members + excluded once = population; declared member count matches")

    def gates(self, row: dict, evidence: dict | None = None) -> None:
        loc = row["domain_id"]
        self.review(row, loc, domain=True)
        completed = row["research_status"] == "RESEARCH_COMPLETED"
        if completed or row["research_status"] == "RESEARCH_BLOCKED_WITH_EVIDENCE":
            self.require(bool(row["report_reference"]), "research_report", loc, "Research decision needs bounded report")
        declared = row["unresolved_critical_major_count"]
        if completed and declared:
            count = self.number(declared, loc, integer=True)
            self.require(count == 0, "completion", loc, "Completion cannot retain blocking CRITICAL/MAJOR")
        reference = row["issue_register_reference"]
        if not reference:
            self.add("NOT_CHECKED", "issue_reconciliation", loc, "No structured issue register; even declared zero is unverified")
            return
        issues = self.read(Path(reference), ISSUE_FILE, loc, allow_empty=True)
        count = sum(r["status"] == "OPEN" and r["severity"] in ("CRITICAL", "MAJOR")
                    and r["blocks_main_conclusion"] == "YES" for r in issues)
        self.require(bool(declared) and declared == str(count), "issue_reconciliation", loc,
                     "Declared count must equal open CRITICAL/MAJOR issues blocking main conclusion")
        self.require(not completed or count == 0, "completion", loc, "Open blocking issues prevent completion")
        for issue in issues:
            if issue["status"] in ("RESOLVED", "WITHDRAWN"):
                self.require(bool(issue["resolution_reference"]), "issue_resolution", issue["issue_id"], "Resolution/withdrawal needs evidence")
            if evidence is not None:
                self.refs(issue["evidence_ids"], evidence, issue["issue_id"])
            elif issue["evidence_ids"]:
                self.add("NOT_CHECKED", "issue_evidence", issue["issue_id"], "Domain evidence not loaded in template mode")

    def candidates(self, rows: list[dict], inventory: dict, evidence: dict) -> None:
        for row in rows:
            loc = row["candidate_id"]
            self.review(row, loc)
            sources = self.refs(row["inventory_ids"], inventory, loc, required=True)
            refs = self.refs(row["evidence_ids"], evidence, loc)
            if refs:
                self.require(any(evidence[i]["claim_id"] == row["claim_id"] for i in refs),
                             "claim_reference", loc, "At least one evidence record supports declared claim ID")
            if row["decision"] != "ADD":
                self.require(bool(row["champion_reference"]) or row["decision"] == "BLOCKED",
                             "champion_reference", loc, "Existing feature decisions require Champion lineage")
            if row["experiment_gate"] == "ELIGIBLE":
                valid = row["pit_status"] == row["semantic_check_status"] == "PASS"
                valid = valid and row["review_status"] == "APPROVED" and bool(refs) and bool(sources)
                valid = valid and not row["blockers"] and row["decision"] not in ("DROP", "BLOCKED")
                valid = valid and all(self.usable_evidence(evidence[i])
                                      and evidence[i]["semantic_check_status"] == "PASS" for i in refs)
                valid = valid and all(all(inventory[i][k] == "PASS" for k in
                                         ("pit_status", "t0_availability", "semantic_check_status"))
                                     and (inventory[i]["depth"] != "2" or inventory[i]["fanout_status"] == "PASS") for i in sources)
                self.require(valid, "eligibility", loc, "ELIGIBLE requires evidence, independent review and all source/PIT gates")
            if row["experiment_gate"] != "ELIGIBLE":
                self.require(bool(row["blockers"]), "blockers", loc, "Record unresolved conditions/blockers")
            if row["pit_status"] == "BLOCKED" or row["semantic_check_status"] == "BLOCKED" or row["decision"] in ("DROP", "BLOCKED"):
                self.require(row["experiment_gate"] == "BLOCKED", "blocked_candidate", loc, "Blocked/dropped candidates cannot enter experiments")

    def validate(self, *, template_only: bool = False, domain: str | None = None) -> dict:
        shared = Path(BASE) / "_shared"
        registry = self.read(shared / REGISTRY_FILE, REGISTRY_FILE)
        self.require({r["domain_id"] for r in registry} == set(DOMAINS), "domain_registry", REGISTRY_FILE, "Exactly D01-D08 required")
        if template_only:
            for name in (INVENTORY_FILE, EVIDENCE_FILE, CANDIDATE_FILE):
                rows = self.read(shared / "templates" / name, name, allow_empty=True)
                self.require(not rows, "template_empty", name, "Shared templates contain headers only, no invented evidence")
            for name in MARKDOWN_FILES:
                self.markdown(shared / "templates" / name, name)
            for name in ("RESEARCH_PROTOCOL.md", "EVIDENCE_RULES.md"):
                self.path((shared / name).as_posix(), name)
            for row in registry:
                self.gates(row)
            self.add("NOT_CHECKED", "domain_validation", "templates", "Template checks do not validate domain research")
        else:
            selected = next((r for r in registry if r["domain_id"] == domain), None)
            if selected is None:
                self.add("FAIL", "domain", str(domain), "Domain registry row missing")
            elif selected["migration_status"] != "NATIVE":
                self.gates(selected)
                self.add("NOT_CHECKED", "migration", str(domain), "No native BRRP package; legacy findings not revalidated")
            else:
                folder = Path(BASE) / str(domain)
                inventory_rows = self.read(folder / INVENTORY_FILE, INVENTORY_FILE, domain)
                evidence = self.evidence(self.read(folder / EVIDENCE_FILE, EVIDENCE_FILE, domain))
                for row in inventory_rows:
                    loc = row["inventory_id"]
                    declared_pass = any(row[k] == "PASS" for k in ("pit_status", "t0_availability", "semantic_check_status", "fanout_status"))
                    refs = self.refs(row["evidence_ids"], evidence, loc, required=declared_pass)
                    if declared_pass:
                        self.require(any(self.usable_evidence(evidence[i]) for i in refs),
                                     "source_gate_evidence", loc, "Source PASS declarations need reviewed verified evidence")
                    if row["depth"] == "2":
                        self.require(bool(row["aggregation_path"]), "aggregation_path", loc, "Depth 2 requires explicit path to case_id")
                candidates = self.read(folder / CANDIDATE_FILE, CANDIDATE_FILE, domain, allow_empty=True)
                self.candidates(candidates, {r["inventory_id"]: r for r in inventory_rows}, evidence)
                for name in MARKDOWN_FILES:
                    self.markdown(folder / name, name)
                self.gates(selected, evidence)
                gates = {r["experiment_gate"] for r in candidates}
                summary = next(iter(gates)) if len(gates) == 1 else "CONDITIONAL" if gates else "BLOCKED"
                self.require(selected["experiment_gate_summary"] == summary, "experiment_summary", str(domain),
                             "Summary is aggregate only; never grants individual eligibility or execution authorization")
        for check in ("predicate_matches_claim", "business_semantics", "partition_disjoint_exhaustive", "pit_validity", "aggregation_meaning"):
            self.add("NOT_CHECKED", check, domain or "templates", "Requires independent evidence content review; file existence/arithmetic do not prove this")
        failures = sum(f.status == "FAIL" for f in self.findings)
        # No overall domain PASS: the tool cannot establish semantics/PIT or authorize execution.
        return {"protocol_version": "1.1", "mode": "template-only" if template_only else "domain",
                "domain": domain, "automated_status": "FAIL" if failures else "PASS",
                "domain_status": "FAIL" if failures else "NOT_CHECKED",
                "experiment_authorized": False,
                "counts": {s: sum(f.status == s for f in self.findings) for s in ("PASS", "FAIL", "NOT_CHECKED")},
                "findings": [asdict(f) for f in self.findings]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template-only", action="store_true")
    mode.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    result = Validator(args.repo_root).validate(template_only=args.template_only, domain=args.domain)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 1 if result["automated_status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
