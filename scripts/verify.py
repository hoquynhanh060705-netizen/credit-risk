"""Lightweight verification engine + evidence/governance gate validator (TASK-AI-ENG-P1-SLICE-01).

Run:      verify.py --run-checks checks.json --out evidence.json [--log-dir DIR] [--actor-id X]  (always DECLARED_ONLY)
Validate: verify.py --validate-gate --candidate-manifest F --coder-evidence F --tester-evidence F --review-report F
          --provenance-attestation F   (external HUMAN_ATTESTED / VERIFIED_RUNTIME record; required to PASS)
          [--prior-candidate-manifest F]   (required when the candidate is a remediation round > 1)
Exit codes: PASS=0, FAIL=1, NOT_RUN=2, BLOCKED=3. Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_identity as ci  # noqa: E402

EXIT_CODES = {"PASS": 0, "FAIL": 1, "NOT_RUN": 2, "BLOCKED": 3}
TRUSTED_PROVENANCE = {"VERIFIED_RUNTIME", "HUMAN_ATTESTED"}
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_one(check: dict, repo_root: Path, log_dir: Path) -> dict:
    cid = check["check_id"]
    if not _SAFE_ID.match(cid):
        raise ValueError(f"unsafe check_id: {cid!r}")
    command = [sys.executable if tok == "{python}" else tok for tok in check["command"]]
    rec = {"check_id": cid, "command": command, "cwd": str(repo_root), "interpreter": sys.executable,
           "required": check.get("required", True), "started_at_utc": _now(), "finished_at_utc": None,
           "duration_sec": 0.0, "exit_code": None, "status": "NOT_RUN", "raw_log_path": None, "raw_log_sha256": None}
    if check.get("skip"):
        reason = (check.get("allow_skip_reason") or "").strip()
        # SKIP only when explicitly justified; an unjustified skip is just "not run".
        rec["status"], rec["skip_reason"] = ("SKIP", reason) if reason else ("NOT_RUN", None)
        rec["finished_at_utc"] = _now()
        return rec
    log_path = log_dir / f"{cid}.log"
    t0 = perf_counter()
    try:
        proc = subprocess.run(command, cwd=repo_root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=check.get("timeout_sec"), check=False)
        output, rec["exit_code"] = proc.stdout, proc.returncode
        rec["status"] = "PASS" if proc.returncode == 0 else "FAIL"
    except subprocess.TimeoutExpired as exc:
        output, rec["status"] = (exc.stdout or b"") + b"\n[TIMEOUT]\n", "FAIL"
    except OSError as exc:  # command could not even be launched
        output, rec["status"] = f"[LAUNCH ERROR] {exc}\n".encode("utf-8"), "BLOCKED"
    rec["duration_sec"] = round(perf_counter() - t0, 3)
    rec["finished_at_utc"] = _now()
    log_path.write_bytes(output)
    rec["raw_log_path"] = str(log_path)
    rec["raw_log_sha256"] = hashlib.sha256(output).hexdigest()
    return rec


def run_checks(checks, repo_root, log_dir, pinned_input_scope, test_bundle_paths=(), spec_path=None,
               freeze_lines=None) -> dict:
    """Run checks sequentially; BLOCKED if the verification tuple drifts between start and end."""
    root, logs = Path(repo_root).resolve(), Path(log_dir)
    logs.mkdir(parents=True, exist_ok=True)

    def snapshot() -> dict:
        return {**ci.compute_verification_tuple(root, pinned_input_scope, test_bundle_paths, spec_path,
                                                freeze_lines=freeze_lines),
                "git_status_porcelain": ci.git_status_porcelain(root)}

    start = snapshot()
    results = [_run_one(c, root, logs) for c in checks]
    end = snapshot()
    keys = ("candidate_digest", "test_bundle_digest", "spec_identity", "dependency_identity")
    drift = [k for k in keys if start[k] != end[k]]

    required = [r for r in results if r["required"]]
    statuses = {r["status"] for r in required}
    if drift or "BLOCKED" in statuses:
        overall = "BLOCKED"
    elif "FAIL" in statuses:
        overall = "FAIL"
    elif statuses & {"NOT_RUN", "SKIP"}:
        overall = "NOT_RUN"
    else:
        overall = "PASS"
    # Automated runs can only ever self-declare; trust comes from an external provenance_attestation (see gate).
    return {"overall_status": overall, "exit_code": EXIT_CODES[overall], "drift": drift, "checks": results,
            "provenance_level": "DECLARED_ONLY", "start_tuple": start, "end_tuple": end,
            "candidate_digest": end["candidate_digest"], "test_bundle_digest": end["test_bundle_digest"]}


def _resolve(base_dir, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else Path(base_dir) / path


def _str_list(v, allow_empty: bool) -> bool:
    return isinstance(v, list) and (allow_empty or bool(v)) and all(isinstance(x, str) and x.strip() for x in v)


def _attestation_problems(att, manifest: dict, coder_ev: dict, tester_ev: dict, review: dict) -> list[str]:
    """Why `att` (external provenance attestation) does not validly cover this candidate/bundle/roles; [] = valid."""
    if not isinstance(att, dict):
        return ["provenance_attestation missing"]
    problems = []
    if att.get("provenance_level") not in TRUSTED_PROVENANCE:
        problems.append(f"provenance_level={att.get('provenance_level')!r} not in {sorted(TRUSTED_PROVENANCE)}")
    by = att.get("attested_by")
    if not (isinstance(by, str) and by.strip()):
        problems.append("attested_by missing/empty")
    for key, expected in (("candidate_digest", manifest.get("candidate_digest")),
                          ("test_bundle_digest", tester_ev.get("test_bundle_digest"))):
        if not att.get(key) or att[key] != expected:
            problems.append(f"{key} does not match")
    roles, actual = att.get("roles"), {"coder": coder_ev.get("actor_id"), "tester": tester_ev.get("actor_id"),
                                       "reviewer": review.get("actor_id")}
    if not isinstance(roles, dict) or any(not v or roles.get(k) != v for k, v in actual.items()):
        problems.append(f"roles do not match actor ids {actual}")
    return problems


def _prior_manifest_problems(prior, current: dict, cand_round: int) -> list[str]:
    """Why `prior` is not the verified predecessor manifest of `current`; [] = valid.
    The prior candidate's files were legitimately edited by the remediation, so it cannot be re-hashed from the
    working tree (ci.verify_manifest); instead its digest is recomputed from the per-file hashes it recorded
    (same algorithm as ci.compute_file_set_digest) and must be bound to current.prior_candidate_digest."""
    if not isinstance(prior, dict):
        return ["prior candidate manifest missing or not a JSON object"]
    problems = []
    if prior.get("kind") != "candidate":
        problems.append(f"prior manifest kind={prior.get('kind')!r}, expected 'candidate'")
    files = prior.get("files")
    if not isinstance(files, dict) or not files or not all(
            isinstance(v, dict) and isinstance(v.get("sha256"), str) for v in files.values()):
        problems.append("prior manifest 'files' missing/malformed; cannot recompute its digest")
    else:
        lines = "".join(f"{r}:{files[r]['sha256']}\n" for r in sorted(files))
        recomputed = hashlib.sha256(lines.encode("utf-8")).hexdigest()
        if prior.get("digest") != recomputed or prior.get("candidate_digest") != recomputed:
            problems.append("prior manifest tampered: digest/candidate_digest do not match its recorded file hashes")
    if str(prior.get("candidate_digest", "")).lower() != str(current.get("prior_candidate_digest", "")).lower():
        problems.append("prior manifest candidate_digest != current prior_candidate_digest")
    prior_round = prior.get("round")
    if prior_round is not None and not (isinstance(prior_round, int) and not isinstance(prior_round, bool)
                                        and 1 <= prior_round < cand_round):
        problems.append(f"prior manifest round={prior_round!r} must be an integer earlier than round {cand_round}")
    cur_spec = current.get("spec_identity")
    if isinstance(cur_spec, dict):
        prior_spec = prior.get("spec_identity")
        if not (isinstance(prior_spec, dict) and prior_spec.get("path") == cur_spec.get("path")):
            problems.append("prior manifest spec_identity path differs from current (different task/spec)")
    return problems


def validate_evidence_and_gate(candidate_manifest: dict, coder_evidence: dict, tester_evidence: dict,
                               review_report: dict, test_bundle_manifest: dict | None = None,
                               base_dir=".", provenance_attestation: dict | None = None,
                               prior_candidate_manifest: dict | None = None) -> dict:
    """Return {"status": PASS|FAIL|BLOCKED, "findings": [{"status", "code", "message"}]}."""
    findings: list[dict] = []

    def add(status: str, code: str, msg: str) -> None:
        findings.append({"status": status, "code": code, "message": msg})

    # 1. per-evidence: raw logs, exit codes, required-check states, drift
    for label, ev in (("coder", coder_evidence), ("tester", tester_evidence)):
        checks = ev.get("checks")
        if not isinstance(checks, list) or not any(isinstance(c, dict) and c.get("required", True) for c in checks):
            add("BLOCKED", "missing_required_checks", f"{label}: evidence needs a non-empty checks list with >=1 required check")
        start, end = ev.get("start_tuple"), ev.get("end_tuple")
        if start is not None and end is not None and any(
                start.get(k) != end.get(k) for k in ("candidate_digest", "test_bundle_digest")):
            add("BLOCKED", "DRIFT", f"{label}: start/end verification tuple drifted")
        if ev.get("overall_status") not in (None, "PASS"):
            add("BLOCKED" if ev["overall_status"] == "BLOCKED" else "FAIL", "OVERALL_NOT_PASS",
                f"{label}: overall_status={ev['overall_status']}")
        for chk in (c for c in (checks if isinstance(checks, list) else []) if isinstance(c, dict)):
            cid, status = chk.get("check_id", "?"), chk.get("status")
            if status in ("PASS", "FAIL"):
                log = chk.get("raw_log_path")
                if not log or not chk.get("raw_log_sha256"):
                    add("FAIL", "LOG_MISSING", f"{label}/{cid}: no raw_log_path/raw_log_sha256")
                else:
                    lp = _resolve(base_dir, log)
                    if not lp.is_file():
                        add("FAIL", "LOG_MISSING", f"{label}/{cid}: raw log not found: {log}")
                    elif hashlib.sha256(lp.read_bytes()).hexdigest() != chk["raw_log_sha256"]:
                        add("FAIL", "LOG_TAMPERED", f"{label}/{cid}: raw log sha256 mismatch")
            if status == "PASS" and chk.get("exit_code") != 0:
                add("FAIL", "EXIT_CODE_MISMATCH", f"{label}/{cid}: PASS but exit_code={chk.get('exit_code')}")
            if chk.get("required", True):
                if status == "FAIL":
                    add("FAIL", "REQUIRED_FAILED", f"{label}/{cid}: required check FAIL")
                elif status in ("NOT_RUN", "BLOCKED"):
                    add("BLOCKED", "REQUIRED_NOT_PASS", f"{label}/{cid}: required check {status}")
                elif status == "SKIP" and not (chk.get("skip_reason") or chk.get("allow_skip_reason") or "").strip():
                    add("BLOCKED", "UNJUSTIFIED_SKIP", f"{label}/{cid}: required check SKIP without reason")
                elif status not in ("PASS", "SKIP"):
                    add("BLOCKED", "UNKNOWN_STATUS", f"{label}/{cid}: unknown status {status!r}")

    # 2. identity consistency across artifacts
    cand = {n: d.get("candidate_digest") for n, d in (("candidate_manifest", candidate_manifest),
            ("coder_evidence", coder_evidence), ("tester_evidence", tester_evidence), ("review_report", review_report))}
    if None in cand.values() or len(set(cand.values())) != 1:
        add("BLOCKED", "CANDIDATE_DIGEST_MISMATCH", f"candidate_digest differs or missing: {cand}")
    bundle = {"tester_evidence": tester_evidence.get("test_bundle_digest"),
              "review_report": review_report.get("test_bundle_digest")}
    if test_bundle_manifest is not None:
        bundle["test_bundle_manifest"] = test_bundle_manifest.get("test_bundle_digest")
    if None in bundle.values() or len(set(bundle.values())) != 1:  # coder evidence may legitimately be NONE
        add("BLOCKED", "TEST_BUNDLE_DIGEST_MISMATCH", f"test_bundle_digest differs or missing: {bundle}")

    # 3. independence: no self-review
    coder, tester, reviewer = (d.get("actor_id") for d in (coder_evidence, tester_evidence, review_report))
    authors, remediators = candidate_manifest.get("authors"), candidate_manifest.get("remediators")
    if not _str_list(authors, allow_empty=False) or not _str_list(remediators, allow_empty=True):
        add("BLOCKED", "missing_contribution_record",
            "candidate_manifest needs non-empty 'authors' and a 'remediators' list of strings (re-freeze with --authors/--remediators)")
    # R1-03: a remediation round must declare who remediated; round/handoff link must be well-formed
    cand_round, prior_digest = candidate_manifest.get("round", 1), candidate_manifest.get("prior_candidate_digest")
    review_round = review_report.get("round")
    round_ok = isinstance(cand_round, int) and not isinstance(cand_round, bool) and cand_round >= 1
    if not round_ok:
        add("BLOCKED", "unverified_remediation_round", f"invalid round number in candidate_manifest: {cand_round!r}")
    elif review_round is not None and cand_round != review_round:
        add("BLOCKED", "unverified_remediation_round", f"round mismatch: candidate={cand_round}, review={review_round}")
    review_gt1 = isinstance(review_round, int) and not isinstance(review_round, bool) and review_round > 1
    if round_ok:
        if cand_round > 1 or review_gt1:
            if not (isinstance(prior_digest, str) and len(prior_digest) == 64
                    and all(c in "0123456789abcdefABCDEF" for c in prior_digest)):
                add("BLOCKED", "unverified_remediation_round",
                    f"round {cand_round} declared without valid 64-char prior_candidate_digest handoff link")
            elif prior_digest.lower() == str(candidate_manifest.get("candidate_digest", "")).lower():
                add("BLOCKED", "unverified_remediation_round", "prior_candidate_digest cannot equal current candidate_digest")
            else:  # R3: the link must resolve to a verified prior manifest, not just be well-formed hex
                for problem in _prior_manifest_problems(prior_candidate_manifest, candidate_manifest, cand_round):
                    add("BLOCKED", "unverified_remediation_round", problem)
        elif prior_digest:
            add("BLOCKED", "unverified_remediation_round", "round 1 candidate cannot specify prior_candidate_digest")
        if cand_round == 1 and not review_gt1 and prior_candidate_manifest is not None:
            add("BLOCKED", "unverified_remediation_round", "prior candidate manifest supplied for a round 1 candidate")
    is_remediation = (round_ok and cand_round > 1) or bool(prior_digest) or review_gt1
    if _str_list(remediators, allow_empty=True):  # malformed lists are already reported above
        if is_remediation and not remediators:
            add("BLOCKED", "missing_remediators_on_remediation",
                f"round {cand_round} is a remediation round; 'remediators' must be a non-empty list of actors")
        elif not is_remediation and remediators:
            add("BLOCKED", "unverified_remediation_round",
                "round 1 candidate without prior_candidate_digest cannot specify remediators")
    if not (coder and tester and reviewer):
        add("BLOCKED", "ACTOR_MISSING", "coder/tester/reviewer actor_id must all be present")
    else:
        implementers = (set(authors) if _str_list(authors, False) else set()) | (
            set(remediators) if _str_list(remediators, True) else set())
        if reviewer in implementers or reviewer == coder or reviewer == tester or coder == tester:
            add("BLOCKED", "SELF_REVIEW",
                f"roles not independent (coder={coder}, tester={tester}, reviewer={reviewer}, implementers={sorted(implementers)})")

    # 4. provenance (B2): trust only comes from an external attestation; self-claims inside artifacts never count
    problems = _attestation_problems(provenance_attestation, candidate_manifest, coder_evidence, tester_evidence, review_report)
    if problems:
        claimed = [lbl for lbl, d in (("coder", coder_evidence), ("tester", tester_evidence), ("reviewer", review_report))
                   if d.get("provenance_level") in TRUSTED_PROVENANCE]
        if claimed:
            add("BLOCKED", "self_claimed_provenance_rejected",
                f"{claimed} self-claim a trusted provenance_level without a valid provenance_attestation: {problems}")
        else:
            add("BLOCKED", "PROVENANCE", f"no valid provenance_attestation (artifacts are DECLARED_ONLY/MISSING): {problems}")

    statuses = {f["status"] for f in findings}
    status = "BLOCKED" if "BLOCKED" in statuses else "FAIL" if "FAIL" in statuses else "PASS"
    return {"status": status, "exit_code": EXIT_CODES[status], "findings": findings}


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-checks", metavar="CHECKS_JSON",
                      help='{"checks":[{check_id,command,required,allow_skip_reason,skip}],"pinned_input_scope":[],'
                           '"test_bundle_paths":[],"spec_path":""}; "{python}" in a command = current interpreter')
    mode.add_argument("--validate-gate", action="store_true")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--log-dir", default="verify_logs")
    ap.add_argument("--out")
    ap.add_argument("--actor-id")
    ap.add_argument("--provenance-level", help="only DECLARED_ONLY is accepted; anything else fails closed")
    ap.add_argument("--provenance-attestation", help="external attestation JSON for --validate-gate")
    ap.add_argument("--candidate-manifest")
    ap.add_argument("--coder-evidence")
    ap.add_argument("--tester-evidence")
    ap.add_argument("--review-report")
    ap.add_argument("--test-bundle-manifest")
    ap.add_argument("--prior-candidate-manifest", help="--validate-gate: prior-round candidate manifest (remediation rounds)")
    ap.add_argument("--base-dir", default=".")
    args = ap.parse_args(argv)

    if args.run_checks:
        if args.provenance_level not in (None, "DECLARED_ONLY"):  # fail closed: automated runs cannot self-attest
            print(f"BLOCKED: --provenance-level {args.provenance_level!r} rejected; --run-checks is DECLARED_ONLY",
                  file=sys.stderr)
            return EXIT_CODES["BLOCKED"]
        spec = _load(args.run_checks)
        result = run_checks(spec["checks"], args.repo_root, args.log_dir, spec.get("pinned_input_scope", []),
                            spec.get("test_bundle_paths", []), spec.get("spec_path"))
        if args.actor_id:
            result["actor_id"] = args.actor_id
        code = result["exit_code"]
    else:
        required = (args.candidate_manifest, args.coder_evidence, args.tester_evidence, args.review_report)
        if not all(required):
            ap.error("--validate-gate needs --candidate-manifest --coder-evidence --tester-evidence --review-report")
        result = validate_evidence_and_gate(
            _load(args.candidate_manifest), _load(args.coder_evidence), _load(args.tester_evidence),
            _load(args.review_report), _load(args.test_bundle_manifest) if args.test_bundle_manifest else None,
            args.base_dir, _load(args.provenance_attestation) if args.provenance_attestation else None,
            _load(args.prior_candidate_manifest) if args.prior_candidate_manifest else None)
        code = result["exit_code"]
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
