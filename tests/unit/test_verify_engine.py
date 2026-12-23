import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("verify_under_test", REPO_ROOT / "scripts" / "verify.py")
vf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vf)

FREEZE = ["pkg==1"]
OK = ["{python}", "-c", "print('hello')"]


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "a.py").write_text("a", encoding="utf-8")
    (tmp_path / "t.py").write_text("t", encoding="utf-8")
    return tmp_path


def run(repo, checks, bundle=()):
    return vf.run_checks(checks, repo, repo / "logs", ["a.py"], bundle, freeze_lines=FREEZE)


def test_records_fields_and_log(repo):  # AC-P1-05
    ev = run(repo, [{"check_id": "ok", "command": OK}, {"check_id": "bad", "command": ["{python}", "-c", "import sys; sys.exit(3)"]}])
    ok, bad = ev["checks"]
    assert (ok["status"], ok["exit_code"]) == ("PASS", 0)
    assert (bad["status"], bad["exit_code"]) == ("FAIL", 3)
    for rec in (ok, bad):
        assert {"command", "cwd", "interpreter", "started_at_utc", "finished_at_utc", "duration_sec"} <= set(rec)
        assert hashlib.sha256(Path(rec["raw_log_path"]).read_bytes()).hexdigest() == rec["raw_log_sha256"]
    assert "hello" in Path(ok["raw_log_path"]).read_text(encoding="utf-8")
    assert (ev["overall_status"], ev["exit_code"]) == ("FAIL", 1)


def test_skip_and_not_run_semantics(repo):
    ev = run(repo, [{"check_id": "s1", "command": OK, "skip": True, "allow_skip_reason": "no data", "required": False},
                    {"check_id": "s2", "command": OK, "skip": True, "required": False}])
    assert [c["status"] for c in ev["checks"]] == ["SKIP", "NOT_RUN"]
    assert ev["overall_status"] == "PASS"  # only non-required checks were skipped
    ev = run(repo, [{"check_id": "s3", "command": OK, "skip": True}])
    assert ev["checks"][0]["status"] == "NOT_RUN" and ev["exit_code"] != 0


def test_launch_error_is_blocked(repo):
    ev = run(repo, [{"check_id": "nolaunch", "command": ["definitely-not-a-binary-xyz"]}])
    assert ev["checks"][0]["status"] == "BLOCKED" and ev["overall_status"] == "BLOCKED"


def test_unsafe_check_id_rejected(repo):
    with pytest.raises(ValueError):
        run(repo, [{"check_id": "../evil", "command": OK}])


def test_start_end_candidate_drift_blocks(repo):  # N-P1-03
    code = f"open({str(repo / 'a.py')!r}, 'a').write('x')"
    ev = run(repo, [{"check_id": "mutate", "command": ["{python}", "-c", code]}])
    assert ev["checks"][0]["status"] == "PASS"
    assert ev["overall_status"] == "BLOCKED" and "candidate_digest" in ev["drift"] and ev["exit_code"] == 3


def test_test_bundle_drift_blocks(repo):
    code = f"open({str(repo / 't.py')!r}, 'a').write('x')"
    ev = run(repo, [{"check_id": "mutate", "command": ["{python}", "-c", code]}], bundle=["t.py"])
    assert ev["overall_status"] == "BLOCKED" and "test_bundle_digest" in ev["drift"]


def test_cli_run_checks(repo, capsys, monkeypatch):
    spec = repo / "checks.json"
    spec.write_text(json.dumps({"checks": [{"check_id": "ok", "command": OK}], "pinned_input_scope": ["a.py"]}), encoding="utf-8")
    monkeypatch.setattr(vf.ci, "pip_freeze_lines", lambda: FREEZE)  # avoid slow pip call
    rc = vf.main(["--run-checks", str(spec), "--repo-root", str(repo), "--log-dir", str(repo / "l"), "--actor-id", "x",
                  "--provenance-level", "DECLARED_ONLY"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["overall_status"] == "PASS" and out["provenance_level"] == "DECLARED_ONLY"
    # automated runs always self-declare, even when the flag is omitted
    assert vf.main(["--run-checks", str(spec), "--repo-root", str(repo), "--log-dir", str(repo / "l")]) == 0
    assert json.loads(capsys.readouterr().out)["provenance_level"] == "DECLARED_ONLY"


@pytest.mark.parametrize("level", ["HUMAN_ATTESTED", "VERIFIED_RUNTIME", "anything"])
def test_cli_run_checks_rejects_non_declared_provenance_level(repo, capsys, level):  # R1-02a
    spec = repo / "checks.json"
    spec.write_text(json.dumps({"checks": [{"check_id": "ok", "command": OK}], "pinned_input_scope": ["a.py"]}), encoding="utf-8")
    out = repo / "evidence.json"
    rc = vf.main(["--run-checks", str(spec), "--repo-root", str(repo), "--out", str(out), "--provenance-level", level])
    assert rc == 3 and not out.exists() and "rejected" in capsys.readouterr().err


# ---------------- gate validator ----------------

def mk_evidence(repo, name, actor):
    ev = run(repo, [{"check_id": f"{name}_ok", "command": OK}], bundle=["t.py"])
    assert ev["provenance_level"] == "DECLARED_ONLY"
    ev.update(actor_id=actor)
    return ev


@pytest.fixture
def bundle(repo):
    coder, tester = mk_evidence(repo, "coder", "coder-1"), mk_evidence(repo, "tester", "tester-1")
    digest, bdigest = tester["candidate_digest"], tester["test_bundle_digest"]
    return {
        "candidate_manifest": {"candidate_digest": digest, "round": 1, "prior_candidate_digest": None,
                               "authors": ["coder-1"], "remediators": []},
        "coder_evidence": coder, "tester_evidence": tester,
        "review_report": {"actor_id": "reviewer-1", "candidate_digest": digest, "test_bundle_digest": bdigest},
        "test_bundle_manifest": {"test_bundle_digest": bdigest},
        "provenance_attestation": {
            "provenance_level": "HUMAN_ATTESTED", "attested_by": "human-1",
            "candidate_digest": digest, "test_bundle_digest": bdigest,
            "roles": {"coder": "coder-1", "tester": "tester-1", "reviewer": "reviewer-1"}},
        "base_dir": repo,
    }


def gate(b):
    return vf.validate_evidence_and_gate(**b)


def codes(r):
    return {f["code"] for f in r["findings"]}


def test_gate_happy_path(bundle):
    assert gate(bundle) == {"status": "PASS", "exit_code": 0, "findings": []}


def test_gate_coder_test_bundle_none_allowed(bundle):
    bundle["coder_evidence"]["test_bundle_digest"] = "NONE"
    assert gate(bundle)["status"] == "PASS"


def test_missing_or_tampered_log(bundle):  # N-P1-01
    log = Path(bundle["tester_evidence"]["checks"][0]["raw_log_path"])
    log.write_text("tampered", encoding="utf-8")
    r = gate(bundle)
    assert r["status"] == "FAIL" and "LOG_TAMPERED" in codes(r)
    log.unlink()
    r = gate(bundle)
    assert r["status"] == "FAIL" and "LOG_MISSING" in codes(r)


def test_pass_with_nonzero_exit_code(bundle):  # N-P1-02
    bundle["coder_evidence"]["checks"][0]["exit_code"] = 1
    r = gate(bundle)
    assert r["status"] == "FAIL" and "EXIT_CODE_MISMATCH" in codes(r)


def test_required_check_states_block(bundle):
    for status in ("NOT_RUN", "BLOCKED"):
        b = copy.deepcopy(bundle)
        b["coder_evidence"]["checks"][0]["status"] = status
        r = gate(b)
        assert r["status"] == "BLOCKED" and "REQUIRED_NOT_PASS" in codes(r)
    b = copy.deepcopy(bundle)
    b["coder_evidence"]["checks"][0].update(status="SKIP", required=True)
    assert "UNJUSTIFIED_SKIP" in codes(gate(b))
    b["coder_evidence"]["checks"][0]["skip_reason"] = "justified"
    assert "UNJUSTIFIED_SKIP" not in codes(gate(b))


def test_evidence_internal_drift_blocks(bundle):
    bundle["coder_evidence"]["end_tuple"] = {**bundle["coder_evidence"]["end_tuple"], "candidate_digest": "other"}
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "DRIFT" in codes(r)


def test_candidate_digest_mismatch_blocks(bundle):
    bundle["review_report"]["candidate_digest"] = "0" * 64
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "CANDIDATE_DIGEST_MISMATCH" in codes(r)


def test_test_bundle_drift_between_tester_and_reviewer(bundle):  # N-P1-08
    bundle["review_report"]["test_bundle_digest"] = "f" * 64
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "TEST_BUNDLE_DIGEST_MISMATCH" in codes(r)


@pytest.mark.parametrize("reviewer,author_list", [("coder-1", []), ("tester-1", []), ("rem-1", ["rem-1"])])
def test_self_review_blocks(bundle, reviewer, author_list):  # N-P1-09
    bundle["review_report"]["actor_id"] = reviewer
    bundle["candidate_manifest"]["remediators"] = author_list
    if author_list:  # valid round-2 remediation candidate, so only SELF_REVIEW can be the reason
        _remediation(bundle, remediators=author_list)
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "SELF_REVIEW" in codes(r)


@pytest.mark.parametrize("claim", [None, "DECLARED_ONLY", "MISSING"])
def test_no_attestation_blocks(bundle, claim):  # N-P1-09
    bundle["provenance_attestation"] = None
    if claim:
        bundle["review_report"]["provenance_level"] = claim
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "PROVENANCE" in codes(r)


@pytest.mark.parametrize("claimer", ["coder_evidence", "tester_evidence", "review_report"])
@pytest.mark.parametrize("level", ["HUMAN_ATTESTED", "VERIFIED_RUNTIME"])
def test_self_claimed_provenance_without_attestation_blocks(bundle, claimer, level):  # R1-02b
    bundle["provenance_attestation"] = None
    bundle[claimer]["provenance_level"] = level
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "self_claimed_provenance_rejected" in codes(r)


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(provenance_level="DECLARED_ONLY"),
    lambda a: a.update(provenance_level="MISSING"),
    lambda a: a.update(attested_by=""),
    lambda a: a.pop("attested_by"),
    lambda a: a.update(candidate_digest="0" * 64),
    lambda a: a.update(test_bundle_digest="f" * 64),
    lambda a: a["roles"].update(reviewer="someone-else"),
    lambda a: a["roles"].pop("tester"),
    lambda a: a.pop("roles"),
])
def test_invalid_attestation_with_self_claims_blocks(bundle, mutate):  # R1-02b
    for key in ("coder_evidence", "tester_evidence", "review_report"):
        bundle[key]["provenance_level"] = "HUMAN_ATTESTED"
    mutate(bundle["provenance_attestation"])
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "self_claimed_provenance_rejected" in codes(r)


@pytest.mark.parametrize("level", ["HUMAN_ATTESTED", "VERIFIED_RUNTIME"])
def test_valid_attestation_passes_regardless_of_artifact_claims(bundle, level):  # R1-02b happy path
    bundle["provenance_attestation"]["provenance_level"] = level
    assert gate(bundle)["status"] == "PASS"
    bundle["review_report"]["provenance_level"] = "HUMAN_ATTESTED"  # consistent self-claim is harmless
    assert gate(bundle)["status"] == "PASS"


def test_empty_or_no_required_checks_block(bundle):  # R1-01
    for label in ("coder_evidence", "tester_evidence"):
        for mutate in (lambda ev: ev.update(checks=[]), lambda ev: ev.pop("checks"),
                       lambda ev: [c.update(required=False) for c in ev["checks"]]):
            b = copy.deepcopy(bundle)
            mutate(b[label])
            r = gate(b)
            assert r["status"] == "BLOCKED" and "missing_required_checks" in codes(r)


@pytest.mark.parametrize("mutate", [
    lambda m: m.pop("authors"),
    lambda m: m.update(authors=[]),
    lambda m: m.update(authors="coder-1"),
    lambda m: m.update(authors=[""]),
    lambda m: m.pop("remediators"),
    lambda m: m.update(remediators="rem-1"),
    lambda m: m.update(remediators=[1]),
])
def test_missing_contribution_record_blocks(bundle, mutate):  # R1-03
    mutate(bundle["candidate_manifest"])
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "missing_contribution_record" in codes(r)


def mk_prior(**over):
    """A self-consistent prior (round-1) candidate manifest: digest recomputed from its recorded per-file hashes."""
    files = {"scripts/a.py": {"sha256": "1" * 64, "bytes": 1, "status": "CLEAN"},
             "tests/b.py": {"sha256": "2" * 64, "bytes": 2, "status": "CLEAN"}}
    digest = hashlib.sha256("".join(f"{r}:{files[r]['sha256']}" + chr(10) for r in sorted(files)).encode()).hexdigest()
    m = {"kind": "candidate", "digest": digest, "candidate_digest": digest, "paths": sorted(files), "files": files,
         "round": 1, "prior_candidate_digest": None, "authors": ["coder-1"], "remediators": []}
    m.update(over)
    return m


def _remediation(b, remediators=("rem-1",)):
    prior = mk_prior()
    b["prior_candidate_manifest"] = prior
    b["candidate_manifest"].update(round=2, prior_candidate_digest=prior["candidate_digest"], remediators=list(remediators))
    b["review_report"]["round"] = 2


def test_remediation_empty_remediators_blocks(bundle):  # R1-03 Codex R2 reproducer
    _remediation(bundle, remediators=())
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "missing_remediators_on_remediation" in codes(r)


@pytest.mark.parametrize("mutate", [
    lambda b: b["candidate_manifest"].update(round=2, prior_candidate_digest=None),  # round>1, no handoff link
    lambda b: b["candidate_manifest"].update(round=2, prior_candidate_digest="abc"),  # malformed link
    lambda b: b["candidate_manifest"].update(round=2, prior_candidate_digest="g" * 64),  # non-hex link
    lambda b: b["candidate_manifest"].update(prior_candidate_digest="a" * 64, remediators=["rem-1"]),  # round 1 + prior
    lambda b: b["candidate_manifest"].update(remediators=["rem-1"]),  # round 1 + remediators, no prior
    lambda b: b["review_report"].update(round=2),  # round mismatch
    lambda b: b["review_report"].update(round=0),  # round mismatch
    lambda b: b["candidate_manifest"].update(round=0),
    lambda b: b["candidate_manifest"].update(round=True),
    lambda b: b["candidate_manifest"].update(round="2"),
    lambda b: (_remediation(b), b["candidate_manifest"].update(prior_candidate_digest=b["candidate_manifest"]["candidate_digest"])),
])
def test_unverified_remediation_round_blocks(bundle, mutate):  # R1-03
    mutate(bundle)
    r = gate(bundle)
    assert r["status"] == "BLOCKED" and "unverified_remediation_round" in codes(r)


def test_remediation_round_happy_path(bundle):  # R1-03
    _remediation(bundle)
    assert gate(bundle) == {"status": "PASS", "exit_code": 0, "findings": []}


def _prior_codes(b):
    r = gate(b)
    assert r["status"] == "BLOCKED", r
    return codes(r)


def test_prior_manifest_missing_blocks(bundle):  # R3: remediation without the prior manifest
    _remediation(bundle)
    del bundle["prior_candidate_manifest"]
    assert "unverified_remediation_round" in _prior_codes(bundle)


def test_prior_digest_well_formed_but_wrong_history_blocks(bundle):  # R3 Codex reproducer
    _remediation(bundle)
    bundle["candidate_manifest"]["prior_candidate_digest"] = "f" * 64
    assert "unverified_remediation_round" in _prior_codes(bundle)


@pytest.mark.parametrize("mutate", [
    lambda p: p["files"]["tests/b.py"].update(sha256="3" * 64),  # file hash edited, digest unchanged
    lambda p: p["files"].pop("tests/b.py"),  # file dropped
    lambda p: p["files"].update({"src/x.py": {"sha256": "4" * 64}}),  # file added
    lambda p: p.update(digest="f" * 64),  # digest field edited, candidate_digest unchanged
    lambda p: p.update(candidate_digest="f" * 64),  # candidate_digest edited
    lambda p: p.update(kind="test_bundle"),  # wrong identity: not a candidate manifest
    lambda p: p.pop("kind"),
    lambda p: p.pop("files"),
    lambda p: p.update(files="oops"),
    lambda p: p["files"].update({"tests/b.py": "not-a-dict"}),
    lambda p: p.update(round=2),  # prior must be an earlier round
    lambda p: p.update(round=True),
])
def test_prior_manifest_tampered_or_wrong_identity_blocks(bundle, mutate):  # R3
    _remediation(bundle)
    mutate(bundle["prior_candidate_manifest"])
    assert "unverified_remediation_round" in _prior_codes(bundle)


def test_prior_manifest_not_a_dict_blocks(bundle):  # R3
    _remediation(bundle)
    bundle["prior_candidate_manifest"] = ["not", "a", "manifest"]
    assert "unverified_remediation_round" in _prior_codes(bundle)


def test_prior_manifest_spec_identity_mismatch_blocks(bundle):  # R3: prior belongs to a different task/spec
    _remediation(bundle)
    bundle["candidate_manifest"]["spec_identity"] = {"path": "docs/handoffs/TASK-A.md", "sha256": "5" * 64}
    bundle["prior_candidate_manifest"]["spec_identity"] = {"path": "docs/handoffs/TASK-B.md", "sha256": "5" * 64}
    assert "unverified_remediation_round" in _prior_codes(bundle)
    del bundle["prior_candidate_manifest"]["spec_identity"]
    assert "unverified_remediation_round" in _prior_codes(bundle)
    bundle["prior_candidate_manifest"]["spec_identity"] = {"path": "docs/handoffs/TASK-A.md", "sha256": "6" * 64}
    assert gate(bundle)["status"] == "PASS"  # same spec path (spec content may be re-frozen): accepted


def test_prior_manifest_on_round_1_blocks(bundle):  # R3: nothing to remediate
    bundle["prior_candidate_manifest"] = mk_prior()
    assert "unverified_remediation_round" in _prior_codes(bundle)


def test_cli_validate_gate_exit_codes(bundle, tmp_path_factory, capsys):
    d = tmp_path_factory.mktemp("gate")
    files = {}
    for key in ("candidate_manifest", "coder_evidence", "tester_evidence", "review_report", "test_bundle_manifest",
                "provenance_attestation"):
        files[key] = d / f"{key}.json"
        files[key].write_text(json.dumps(bundle[key]), encoding="utf-8")
    argv = ["--validate-gate", "--base-dir", str(bundle["base_dir"]), "--candidate-manifest", str(files["candidate_manifest"]),
            "--coder-evidence", str(files["coder_evidence"]), "--tester-evidence", str(files["tester_evidence"]),
            "--review-report", str(files["review_report"]), "--test-bundle-manifest", str(files["test_bundle_manifest"])]
    assert vf.main(argv) == 3  # no attestation -> blocked
    assert vf.main(argv + ["--provenance-attestation", str(files["provenance_attestation"])]) == 0
    bundle["review_report"]["provenance_level"] = "HUMAN_ATTESTED"  # self-claim cannot substitute for the attestation
    files["review_report"].write_text(json.dumps(bundle["review_report"]), encoding="utf-8")
    assert vf.main(argv) == 3
    capsys.readouterr()


def test_engine_python_token_uses_current_interpreter(repo):
    ev = run(repo, [{"check_id": "interp", "command": OK}])
    assert ev["checks"][0]["interpreter"] == sys.executable == ev["checks"][0]["command"][0]


def test_cli_prior_candidate_manifest(bundle, tmp_path_factory, capsys):  # R3: source given as Human/CLI input
    _remediation(bundle)
    d = tmp_path_factory.mktemp("gate_r2")
    keys = ("candidate_manifest", "coder_evidence", "tester_evidence", "review_report", "test_bundle_manifest",
            "provenance_attestation", "prior_candidate_manifest")
    files = {k: d / f"{k}.json" for k in keys}
    for k in keys:
        files[k].write_text(json.dumps(bundle[k]), encoding="utf-8")
    argv = ["--validate-gate", "--base-dir", str(bundle["base_dir"]), "--candidate-manifest", str(files["candidate_manifest"]),
            "--coder-evidence", str(files["coder_evidence"]), "--tester-evidence", str(files["tester_evidence"]),
            "--review-report", str(files["review_report"]), "--test-bundle-manifest", str(files["test_bundle_manifest"]),
            "--provenance-attestation", str(files["provenance_attestation"])]
    assert vf.main(argv) == 3  # round 2 without the prior manifest
    assert vf.main(argv + ["--prior-candidate-manifest", str(files["prior_candidate_manifest"])]) == 0
    capsys.readouterr()
