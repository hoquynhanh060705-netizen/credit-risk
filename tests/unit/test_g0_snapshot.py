"""T0: G0 snapshot / restore / verify-state and the G0 -> DEC-EXP-019 -> gate sequence (PLAN V3 §2.7, R05, R2-01).

All tests use throw-away Git repositories under tmp_path; the real repository is never touched.
"""

from __future__ import annotations

import importlib.util
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "g0_snapshot_working_tree.py"
_spec = importlib.util.spec_from_file_location("g0_snapshot", _SCRIPT)
g0 = importlib.util.module_from_spec(_spec)
sys.modules["g0_snapshot"] = g0
_spec.loader.exec_module(g0)

PLAN = "docs/plans/plan_gold_pit1_remediation.md"
DEC_BASE = "# Decisions\n\n## DEC-A - first\n- Status: ACCEPTED\n\n## DEC-B - second\n- Status: ACCEPTED\n"


def run(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=g0._GIT_ENV).stdout


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "work" / "repo"
    r.mkdir(parents=True)
    run(r, "init", "-q")
    for k, v in (("user.name", "t"), ("user.email", "t@t"), ("core.autocrlf", "false")):
        run(r, "config", k, v)
    for name in ("a.txt", "b.txt", "c.txt"):
        write(r / name, f"{name}-1\n")
    write(r / "DECISIONS.md", DEC_BASE)
    run(r, "add", ".")
    run(r, "commit", "-q", "-m", "init")
    return r


def snap(repo: Path, tmp_path: Path) -> Path:
    return g0.snapshot(repo, tmp_path / "bk", protected=())


def fingerprint(repo: Path) -> tuple:
    files = {p.name: p.read_bytes() for p in repo.iterdir() if p.is_file()}
    return run(repo, "status", "--porcelain=v2", "-z"), run(repo, "write-tree"), run(repo, "ls-files", "-s"), files


def staged_blob(repo: Path, name: str) -> bytes:
    return run(repo, "show", f":{name}")


def scramble(repo: Path, *names: str) -> None:
    """Unstage everything, then rewrite and re-stage only files the snapshot saved (restore never touches other files)."""
    run(repo, "reset", "-q")
    for name in names:
        p = repo / name
        os.chmod(p, stat.S_IREAD | stat.S_IWRITE)
        write(p, "scrambled\n")
    run(repo, "add", *names)


# ------------------------------------------------------------------------- R05: restore of content AND index state
def test_restore_staged_only(repo, tmp_path):
    write(repo / "a.txt", "a-staged\n")
    run(repo, "add", "a.txt")
    bk = snap(repo, tmp_path)
    scramble(repo, "a.txt")
    g0.restore(bk, repo)
    assert g0.verify_state(bk, repo) == []
    assert staged_blob(repo, "a.txt") == b"a-staged\n" and (repo / "a.txt").read_bytes() == b"a-staged\n"


def test_restore_staged_and_unstaged_same_file(repo, tmp_path):
    write(repo / "a.txt", "S-staged\n")
    run(repo, "add", "a.txt")
    write(repo / "a.txt", "W-working\n")
    bk = snap(repo, tmp_path)
    scramble(repo, "a.txt")
    g0.restore(bk, repo)
    assert g0.verify_state(bk, repo) == []
    assert staged_blob(repo, "a.txt") == b"S-staged\n"
    assert (repo / "a.txt").read_bytes() == b"W-working\n"


def test_restore_staged_deletion(repo, tmp_path):
    run(repo, "rm", "-q", "b.txt")
    bk = snap(repo, tmp_path)
    run(repo, "reset", "-q")
    run(repo, "checkout", "-q", "--", "b.txt")  # bring the file back: index and disk differ from the snapshot
    g0.restore(bk, repo)
    assert g0.verify_state(bk, repo) == []
    assert not (repo / "b.txt").exists()
    assert "b.txt" not in run(repo, "ls-files").decode()


def test_restore_untracked_including_non_ascii_name(repo, tmp_path):
    write(repo / "tệp mới.txt", "đã có\n")
    write(repo / "plain.txt", "p\n")
    bk = snap(repo, tmp_path)
    (repo / "tệp mới.txt").unlink()
    write(repo / "plain.txt", "changed\n")
    g0.restore(bk, repo)
    assert g0.verify_state(bk, repo) == []
    assert (repo / "tệp mới.txt").read_bytes() == "đã có\n".encode("utf-8")
    assert (repo / "plain.txt").read_bytes() == b"p\n"


def test_restore_readonly_attribute(repo, tmp_path):
    ro = repo / "ro.txt"
    write(ro, "r1\n")
    os.chmod(ro, stat.S_IREAD)
    bk = snap(repo, tmp_path)
    os.chmod(ro, stat.S_IREAD | stat.S_IWRITE)
    write(ro, "r2\n")
    os.chmod(ro, stat.S_IREAD)  # destination is read-only when the restore starts
    g0.restore(bk, repo)
    assert ro.read_bytes() == b"r1\n"
    assert not (os.stat(ro).st_mode & stat.S_IWRITE), "read-only flag must be restored"
    assert g0.verify_state(bk, repo) == []
    os.chmod(ro, stat.S_IREAD | stat.S_IWRITE)


def test_verify_state_detects_index_change(repo, tmp_path):
    write(repo / "a.txt", "a2\n")
    bk = snap(repo, tmp_path)
    assert g0.verify_state(bk, repo) == []
    run(repo, "update-index", "--chmod=+x", "b.txt")  # index-only change, working-tree bytes identical
    assert any("index" in p.lower() for p in g0.verify_state(bk, repo))


def test_snapshot_does_not_change_state(repo, tmp_path):
    write(repo / "a.txt", "a2\n")
    run(repo, "add", "a.txt")
    write(repo / "u.txt", "untracked\n")
    before = fingerprint(repo)
    snap(repo, tmp_path)
    assert fingerprint(repo) == before


def test_verify_detects_tamper(repo, tmp_path):
    write(repo / "a.txt", "a2\n")
    bk = snap(repo, tmp_path)
    assert g0.verify(bk) == []
    stored = g0._store_path(bk, "a.txt")
    os.chmod(stored, stat.S_IREAD | stat.S_IWRITE)
    with open(stored, "ab") as fh:
        fh.write(b"x")
    assert g0.verify(bk) != []


def test_restore_dry_run_rebuilds_a_clone(repo, tmp_path):
    write(repo / "a.txt", "S\n")
    run(repo, "add", "a.txt")
    write(repo / "a.txt", "W\n")
    write(repo / "u.txt", "untracked\n")
    bk = snap(repo, tmp_path)
    assert g0.restore_dry_run(bk, tmp_path / "dry") == []
    assert staged_blob(tmp_path / "dry" / "repo", "a.txt") == b"S\n"


# ------------------------------------------------------------------ R2-01: G0 -> Human DEC -> approval -> gate
@pytest.fixture
def gov(repo, tmp_path):
    write(repo / "DECISIONS.md", DEC_BASE + "- uncommitted pre-existing note\n")  # modified, not committed
    write(repo / PLAN, "PLAN V3\n")
    return repo, snap(repo, tmp_path)


def dec_section(repo: Path, bk: Path, status: str = "ACCEPTED") -> str:
    return (f"\n## DEC-EXP-019 - Gold pit1\n- Status: {status}\n- Plan SHA-256: `{g0.canonical_sha256(repo / PLAN)}`\n"
            f"- G0 manifest SHA-256: `{g0.sha_file(bk / 'manifest.json')}`\n")


def human_append(repo: Path, text: str) -> None:
    with open(repo / "DECISIONS.md", "ab") as fh:
        fh.write(text.encode("utf-8"))


def approve(repo: Path, bk: Path, tmp_path: Path) -> dict:
    human_append(repo, dec_section(repo, bk))
    return g0.record_approval(bk, repo, tmp_path / "approval.json")


def test_g0_refuses_when_dec_already_present(repo, tmp_path):
    human_append(repo, dec_section_no_g0())
    with pytest.raises(g0.G0Error):
        snap(repo, tmp_path)


def dec_section_no_g0() -> str:
    return "\n## DEC-EXP-019 - early\n- Status: ACCEPTED\n"


def test_gate_fails_before_approval_while_verify_state_passes(gov):
    repo, bk = gov
    assert g0.verify_state(bk, repo, None) == []
    assert g0.check_execution_gate(repo, bk, None) != []


def test_valid_approval_gate_and_verify_state_both_pass(gov, tmp_path):
    repo, bk = gov
    approval = approve(repo, bk, tmp_path)
    assert g0.verify_state(bk, repo, approval) == []
    assert g0.check_execution_gate(repo, bk, approval) == []


def test_unauthorized_edit_elsewhere_in_decisions_fails(gov, tmp_path):
    repo, bk = gov
    approval = approve(repo, bk, tmp_path)
    text = (repo / "DECISIONS.md").read_text(encoding="utf-8").replace("## DEC-A - first", "## DEC-A - first (edited)")
    write(repo / "DECISIONS.md", text)
    assert g0.verify_state(bk, repo, approval) != [] and g0.check_execution_gate(repo, bk, approval) != []


def test_dec_section_edited_after_approval_fails(gov, tmp_path):
    repo, bk = gov
    approval = approve(repo, bk, tmp_path)
    sha = g0.canonical_sha256(repo / PLAN)
    text = (repo / "DECISIONS.md").read_text(encoding="utf-8").replace(sha, "0" * 64)
    write(repo / "DECISIONS.md", text)
    assert g0.verify_state(bk, repo, approval) != [] and g0.check_execution_gate(repo, bk, approval) != []


def test_dec_proposed_status_fails(gov, tmp_path):
    repo, bk = gov
    human_append(repo, dec_section(repo, bk, status="PROPOSED"))
    with pytest.raises(g0.G0Error):
        g0.record_approval(bk, repo, tmp_path / "approval.json")
    section = g0._dec_sections(g0._lf((repo / "DECISIONS.md").read_text(encoding="utf-8")))[0].group(0)
    forged = {"g0_manifest_sha256": g0.sha_file(bk / "manifest.json"),
              "delta": [{"path": "DECISIONS.md", "section_sha256": g0.sha_bytes(section.encode("utf-8"))}]}
    assert g0.check_execution_gate(repo, bk, forged) != []


def test_dec_section_duplicated_fails(gov, tmp_path):
    repo, bk = gov
    approval = approve(repo, bk, tmp_path)
    human_append(repo, dec_section(repo, bk))
    assert g0.verify_state(bk, repo, approval) != [] and g0.check_execution_gate(repo, bk, approval) != []


def test_decisions_staged_fails(gov, tmp_path):
    repo, bk = gov
    approval = approve(repo, bk, tmp_path)
    run(repo, "add", "DECISIONS.md")
    assert g0.verify_state(bk, repo, approval) != [] and g0.check_execution_gate(repo, bk, approval) != []


def test_other_file_change_fails(gov, tmp_path):
    repo, bk = gov
    approval = approve(repo, bk, tmp_path)
    write(repo / "a.txt", "unauthorised\n")  # tracked, unmodified at G0
    assert g0.verify_state(bk, repo, approval) != [] and g0.check_execution_gate(repo, bk, approval) != []
    write(repo / "a.txt", "a.txt-1\n")
    write(repo / PLAN, "PLAN V3 edited\n")  # untracked file recorded at G0
    assert g0.verify_state(bk, repo, approval) != []


def test_preexisting_uncommitted_decisions_changes_preserved(gov, tmp_path):
    repo, bk = gov
    approval = approve(repo, bk, tmp_path)
    live = (repo / "DECISIONS.md").read_text(encoding="utf-8")
    assert "- uncommitted pre-existing note" in live
    assert g0.verify_state(bk, repo, approval) == []
    g0_text = (bk / "data" / "DECISIONS.md").read_text(encoding="utf-8")
    assert "- uncommitted pre-existing note" in g0_text and "DEC-EXP-019" not in g0_text
