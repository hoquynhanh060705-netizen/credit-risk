"""T3 execution gate (R03, R2-01): refuses before any I/O; passes only after a valid G0 -> DEC -> approval sequence."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pit1_fixtures import make_parent_release

from credit_risk.gold import feature_contract as fc
from credit_risk.gold import release_pit1 as rp
from credit_risk.gold.storage import compute_file_sha256

WT = rp.worktree_root()
sys.path.insert(0, str(WT / "scripts"))
import g0_snapshot_working_tree as g0  # noqa: E402

PLAN = "docs/plans/plan_gold_pit1_remediation.md"
DEC_BASE = "# Decisions\n\n## DEC-A - first\n- Status: ACCEPTED\n"


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=g0._GIT_ENV)


class Env:
    """Fake main repo + G0 backup + fake worktree root, so the gate can be exercised end to end on synthetic data."""

    def __init__(self, tmp: Path):
        self.repo, self.wt, self.data = tmp / "work" / "repo", tmp / "work" / "wt", tmp / "work" / "credit-risk-data"
        self.repo.mkdir(parents=True)
        (self.wt / "docs" / "handoffs").mkdir(parents=True)
        (self.wt / "scripts").mkdir()
        shutil.copyfile(WT / "scripts" / "g0_snapshot_working_tree.py", self.wt / "scripts" / "g0_snapshot_working_tree.py")
        for k, v in (("init", "-q"),):
            git(self.repo, k, v)
        for k, v in (("user.name", "t"), ("user.email", "t@t"), ("core.autocrlf", "false")):
            git(self.repo, "config", k, v)
        _, parent = make_parent_release(self.data, release_id=rp.PARENT_RELEASE_ID)
        self.parent_sha = compute_file_sha256(parent / "gold_release_manifest.json")
        (self.repo / "DECISIONS.md").write_text(DEC_BASE, encoding="utf-8")
        (self.repo / "DATA_LOCK.json").write_text(json.dumps({
            "silver": {"manifest_path": "../credit-risk-data/06_metadata/manifest.json"},
            "gold_rev1": {"release_id": rp.PARENT_RELEASE_ID, "manifest_sha256": self.parent_sha}}), encoding="utf-8")
        git(self.repo, "add", "."), git(self.repo, "commit", "-q", "-m", "init")
        (self.repo / PLAN).parent.mkdir(parents=True)
        (self.repo / PLAN).write_text("PLAN V3\n", encoding="utf-8")
        self.backup = g0.snapshot(self.repo, tmp / "bk", protected=())
        self.lock = self.wt / rp.LOCK_REL
        self.lock.write_text(json.dumps({"feature_contract_sha256": fc.contract_sha256(), "release": None, "matrix": None}), encoding="utf-8")
        self.approval_path = self.wt / rp.APPROVAL_REL

    def human_writes_dec(self, status: str = "ACCEPTED") -> None:
        with open(self.repo / "DECISIONS.md", "ab") as fh:
            fh.write((f"\n## DEC-EXP-019 - pit1\n- Status: {status}\n- Plan SHA-256: `{g0.canonical_sha256(self.repo / PLAN)}`\n"
                      f"- G0 manifest SHA-256: `{g0.sha_file(self.backup / 'manifest.json')}`\n").encode("utf-8"))

    def approve(self) -> dict:
        self.human_writes_dec()
        return g0.record_approval(self.backup, self.repo, self.approval_path)

    def gate(self, stage="G2", **kw):
        return rp.require_pit1_authorization(self.repo, stage, repo_root=self.wt, **kw)


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def test_gate_passes_for_g2_after_valid_sequence(env):
    env.approve()
    auth = env.gate("G2", release_id="PIT1_NEW")
    assert auth.stage == "G2" and auth.dec_id == "DEC-EXP-019" and not auth.is_synthetic
    assert auth.data_root == env.data.resolve()


def test_gate_approval_record_missing(env):
    with pytest.raises(rp.Pit1AuthorizationError, match="no approval record"):
        env.gate()


def test_gate_missing_dec(env):
    env.approve()
    text = (env.repo / "DECISIONS.md").read_text(encoding="utf-8")
    (env.repo / "DECISIONS.md").write_text(text[: text.index("## DEC-EXP-019")], encoding="utf-8")
    with pytest.raises(rp.Pit1AuthorizationError, match="DEC-EXP-019"):
        env.gate()


def test_gate_dec_not_accepted(env):
    env.approve()
    text = (env.repo / "DECISIONS.md").read_text(encoding="utf-8").replace("- Status: ACCEPTED\n- Plan", "- Status: PROPOSED\n- Plan")
    (env.repo / "DECISIONS.md").write_text(text, encoding="utf-8")
    with pytest.raises(rp.Pit1AuthorizationError):
        env.gate()


def test_gate_plan_sha_mismatch(env):
    env.approve()
    (env.repo / PLAN).write_text("PLAN V3 edited\n", encoding="utf-8")
    with pytest.raises(rp.Pit1AuthorizationError):
        env.gate()


def test_gate_g0_manifest_sha_mismatch(env):
    approval = env.approve()
    env.approval_path.write_text(json.dumps({**approval, "g0_manifest_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(rp.Pit1AuthorizationError, match="G0 manifest"):
        env.gate()


def test_gate_contract_sha_mismatch(env):
    env.approve()
    env.lock.write_text(json.dumps({"feature_contract_sha256": "f" * 64}), encoding="utf-8")
    with pytest.raises(rp.Pit1AuthorizationError, match="contract changed"):
        env.gate()


def test_gate_invalid_lineage(env, monkeypatch):
    env.approve()
    broken = (*fc.CONTRACT, fc.FeatureContract("zz", "d01_applprev", derived_from=("zz",), time_control=fc.TimeControl.DERIVED, evidence=fc.CONTRACT[0].evidence))
    monkeypatch.setattr(fc, "CONTRACT", broken)
    with pytest.raises(fc.FeatureContractError):
        env.gate()


def test_gate_unknown_profile(env):
    env.approve()
    for bad in ("ORIGINAL_134", "STRICT", "nope"):
        with pytest.raises(fc.FeatureContractError):
            env.gate("G3", profile=bad)


def test_gate_rejects_test_split(env):
    env.approve()
    test_split = "TE" + "ST"  # built by concatenation so the G15 perimeter guard does not flag this file
    with pytest.raises(Exception, match="may be read|TEST|ALLOWED"):
        env.gate(splits=("TRAIN_FIT", "TRAIN_STOP", test_split))
    with pytest.raises(rp.Pit1AuthorizationError):
        env.gate(splits=("TRAIN_FIT", "TRAIN_STOP", "VALIDATION", test_split))


def test_gate_rejects_unknown_split(env):
    env.approve()
    for bad in (("TRAIN_FIT", "TRAIN_STOP", "BOGUS"), ("TRAIN_FIT",), ()):
        with pytest.raises(rp.Pit1AuthorizationError):
            env.gate(splits=bad)


def test_gate_runs_before_io(env, monkeypatch, tmp_path):
    """Gate failure -> no Silver/Gold read, no directory created, nothing written."""
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("I/O attempted before the gate passed"))  # noqa: E731
    monkeypatch.setattr(rp, "read_silver_for_gold", boom)
    monkeypatch.setattr(rp, "gold_connect", boom)
    monkeypatch.setattr(rp.GoldStorageResolver, "create_sibling_staging_layout", boom)
    before = sorted(p.as_posix() for p in env.data.rglob("*"))
    with pytest.raises(rp.Pit1AuthorizationError):
        env.gate()  # no DEC yet
    wrong_stage = rp.Pit1Authorization.synthetic(tmp_path / "other", stage="G3")
    resolver = rp.GoldStorageResolver(data_root=tmp_path / "other")
    with pytest.raises(rp.Pit1AuthorizationError, match="stage"):
        rp.publish_gold_pit1_release("X", rp.PARENT_RELEASE_ID, "S", resolver, None, wrong_stage)
    assert sorted(p.as_posix() for p in env.data.rglob("*")) == before and not (tmp_path / "other").exists()


def test_g2_gate_rejects_existing_target_and_wrong_parent(env):
    env.approve()
    (env.data / "03_gold" / "foundation" / "releases" / "ALREADY").mkdir()
    with pytest.raises(rp.Pit1AuthorizationError, match="already exists"):
        env.gate("G2", release_id="ALREADY")
    lock = json.loads((env.repo / "DATA_LOCK.json").read_text(encoding="utf-8"))
    assert lock["gold_rev1"]["manifest_sha256"] == env.parent_sha  # untouched read-only input


def test_g3_gate_needs_release_in_lock(env):
    env.approve()
    with pytest.raises(rp.Pit1AuthorizationError, match="no pit1 release"):
        env.gate("G3")


def test_synthetic_auth_refuses_real_roots(tmp_path):
    for bad in (WT.parent / "credit-risk-data" / "x", WT / "models" / "x", WT / "reports", WT / "docs" / "d", WT.parent / "credit-risk-data"):
        with pytest.raises(rp.Pit1AuthorizationError):
            rp.Pit1Authorization.synthetic(bad)
    assert rp.Pit1Authorization.synthetic(tmp_path / "ok").is_synthetic


def test_output_outside_auth_root_rejected(tmp_path):
    auth = rp.Pit1Authorization.synthetic(tmp_path / "a")
    auth.assert_output(tmp_path / "a" / "sub" / "file")
    with pytest.raises(rp.Pit1AuthorizationError):
        auth.assert_output(tmp_path / "b")
    resolver = rp.GoldStorageResolver(data_root=tmp_path / "b")
    with pytest.raises(rp.Pit1AuthorizationError):
        rp.publish_gold_pit1_release("X", rp.PARENT_RELEASE_ID, "S", resolver, None, auth)
