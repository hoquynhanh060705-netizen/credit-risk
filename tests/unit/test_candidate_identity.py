import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("candidate_identity_under_test", REPO_ROOT / "scripts" / "candidate_identity.py")
ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci)

FREEZE = ["numpy==1.0", "pandas==2.0"]
V5_DIGEST = "ce2cd2674b4cef9dba8d07e68d80d5fdf34518f365255d33daceaa042743ed1d"


@pytest.fixture
def repo(tmp_path):
    for rel, text in {"a.py": "a", "b.py": "b", "t/test_x.py": "t", "spec.md": "spec", "outside.txt": "o"}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    return tmp_path


def tup(repo, bundle=("t/test_x.py",), freeze=FREEZE):
    return ci.compute_verification_tuple(repo, ["a.py", "b.py"], bundle, "spec.md", freeze_lines=freeze)


def test_deterministic(repo):  # AC-P1-01
    assert tup(repo) == tup(repo)
    d1, _ = ci.compute_file_set_digest(repo, ["b.py", "a.py"])
    d2, _ = ci.compute_file_set_digest(repo, ["a.py", "b.py", "a.py"])
    assert d1 == d2


@pytest.mark.parametrize("mutate", ["modify", "add", "delete", "rename"])
def test_candidate_digest_sensitive(repo, mutate):  # AC-P1-02a
    paths = ["a.py", "b.py", "c.py"] if mutate == "add" else ["a.py", "b.py"]
    before = ci.compute_file_set_digest(repo, ["a.py", "b.py"])[0]
    if mutate == "modify":
        (repo / "a.py").write_text("changed")
    elif mutate == "add":
        (repo / "c.py").write_text("c")
    elif mutate == "delete":
        (repo / "a.py").unlink()
    else:
        (repo / "a.py").rename(repo / "a2.py")
    after, details = ci.compute_file_set_digest(repo, paths)
    assert after != before
    if mutate in ("delete", "rename"):
        assert details["files"]["a.py"]["status"] == "DELETED"


def test_deleted_paths_hash_as_deleted(repo):
    d_explicit, _ = ci.compute_file_set_digest(repo, ["a.py"], deleted_paths=["a.py"])
    (repo / "a.py").unlink()
    assert ci.compute_file_set_digest(repo, ["a.py"])[0] == d_explicit


def test_test_bundle_independent_of_candidate(repo):  # AC-P1-02b/c
    base = tup(repo)
    (repo / "t/test_x.py").write_text("edited")
    edited = tup(repo)
    assert edited["candidate_digest"] == base["candidate_digest"]
    assert edited["test_bundle_digest"] != base["test_bundle_digest"]
    assert tup(repo, bundle=())["test_bundle_digest"] == "NONE"


def test_spec_and_dependency_identity(repo):  # AC-P1-02d/e
    base = tup(repo)
    assert base["spec_identity"]["path"] == "spec.md"
    (repo / "spec.md").write_text("spec v2")
    after_spec = tup(repo)
    assert after_spec["spec_identity"] != base["spec_identity"]
    assert after_spec["candidate_digest"] == base["candidate_digest"]
    after_dep = tup(repo, freeze=FREEZE + ["newpkg==1"])
    assert after_dep["dependency_identity"] != after_spec["dependency_identity"]
    assert after_dep["candidate_digest"] == after_spec["candidate_digest"]
    assert ci.compute_dependency_identity(FREEZE[::-1]) == ci.compute_dependency_identity(FREEZE)


def test_outside_file_changes_nothing(repo):  # AC-P1-03
    base = tup(repo)
    (repo / "outside.txt").write_text("changed")
    (repo / "new_outside.txt").write_text("x")
    assert tup(repo) == base


def test_v5_manifest_backward_compatible():  # AC-P1-04
    manifest = json.loads((REPO_ROOT / "docs/audits/challenger_v5_training_20261118/candidate_manifest.json").read_text(encoding="utf-8"))
    digest, details = ci.compute_file_set_digest(REPO_ROOT, list(manifest["files"]))
    assert details["n_files"] == 10
    assert digest == manifest["candidate_digest"] == V5_DIGEST


def test_path_traversal_rejected(repo):
    with pytest.raises(ValueError):
        ci.compute_file_set_digest(repo, ["../x"])


def test_git_status_recorded(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "new.py").write_text("x")
    _, details = ci.compute_file_set_digest(tmp_path, ["new.py", "gone.py"])
    assert details["files"]["new.py"]["status"] == "UNTRACKED"
    assert details["files"]["gone.py"]["status"] == "DELETED"


def test_scope_validation():
    allowed = ["scripts/verify.py", "tests/unit/"]
    assert ci.validate_scope(["scripts/verify.py", "tests/unit/test_a.py"], allowed) == []
    bad = ci.validate_scope(["src/credit_risk/x.py", "DATA_LOCK.json", "docs/other.md", "../credit-risk-data/a", "a/../b"],
                            allowed + ["src/*", "DATA_LOCK.json"])
    assert len(bad) == 5 and sum("protected" in v for v in bad) == 3
    assert ci.validate_scope([], allowed, ["tests/x.py"], ["tests/unit/"]) == ["test_bundle: outside allowed paths: tests/x.py"]


def test_cli_freeze_and_verify(repo, tmp_path_factory, capsys, monkeypatch):
    monkeypatch.setattr(ci, "pip_freeze_lines", lambda: FREEZE)
    out = tmp_path_factory.mktemp("manifest") / "m.json"
    assert ci.main(["--freeze-candidate", "--repo-root", str(repo), "--paths", "a.py", "b.py", "--spec", "spec.md",
                    "--authors", "codex", "dev2", "--remediators", "codex", "--round", "2",
                    "--prior-candidate-digest", "a" * 64, "--out", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["candidate_digest"] == json.loads(out.read_text(encoding="utf-8"))["digest"]
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["authors"] == ["codex", "dev2"] and saved["remediators"] == ["codex"]
    assert saved["round"] == 2 and saved["prior_candidate_digest"] == "a" * 64
    assert ci.main(["--verify-manifest", str(out), "--repo-root", str(repo)]) == 0
    (repo / "a.py").write_text("tampered")
    assert ci.main(["--verify-manifest", str(out), "--repo-root", str(repo), "--json"]) == 1
    assert "digest mismatch" in capsys.readouterr().out
    empty = tmp_path_factory.mktemp("manifest2") / "b.json"
    ci.main(["--freeze-test-bundle", "--repo-root", str(repo), "--out", str(empty)])
    assert json.loads(empty.read_text(encoding="utf-8"))["test_bundle_digest"] == "NONE"
    assert ci.main(["--verify-manifest", str(empty), "--repo-root", str(repo)]) == 0


def test_freeze_candidate_records_contributors_explicitly(repo):
    m = ci.freeze_manifest("candidate", repo, ["a.py"], "spec.md", freeze_lines=FREEZE, authors=["a1"], remediators=["r1"])
    assert m["authors"] == ["a1"] and m["remediators"] == ["r1"]
    m = ci.freeze_manifest("candidate", repo, ["a.py"], freeze_lines=FREEZE)  # omitted -> explicit empty lists, not missing keys
    assert m["authors"] == [] and m["remediators"] == []
    assert m["round"] == 1 and m["prior_candidate_digest"] is None
    m = ci.freeze_manifest("candidate", repo, ["a.py"], freeze_lines=FREEZE, round_num=3, prior_candidate_digest="b" * 64)
    assert m["round"] == 3 and m["prior_candidate_digest"] == "b" * 64
    assert ci.freeze_manifest("candidate", repo, ["a.py"], freeze_lines=FREEZE, round_num=None)["round"] == 1
    assert "round" not in ci.freeze_manifest("test_bundle", repo, ["t/test_x.py"])
    assert "authors" not in ci.freeze_manifest("test_bundle", repo, ["t/test_x.py"])
