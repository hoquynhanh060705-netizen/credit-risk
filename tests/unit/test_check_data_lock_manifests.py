import hashlib
import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("check_data_lock_under_test", REPO_ROOT / "scripts" / "check_data_lock_manifests.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def make_lock(tmp_path, *, shards=0, write_manifests=True, bad_sha=False, with_rev1=True):
    lock = {"bronze": {"test_shards_count": shards}, "silver": {}, "gold": {}}
    names = ["bronze", "silver", "gold"] + (["gold_rev1"] if with_rev1 else [])
    for name in names:
        rel = f"data/{name}.json"
        body = json.dumps({"name": name}).encode()
        if write_manifests:
            (tmp_path / "data").mkdir(exist_ok=True)
            (tmp_path / rel).write_bytes(body)
        sha = "0" * 64 if bad_sha and name == "silver" else hashlib.sha256(body).hexdigest()
        lock.setdefault(name, {}).update({"manifest_path": rel, "manifest_sha256": sha})
    path = tmp_path / "DATA_LOCK.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    return path


def test_pass(tmp_path):  # AC-P1-06
    r = mod.check_data_lock(make_lock(tmp_path))
    assert (r["status"], r["exit_code"]) == ("PASS", 0)


def test_fail_sha_mismatch(tmp_path):
    r = mod.check_data_lock(make_lock(tmp_path, bad_sha=True))
    assert (r["status"], r["exit_code"]) == ("FAIL", 1)


def test_fail_test_shards(tmp_path):
    r = mod.check_data_lock(make_lock(tmp_path, shards=2))
    assert (r["status"], r["exit_code"]) == ("FAIL", 1)


def test_not_run_when_manifests_missing_never_pass(tmp_path):
    r = mod.check_data_lock(make_lock(tmp_path, write_manifests=False))
    assert (r["status"], r["exit_code"]) == ("NOT_RUN", 2)


def test_blocked_missing_invalid_or_incomplete(tmp_path):
    assert mod.check_data_lock(tmp_path / "nope.json")["status"] == "BLOCKED"
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert mod.check_data_lock(bad)["exit_code"] == 3
    missing_key = tmp_path / "k.json"
    missing_key.write_text(json.dumps({"bronze": {"manifest_path": "x.json", "manifest_sha256": "a"}}), encoding="utf-8")
    assert mod.check_data_lock(missing_key)["status"] == "BLOCKED"


def test_blocked_for_non_json_manifest_path(tmp_path):
    path = make_lock(tmp_path)
    lock = json.loads(path.read_text(encoding="utf-8"))
    lock["gold"]["manifest_path"] = "data/part.parquet"
    path.write_text(json.dumps(lock), encoding="utf-8")
    assert mod.check_data_lock(path)["status"] == "BLOCKED"


def test_cli_exit_code(tmp_path, capsys):
    path = make_lock(tmp_path, write_manifests=False)
    assert mod.main(["--lock-file", str(path), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "NOT_RUN"
