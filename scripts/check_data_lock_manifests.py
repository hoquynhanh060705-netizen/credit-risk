"""G3b: verify DATA_LOCK.json manifest hashes (small JSON manifests only, never parquet).

Exit codes: PASS=0, FAIL=1, NOT_RUN=2 (manifests not accessible), BLOCKED=3 (lock missing/invalid).
Precedence: BLOCKED > FAIL > NOT_RUN > PASS. NOT_RUN is never reported as PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

EXIT_CODES = {"PASS": 0, "FAIL": 1, "NOT_RUN": 2, "BLOCKED": 3}
SECTIONS = ("bronze", "silver", "gold", "gold_rev1")  # gold_rev1 optional
REQUIRED_SECTIONS = ("bronze", "silver", "gold")


def _result(status: str, findings: list[str]) -> dict:
    return {"status": status, "exit_code": EXIT_CODES[status], "findings": findings}


def check_data_lock(lock_file) -> dict:
    lock_path = Path(lock_file)
    if not lock_path.is_file():
        return _result("BLOCKED", [f"lock file missing: {lock_path}"])
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _result("BLOCKED", [f"lock file unreadable/invalid JSON: {exc}"])
    if not isinstance(lock, dict):
        return _result("BLOCKED", ["lock file root is not a JSON object"])

    blocked: list[str] = []
    for name in SECTIONS:
        sec = lock.get(name)
        if sec is None and name not in REQUIRED_SECTIONS:
            continue
        if not isinstance(sec, dict):
            blocked.append(f"missing section: {name}")
            continue
        for key in ("manifest_path", "manifest_sha256"):
            if not isinstance(sec.get(key), str) or not sec[key]:
                blocked.append(f"{name}.{key} missing or not a string")
        if isinstance(sec.get("manifest_path"), str) and not sec["manifest_path"].lower().endswith(".json"):
            blocked.append(f"{name}.manifest_path is not a .json manifest (refusing to hash it)")
    shards = (lock.get("bronze") or {}).get("test_shards_count") if isinstance(lock.get("bronze"), dict) else None
    if type(shards) is not int:
        blocked.append("bronze.test_shards_count missing or not an integer")
    if blocked:
        return _result("BLOCKED", blocked)

    fails: list[str] = []
    not_run: list[str] = []
    if shards != 0:
        fails.append(f"bronze.test_shards_count={shards} (must be 0)")
    base = lock_path.resolve().parent
    for name in SECTIONS:
        sec = lock.get(name)
        if not isinstance(sec, dict):
            continue
        manifest = (base / sec["manifest_path"]).resolve()
        if not manifest.is_file():
            not_run.append(f"{name}: manifest not accessible: {sec['manifest_path']}")
            continue
        actual = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if actual != sec["manifest_sha256"].lower():
            fails.append(f"{name}: sha256 mismatch (expected {sec['manifest_sha256']}, actual {actual})")
    if fails:
        return _result("FAIL", fails + not_run)
    if not_run:
        return _result("NOT_RUN", not_run)
    return _result("PASS", [])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lock-file", default="DATA_LOCK.json")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    result = check_data_lock(args.lock_file)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"{result['status']}")
        for finding in result["findings"]:
            print(f"  - {finding}")
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
