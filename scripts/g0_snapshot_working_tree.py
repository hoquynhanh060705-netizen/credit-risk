"""G0 snapshot, verify-state, restore and approval record for the Gold pit1 task (PLAN SPEC-GOLD-PIT1-V1 V3, T0 and §2.7).

Usage (examples; `$MAIN` is the main repository):
    g0_snapshot_working_tree.py snapshot --repo $MAIN --backup-root <dir>
    g0_snapshot_working_tree.py --verify <backup_dir>
    g0_snapshot_working_tree.py --verify-state <backup_dir> --repo $MAIN
    g0_snapshot_working_tree.py --restore-dry-run <backup_dir> --into <tmp>
    g0_snapshot_working_tree.py record-approval <backup_dir> --repo $MAIN
    g0_snapshot_working_tree.py --restore <backup_dir> --repo $MAIN        (only when the Human asks)

The snapshot never modifies the repository: it reads with `git --no-optional-locks`, writes the staged tree as a dangling
commit under `refs/backups/`, and copies bytes to the backup directory. Exit code 0 = PASS, 1 = problems found.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

DEC_ID = "DEC-EXP-019"
DEC_FILE = "DECISIONS.md"
PLAN_REL = "docs/plans/plan_gold_pit1_remediation.md"
APPROVAL_REL = "docs/handoffs/gold_pit1_approval.json"
DEC_SECTION_RE = re.compile(rf"^## {DEC_ID} .*?(?=^## |\Z)", re.M | re.S)
# Protected artifacts (PLAN T0 table); paths are relative to the repository root, `..` allowed.
DEFAULT_PROTECTED: tuple[str, ...] = (
    "models/challenger_v5", "models/web_prototype_b", "kaggle_staging/data", "DATA_LOCK.json",
    "05_artifacts/audit", "05_artifacts/mlflow", "mlflow.db",
    "../credit-risk-data/03_gold/foundation/releases/GREL_20261118_foundation_w4_rev1",
    "../credit-risk-data/03_gold/model_matrices/v5_rev1",
)
_GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "G0 snapshot", "GIT_AUTHOR_EMAIL": "g0@local",
            "GIT_COMMITTER_NAME": "G0 snapshot", "GIT_COMMITTER_EMAIL": "g0@local"}


class G0Error(Exception):
    """A precondition of the snapshot or restore failed."""


# ----------------------------------------------------------------------------------------------------- helpers
def git(repo: Path, *args: str) -> bytes:
    proc = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True, env=_GIT_ENV)
    if proc.returncode != 0:
        raise G0Error(f"git {' '.join(args[:3])} failed: {proc.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return proc.stdout


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(path: Path) -> str:
    """Canonical document SHA-256 of the plan: CRLF folded to LF."""
    return sha_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def _lf(text: str) -> str:
    return text.replace("\r\n", "\n")


def _readonly(path: Path) -> bool:
    return not (os.stat(path).st_mode & stat.S_IWRITE)


def _set_writable(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def _store_path(backup: Path, rel: str) -> Path:
    return backup.joinpath("data", *["__up__" if p == ".." else p for p in rel.split("/")])


def _abs(repo: Path, rel: str) -> Path:
    return Path(os.path.normpath(repo / rel))


def _rel(repo: Path, path: Path) -> str:
    return Path(os.path.relpath(path, repo)).as_posix()


def _copy_hash(src: Path, dst: Path) -> tuple[str, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    h, size = hashlib.sha256(), 0
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        for chunk in iter(lambda: fi.read(1 << 20), b""):
            h.update(chunk)
            fo.write(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _porcelain(repo: Path) -> dict[str, str]:
    parts = git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all").split(b"\0")
    out: dict[str, str] = {}
    i = 0
    while i < len(parts):
        entry = parts[i]
        i += 1
        if not entry:
            continue
        xy, path = entry[:2].decode(), entry[3:].decode("utf-8")
        out[path] = xy
        if "R" in xy or "C" in xy:  # next token is the original path (gone from the index)
            out.setdefault(parts[i].decode("utf-8"), "R-")
            i += 1
    return out


def git_state(repo: Path) -> dict[str, Any]:
    """Content-level fingerprint of the Git state. DECISIONS.md is excluded from the diffs: it is checked on its own."""
    spec = ("--", ".", f":(exclude){DEC_FILE}")
    untracked = sorted(p for p in git(repo, "ls-files", "--others", "--exclude-standard", "-z").decode("utf-8").split("\0") if p)
    return {
        "head": git(repo, "rev-parse", "HEAD").decode().strip(),
        "ls_files_s_sha256": sha_bytes(git(repo, "ls-files", "-s", "-z")),
        "diff_sha256": sha_bytes(git(repo, "diff", "--binary", "--no-color", "--no-ext-diff", *spec)),
        "diff_cached_sha256": sha_bytes(git(repo, "diff", "--cached", "--binary", "--no-color", "--no-ext-diff", *spec)),
        "untracked": untracked,
    }


def _dec_sections(text: str) -> list[re.Match[str]]:
    return list(DEC_SECTION_RE.finditer(text))


# ------------------------------------------------------------------------------------------------------ snapshot
def snapshot(repo: Path, backup_root: Path, protected: Sequence[str] = DEFAULT_PROTECTED, stamp: str | None = None) -> Path:
    repo = Path(repo).resolve()
    if git(repo, "ls-files", "-u").strip():
        raise G0Error("unmerged index entries: resolve them before the snapshot")
    dec = repo / DEC_FILE
    if dec.is_file() and _dec_sections(_lf(dec.read_text(encoding="utf-8"))):
        raise G0Error(f"{DEC_FILE} already has a '## {DEC_ID}' section: G0 must precede the approval (PLAN §2.7 step 1)")

    entries: dict[str, str] = dict(_porcelain(repo))
    extra = [*protected, DEC_FILE]
    for item in extra:
        target = _abs(repo, item)
        if target.is_file():
            entries.setdefault(_rel(repo, target), "P")
        elif target.is_dir():
            for root, _dirs, files in os.walk(target):
                for name in files:
                    entries.setdefault(_rel(repo, Path(root) / name), "P")
        else:
            raise G0Error(f"protected path does not exist: {item}")
    for rel in list(entries):  # a porcelain entry can be a directory (nested repository)
        target = _abs(repo, rel)
        if target.is_dir():
            del entries[rel]
            for root, _dirs, files in os.walk(target):
                for name in files:
                    entries.setdefault(_rel(repo, Path(root) / name), entries.get(rel, "??"))

    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = Path(backup_root) / f"G0_PIT1_{stamp}"
    if backup.exists():
        raise G0Error(f"backup directory already exists: {backup}")
    tree = git(repo, "write-tree").decode().strip()
    index_commit = git(repo, "commit-tree", tree, "-p", "HEAD", "-m", "G0 index snapshot").decode().strip()
    ref = f"refs/backups/g0-pit1-{stamp}/index"
    git(repo, "update-ref", ref, index_commit)

    files: dict[str, dict[str, Any]] = {}
    for rel, xy in sorted(entries.items()):
        src = _abs(repo, rel)
        if not src.is_file():
            files[rel] = {"xy": xy, "exists": False}
            continue
        digest, size = _copy_hash(src, _store_path(backup, rel))
        files[rel] = {"xy": xy, "exists": True, "sha256": digest, "size": size, "readonly": _readonly(src)}
    manifest = {"version": 1, "created_utc": stamp, "repo": str(repo), "branch": git(repo, "branch", "--show-current").decode().strip(),
                "tree": tree, "index_commit": index_commit, "index_ref": ref, "git": git_state(repo), "files": files}
    (backup / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    for path in backup.rglob("*"):  # read-only backup
        if path.is_file():
            os.chmod(path, stat.S_IREAD)
    return backup


def load_manifest(backup: Path) -> dict[str, Any]:
    return json.loads((Path(backup) / "manifest.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ verify / state
def verify(backup: Path) -> list[str]:
    backup, problems = Path(backup), []
    for rel, e in load_manifest(backup)["files"].items():
        if not e["exists"]:
            continue
        stored = _store_path(backup, rel)
        if not stored.is_file():
            problems.append(f"backup file missing: {rel}")
        elif sha_file(stored) != e["sha256"]:
            problems.append(f"backup file altered: {rel}")
    return problems


def verify_state(backup: Path, repo: Path, approval: dict[str, Any] | None = None, created: Iterable[str] = ()) -> list[str]:
    """Compare the LIVE repository with the G0 manifest plus the approved governance delta (PLAN §2.7). [] means PASS."""
    backup, repo = Path(backup), Path(repo).resolve()
    manifest, problems = load_manifest(backup), []
    created_set = set(created)
    for rel, e in manifest["files"].items():
        if rel == DEC_FILE or rel in created_set:
            continue
        live = _abs(repo, rel)
        if not e["exists"]:
            if live.exists():
                problems.append(f"file should be absent: {rel}")
        elif not live.is_file():
            problems.append(f"file missing: {rel}")
        elif live.stat().st_size != e["size"] or sha_file(live) != e["sha256"]:
            problems.append(f"file content differs from G0: {rel}")

    g0_text = _lf((Path(backup) / "data" / DEC_FILE).read_text(encoding="utf-8"))
    live_dec = repo / DEC_FILE
    live_text = _lf(live_dec.read_text(encoding="utf-8")) if live_dec.is_file() else ""
    if approval is None:
        if live_text != g0_text:
            problems.append(f"{DEC_FILE} differs from G0 and no approval is recorded")
    else:
        sections = _dec_sections(live_text)
        delta = next((d for d in approval.get("delta", []) if d.get("path") == DEC_FILE), None)
        if len(sections) != 1:
            problems.append(f"{DEC_FILE} must hold exactly one '## {DEC_ID}' section, found {len(sections)}")
        elif delta is None or sha_bytes(sections[0].group(0).encode("utf-8")) != delta.get("section_sha256"):
            problems.append(f"'## {DEC_ID}' section differs from the approved SHA-256")
        else:
            rest = live_text[:sections[0].start()] + live_text[sections[0].end():]
            if rest.rstrip("\n") != g0_text.rstrip("\n"):  # only trailing newlines at EOF are tolerated
                problems.append(f"{DEC_FILE} changed outside the approved '## {DEC_ID}' section")
        if approval.get("g0_manifest_sha256") != sha_file(backup / "manifest.json"):
            problems.append("approval record does not belong to this G0 manifest")

    state, g0 = git_state(repo), manifest["git"]
    if state["head"] != g0["head"]:
        problems.append("HEAD moved since G0")
    if git(repo, "write-tree").decode().strip() != manifest["tree"]:
        problems.append("Git index (staged tree) differs from G0")
    for key in ("ls_files_s_sha256", "diff_sha256", "diff_cached_sha256"):
        if state[key] != g0[key]:
            problems.append(f"git state differs from G0: {key}")
    if set(state["untracked"]) - created_set != set(g0["untracked"]):
        problems.append("untracked file set differs from G0")
    return problems


# ----------------------------------------------------------------------------------------- gate and approval
def check_execution_gate(repo: Path, backup: Path, approval: dict[str, Any] | None, created: Iterable[str] = ()) -> list[str]:
    """PLAN §2.6 steps 0-2: live state, DEC-EXP-019 ACCEPTED, plan SHA, G0 manifest SHA. Shares verify_state with --verify-state."""
    repo = Path(repo).resolve()
    if approval is None:
        return verify_state(backup, repo, None, created) + [f"no approval record: {DEC_ID} not yet recorded"]
    problems = verify_state(backup, repo, approval, created)
    live = _lf((repo / DEC_FILE).read_text(encoding="utf-8"))
    sections = _dec_sections(live)
    if len(sections) == 1:
        problems += _dec_field_problems(sections[0].group(0), repo, Path(backup))
    return problems


def _dec_field_problems(section: str, repo: Path, backup: Path) -> list[str]:
    problems = []
    if not re.search(r"^- Status: ACCEPTED\b", section, re.M):
        problems.append(f"{DEC_ID} status is not ACCEPTED")
    plan = re.search(r"^- Plan SHA-256: `([0-9a-f]{64})`", section, re.M)
    if not plan or plan.group(1) != canonical_sha256(repo / PLAN_REL):
        problems.append(f"{DEC_ID} Plan SHA-256 does not match the canonical SHA-256 of the live plan")
    g0 = re.search(r"^- G0 manifest SHA-256: `([0-9a-f]{64})`", section, re.M)
    if not g0 or g0.group(1) != sha_file(Path(backup) / "manifest.json"):
        problems.append(f"{DEC_ID} G0 manifest SHA-256 does not match the G0 backup")
    return problems


def record_approval(backup: Path, repo: Path, out: Path) -> dict[str, Any]:
    """Write the immutable approval record after the Human appended the ACCEPTED DEC section (PLAN §2.7 step 4)."""
    backup, repo, out = Path(backup), Path(repo).resolve(), Path(out)
    if out.exists():
        raise G0Error(f"approval record already exists: {out}")
    sections = _dec_sections(_lf((repo / DEC_FILE).read_text(encoding="utf-8")))
    if len(sections) != 1:
        raise G0Error(f"{DEC_FILE} must hold exactly one '## {DEC_ID}' section, found {len(sections)}")
    section = sections[0].group(0)
    bad = _dec_field_problems(section, repo, backup)
    if bad:
        raise G0Error("; ".join(bad))
    approval = {"dec_id": DEC_ID, "plan_sha256": canonical_sha256(repo / PLAN_REL), "g0_manifest_sha256": sha_file(backup / "manifest.json"),
                "backup_dir": str(backup.resolve()),
                "delta": [{"path": DEC_FILE, "kind": "ADD_SECTION", "heading": f"## {DEC_ID} ", "section_sha256": sha_bytes(section.encode("utf-8"))}]}
    problems = verify_state(backup, repo, approval)
    if problems:
        raise G0Error("; ".join(problems))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(approval, indent=1, sort_keys=True), encoding="utf-8")
    return approval


# --------------------------------------------------------------------------------------------------- restore
def restore(backup: Path, repo: Path) -> None:
    """Copy bytes back (clearing/re-setting read-only) and put the staged tree back into the index. Never deletes new untracked files."""
    backup, repo = Path(backup), Path(repo).resolve()
    manifest = load_manifest(backup)
    for rel, e in manifest["files"].items():
        dst = _abs(repo, rel)
        if e["exists"]:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                _set_writable(dst)
            shutil.copyfile(_store_path(backup, rel), dst)
            if e["readonly"]:
                os.chmod(dst, stat.S_IREAD)
        elif dst.is_file():
            _set_writable(dst)
            dst.unlink()
    git(repo, "read-tree", manifest["tree"])
    git(repo, "update-index", "-q", "--refresh")


def restore_dry_run(backup: Path, into: Path) -> list[str]:
    """Rebuild the repository at `into/repo` from HEAD, restore both working tree and index there, and run verify_state on it."""
    backup, into = Path(backup), Path(into)
    manifest = load_manifest(backup)
    target = into / "repo"
    if target.exists():
        raise G0Error(f"{target} already exists")
    into.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, env=_GIT_ENV, check=True)  # noqa: E731
    run("clone", "--quiet", "--no-checkout", manifest["repo"], str(target))
    run("-C", str(target), "fetch", "--quiet", manifest["repo"], f"{manifest['index_ref']}:{manifest['index_ref']}")
    run("-C", str(target), "checkout", "--quiet", "--force", "--detach", manifest["git"]["head"])
    restore(backup, target)
    return verify_state(backup, target, None)


# -------------------------------------------------------------------------------------------------------- CLI
def _created(path: str | None) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else []


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", nargs="?", choices=["snapshot", "record-approval"])
    ap.add_argument("backup_dir", nargs="?")
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--backup-root", type=Path)
    ap.add_argument("--verify"), ap.add_argument("--verify-state"), ap.add_argument("--restore-dry-run"), ap.add_argument("--restore")
    ap.add_argument("--into", type=Path)
    ap.add_argument("--created-files", help="JSON list of repo-relative paths this task is allowed to add")
    ap.add_argument("--approval", type=Path, default=Path(__file__).resolve().parents[1] / APPROVAL_REL)
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # paths contain non-ASCII characters (ĐA2)
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        if args.command == "snapshot":
            print(snapshot(args.repo, args.backup_root))
            return 0
        if args.command == "record-approval":
            record_approval(Path(args.backup_dir), args.repo, args.approval)
            print(f"approval recorded: {args.approval}")
            return 0
        if args.verify:
            problems = verify(Path(args.verify))
        elif args.verify_state:
            approval = json.loads(args.approval.read_text(encoding="utf-8")) if args.approval.is_file() else None
            problems = verify_state(Path(args.verify_state), args.repo, approval, _created(args.created_files))
        elif args.restore_dry_run:
            problems = restore_dry_run(Path(args.restore_dry_run), args.into)
        elif args.restore:
            restore(Path(args.restore), args.repo)
            problems = verify_state(Path(args.restore), args.repo, None)
        else:
            ap.error("nothing to do")
    except G0Error as exc:
        print(f"G0 ERROR: {exc}", file=sys.stderr)
        return 1
    for p in problems:
        print(f"FAIL: {p}")
    print("PASS" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
