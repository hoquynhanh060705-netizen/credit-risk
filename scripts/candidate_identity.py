"""Candidate / test-bundle identity (TASK-AI-ENG-P1-SLICE-01, B1).

Four independent identities: candidate_digest, test_bundle_digest, spec_identity, dependency_identity.
Digest algorithm is backward compatible with tests/unit/test_g1_5_challenger_v5.py (v5 candidate manifest):
SHA-256 over UTF-8 lines "{rel}:{sha256}\\n", sorted by POSIX relative path. Stdlib only.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

NO_BUNDLE = "NONE"
PROTECTED_PATTERNS = (
    "src/*", "DATA_LOCK.json", "models/*", "../credit-risk-data/*", "*.db",
    "PROJECT_STATE.md", "DECISIONS.md", "CHANGELOG.md", "AGENTS.md", "CLAUDE.md", "docs/ai-engineering/*",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _norm_rel(path: str) -> str:
    rel = PurePosixPath(str(path).replace("\\", "/")).as_posix()
    if rel.startswith("/") or (len(rel) > 1 and rel[1] == ":") or ".." in rel.split("/"):
        raise ValueError(f"path must be repo-relative without '..': {path!r}")
    return rel


def git_status_map(repo_root: Path) -> dict[str, str]:
    """rel path -> MODIFIED/ADDED/UNTRACKED/DELETED/RENAMED via `git status --porcelain`; {} outside a git repo."""
    try:
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=false", "status", "--porcelain", "-z", "--untracked-files=all"],
            cwd=repo_root, capture_output=True, check=False,
        )
    except OSError:
        return {}
    if proc.returncode != 0:
        return {}
    out: dict[str, str] = {}
    entries = proc.stdout.decode("utf-8", errors="replace").split("\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        xy, rel = entry[:2], entry[3:]
        if "R" in xy or "C" in xy:
            i += 1  # -z: the original path follows as its own entry
            out[rel] = "RENAMED"
        elif xy == "??":
            out[rel] = "UNTRACKED"
        elif "D" in xy:
            out[rel] = "DELETED"
        elif "A" in xy:
            out[rel] = "ADDED"
        else:
            out[rel] = "MODIFIED"
    return out


def git_status_porcelain(repo_root: Path) -> str | None:
    """Raw `git status --porcelain` snapshot, or None when not available."""
    try:
        proc = subprocess.run(["git", "-c", "core.quotepath=false", "status", "--porcelain", "--untracked-files=all"],
                              cwd=repo_root, capture_output=True, check=False)
    except OSError:
        return None
    return proc.stdout.decode("utf-8", errors="replace") if proc.returncode == 0 else None


def compute_file_set_digest(repo_root, paths, deleted_paths=None) -> tuple[str, dict]:
    """Return (digest, details). Missing/explicitly deleted files hash as "{rel}:DELETED\\n"."""
    root = Path(repo_root)
    deleted = {_norm_rel(p) for p in (deleted_paths or ())}
    rels = sorted({_norm_rel(p) for p in paths})
    git_map = git_status_map(root)
    digest = hashlib.sha256()
    files: dict[str, dict] = {}
    for rel in rels:
        target = root / rel
        if rel in deleted or not target.is_file():
            files[rel] = {"sha256": "DELETED", "bytes": 0, "status": "DELETED"}
            digest.update(f"{rel}:DELETED\n".encode("utf-8"))
            continue
        raw = target.read_bytes()
        sha = _sha256_bytes(raw)
        files[rel] = {"sha256": sha, "bytes": len(raw), "status": git_map.get(rel, "CLEAN")}
        digest.update(f"{rel}:{sha}\n".encode("utf-8"))
    return digest.hexdigest(), {"n_files": len(rels), "files": files}


def compute_spec_identity(repo_root, spec_path) -> dict | None:
    if not spec_path:
        return None
    rel = _norm_rel(spec_path)
    target = Path(repo_root) / rel
    return {"path": rel, "sha256": _sha256_bytes(target.read_bytes()) if target.is_file() else "MISSING"}


def pip_freeze_lines() -> list[str]:
    proc = subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pip list failed: {proc.stderr.decode('utf-8', errors='replace').strip()}")
    return proc.stdout.decode("utf-8", errors="replace").splitlines()


def compute_dependency_identity(freeze_lines=None) -> str:
    lines = sorted(ln.strip() for ln in (pip_freeze_lines() if freeze_lines is None else freeze_lines) if ln.strip())
    return _sha256_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def compute_verification_tuple(repo_root, pinned_input_scope, test_bundle_paths=(), spec_path=None,
                               deleted_paths=None, freeze_lines=None) -> dict:
    """The four independent identities. candidate_digest never covers test_bundle_paths."""
    cand, _ = compute_file_set_digest(repo_root, pinned_input_scope, deleted_paths)
    bundle = compute_file_set_digest(repo_root, test_bundle_paths, deleted_paths)[0] if test_bundle_paths else NO_BUNDLE
    return {
        "candidate_digest": cand,
        "test_bundle_digest": bundle,
        "spec_identity": compute_spec_identity(repo_root, spec_path),
        "dependency_identity": compute_dependency_identity(freeze_lines),
    }


def _matches(rel: str, patterns) -> bool:
    for pat in patterns:
        pat = str(pat).replace("\\", "/")
        if rel == pat or fnmatch.fnmatchcase(rel, pat) or (pat.endswith("/") and rel.startswith(pat)):
            return True
    return False


def validate_scope(candidate_files, allowed_write_paths, test_bundle_files=(), tester_test_paths=(),
                   protected_patterns=PROTECTED_PATTERNS) -> list[str]:
    """Return a list of violations (empty = in scope). Protected paths are rejected regardless of allow lists."""
    violations: list[str] = []
    for label, files, allowed in (("candidate", candidate_files, allowed_write_paths),
                                  ("test_bundle", test_bundle_files, tester_test_paths)):
        for f in files:
            rel = str(f).replace("\\", "/")
            if ".." in rel.split("/") and not rel.startswith("../credit-risk-data/"):
                violations.append(f"{label}: path traversal: {rel}")
            elif _matches(rel, protected_patterns):
                violations.append(f"{label}: protected path: {rel}")
            elif not _matches(rel, allowed):
                violations.append(f"{label}: outside allowed paths: {rel}")
    return violations


def freeze_manifest(kind: str, repo_root, paths, spec_path=None, freeze_lines=None,
                    authors=None, remediators=None, round_num=1, prior_candidate_digest=None) -> dict:
    """kind: 'candidate' | 'test_bundle'. Manifest is re-verifiable via verify_manifest.
    Candidate manifests record `authors`/`remediators` (actor ids) so the gate can block self-review,
    plus `round`/`prior_candidate_digest` so the gate can tell a remediation round from a first submission."""
    digest, details = compute_file_set_digest(repo_root, paths)
    manifest = {"kind": kind, "digest": digest if paths else NO_BUNDLE, "paths": sorted({_norm_rel(p) for p in paths}),
                "created_at_utc": datetime.now(timezone.utc).isoformat(), **details}
    if kind == "candidate":
        manifest["candidate_digest"] = digest
        manifest["spec_identity"] = compute_spec_identity(repo_root, spec_path)
        manifest["dependency_identity"] = compute_dependency_identity(freeze_lines)
        manifest["authors"] = list(authors or [])
        manifest["remediators"] = list(remediators or [])
        manifest["round"] = int(round_num) if round_num is not None else 1
        manifest["prior_candidate_digest"] = str(prior_candidate_digest) if prior_candidate_digest else None
    else:
        manifest["test_bundle_digest"] = manifest["digest"]
    return manifest


def verify_manifest(repo_root, manifest: dict, freeze_lines=None) -> list[str]:
    """Recompute identities from manifest['paths']; return mismatch descriptions (empty = verified)."""
    problems: list[str] = []
    digest, _ = compute_file_set_digest(repo_root, manifest["paths"])
    expected = manifest["digest"]
    if not manifest["paths"] and expected == NO_BUNDLE:
        digest = NO_BUNDLE
    if digest != expected:
        problems.append(f"digest mismatch: expected {expected}, got {digest}")
    spec = manifest.get("spec_identity")
    if spec and compute_spec_identity(repo_root, spec["path"]) != spec:
        problems.append("spec_identity mismatch")
    if manifest.get("dependency_identity") and compute_dependency_identity(freeze_lines) != manifest["dependency_identity"]:
        problems.append("dependency_identity mismatch")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-candidate", action="store_true", help="--paths = pinned_input_scope")
    mode.add_argument("--freeze-test-bundle", action="store_true", help="--paths = tester test_bundle_paths")
    mode.add_argument("--verify-manifest", metavar="MANIFEST_JSON")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--paths", nargs="*", default=[])
    ap.add_argument("--spec")
    ap.add_argument("--authors", nargs="*", default=[], help="--freeze-candidate: actor ids that wrote the candidate")
    ap.add_argument("--remediators", nargs="*", default=[], help="--freeze-candidate: actor ids that fixed review findings")
    ap.add_argument("--round", type=int, default=1, help="--freeze-candidate: round number (default: 1)")
    ap.add_argument("--prior-candidate-digest", type=str, default=None,
                    help="--freeze-candidate: SHA-256 of prior candidate manifest being remediated")
    ap.add_argument("--out", help="write manifest JSON here")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = ap.parse_args(argv)
    root = Path(args.repo_root).resolve()

    if args.verify_manifest:
        manifest = json.loads(Path(args.verify_manifest).read_text(encoding="utf-8"))
        problems = verify_manifest(root, manifest)
        result = {"status": "FAIL" if problems else "PASS", "problems": problems}
        print(json.dumps(result, indent=2) if args.json else f"{result['status']}: {problems or 'manifest verified'}")
        return 1 if problems else 0

    kind = "candidate" if args.freeze_candidate else "test_bundle"
    manifest = freeze_manifest(kind, root, args.paths, args.spec, authors=args.authors, remediators=args.remediators,
                              round_num=args.round, prior_candidate_digest=args.prior_candidate_digest)
    if args.out:
        Path(args.out).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2) if args.json else f"{kind} digest: {manifest['digest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
