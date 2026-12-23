"""Stage (and optionally upload) the two private Kaggle datasets needed for the E04 GPU run.

    python scripts/experiments/package_kaggle_e04.py                       # stage only (dry run, nothing leaves the machine)
    python scripts/experiments/package_kaggle_e04.py --owner <kaggle-user> --upload

Dataset 1 `home-credit-v5-rev1-matrices`: the 6 V5 matrix Parquet files, vocabulary, matrix manifest (test_rows must be 0,
every SHA-256 re-checked), DATA_LOCK.json and the two V5 Clean prediction files.
Dataset 2 `home-credit-e04-code`: `git archive HEAD` of src/, scripts/experiments/ and DATA_LOCK.json (so the uploaded code
is exactly one commit); refuses to upload when those paths have uncommitted changes.
Both datasets are private (metadata `isPrivate: true`; the CLI default is private, `--public` is never passed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
DATA_SLUG = "home-credit-v5-rev1-matrices"
CODE_SLUG = "home-credit-e04-code"
DEFAULT_MATRIX_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1"
MATRIX_FILES = [f"{p}_{s}_v2.parquet" for s in ("train_fit", "train_stop", "validation") for p in ("X", "y")]
V5_PREDICTIONS = ["predictions_validation_clean_3way.parquet", "predictions_train_stop_clean_3way.parquet"]
CODE_PATHS = ["src", "scripts/experiments", "DATA_LOCK.json"]
PLACEHOLDER_OWNER = "OWNER_PLACEHOLDER"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _write_metadata(directory: Path, owner: str, slug: str, title: str) -> Path:
    meta = {"title": title, "id": f"{owner}/{slug}", "licenses": [{"name": "CC0-1.0"}], "isPrivate": True}
    path = directory / "dataset-metadata.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def _fresh_dir(path: Path) -> Path:
    """Empty a staging folder by deleting its files (Windows may refuse to remove the directory itself)."""
    path.mkdir(parents=True, exist_ok=True)
    for f in path.iterdir():
        if f.is_file():
            f.unlink()
    return path


def stage_data(staging: Path, matrix_dir: Path, v5_dir: Path, owner: str) -> Path:
    out = _fresh_dir(staging / "data")
    manifest_path = matrix_dir / "matrix_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        raise ValueError(f"matrix_manifest.json test_rows must be 0 (SAFE-01), got {manifest.get('test_rows')}")
    for name in MATRIX_FILES:
        src = matrix_dir / name
        expected = manifest["files"][name]["sha256"]
        if not src.is_file() or _sha256(src) != expected:
            raise ValueError(f"{name}: missing or SHA-256 differs from matrix_manifest.json")
        shutil.copy2(src, out / name)
    vocab_name = manifest["categorical_vocabulary_file"]
    if _sha256(matrix_dir / vocab_name) != manifest["categorical_vocabulary_file_sha256"]:
        raise ValueError(f"{vocab_name}: SHA-256 differs from matrix_manifest.json")
    shutil.copy2(matrix_dir / vocab_name, out / vocab_name)
    shutil.copy2(manifest_path, out / manifest_path.name)
    shutil.copy2(REPO_ROOT / "DATA_LOCK.json", out / "DATA_LOCK.json")
    for name in V5_PREDICTIONS:
        shutil.copy2(v5_dir / name, out / name)
    _write_metadata(out, owner, DATA_SLUG, "Home Credit V5 rev1 model matrices (E04)")
    return out


def stage_code(staging: Path, owner: str) -> Path:
    out = _fresh_dir(staging / "code")
    subprocess.run(["git", "archive", "-o", str(out / "code.zip"), "HEAD", *CODE_PATHS], cwd=REPO_ROOT, check=True)
    (out / "git_commit.txt").write_text(_git("rev-parse", "HEAD") + "\n", encoding="utf-8")
    _write_metadata(out, owner, CODE_SLUG, "Home Credit E04 code (git archive)")
    return out


def _kaggle(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["kaggle", *args], capture_output=True, text=True)


def upload(directory: Path, owner: str, slug: str) -> None:
    """`kaggle datasets version` when the dataset already exists, otherwise `kaggle datasets create` (private)."""
    exists = _kaggle("datasets", "status", f"{owner}/{slug}").returncode == 0
    cmd = ["datasets", "version", "-p", str(directory), "-m", f"E04 staging {_git('rev-parse', '--short', 'HEAD')}"] if exists \
        else ["datasets", "create", "-p", str(directory)]
    res = _kaggle(*cmd)
    print(f"  kaggle {' '.join(cmd[:2])} {owner}/{slug}: exit {res.returncode}\n{res.stdout}{res.stderr}")
    if res.returncode != 0:
        raise RuntimeError(f"kaggle {cmd[1]} failed for {owner}/{slug}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--owner", default=os.environ.get("KAGGLE_USERNAME", PLACEHOLDER_OWNER), help="Kaggle username (or KAGGLE_USERNAME)")
    p.add_argument("--staging-dir", type=Path, default=REPO_ROOT / "kaggle_staging")
    p.add_argument("--matrix-dir", type=Path, default=DEFAULT_MATRIX_DIR)
    p.add_argument("--v5-dir", type=Path, default=REPO_ROOT / "models" / "challenger_v5")
    p.add_argument("--only", choices=["data", "code"], default=None, help="stage/upload just one dataset")
    p.add_argument("--upload", action="store_true", help="call the Kaggle CLI (create, or version when it exists)")
    p.add_argument("--allow-dirty", action="store_true", help="stage code even if src/scripts have uncommitted changes (never with --upload)")
    args = p.parse_args()

    if args.upload and args.owner == PLACEHOLDER_OWNER:
        p.error("--upload needs --owner <kaggle-username> (or KAGGLE_USERNAME)")
    dirty = _git("status", "--porcelain", "-uno", "--", "src", "scripts/experiments", "DATA_LOCK.json")
    if dirty and args.only != "data":
        print("WARNING: uncommitted changes under src/, scripts/experiments or DATA_LOCK.json; `git archive HEAD` will NOT contain them:")
        print(dirty)
        if args.upload or not args.allow_dirty:
            print("ERROR: commit first (or use --allow-dirty for a staging-only dry run).", file=sys.stderr)
            return 2

    staged: list[tuple[str, Path]] = []
    if args.only != "code":
        staged.append((DATA_SLUG, stage_data(args.staging_dir, args.matrix_dir, args.v5_dir, args.owner)))
    if args.only != "data":
        staged.append((CODE_SLUG, stage_code(args.staging_dir, args.owner)))
    for slug, path in staged:
        files = sorted(f for f in path.iterdir() if f.is_file())
        print(f"staged {slug}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1024**2:.1f} MB -> {path}")
        for f in files:
            print(f"    {f.name}")
    if args.upload:
        for slug, path in staged:
            upload(path, args.owner, slug)
    else:
        print("dry run: nothing uploaded (pass --upload to push to Kaggle)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
