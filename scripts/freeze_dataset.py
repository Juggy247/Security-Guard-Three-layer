"""Write manifest.json next to a built dataset: what it was built from and a hash of every file.

Run from the project root after make_dataset_v2, with the seed that build used:
    python -m scripts.freeze_dataset data/v2/final --seed 0
"""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

from scripts.build_v2 import DEFAULTS

FILES = ["dataset_v2_train.csv", "dataset_v2_validation.csv", "dataset_v2_test.csv", "report.json"]


def manifest(folder, commit, dirty, seed, tokenizer="distilbert-base-uncased"):
    """Describe the built dataset in `folder`: size, record count (CSV) and SHA-256 of every file."""
    files = {}
    for name in FILES:
        path = Path(folder) / name
        data = path.read_bytes()
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        if name.endswith(".csv"):
            with open(path, newline="") as f:
                files[name]["rows"] = sum(1 for _ in csv.reader(f)) - 1
    return {"commit": commit, "dirty": dirty, "seed": seed, "tokenizer": tokenizer, "config": DEFAULTS, "files": files}


def verify(folder):
    """Check the files in `folder` against its manifest.json and return the manifest. Raises ValueError listing
    every file that is missing, unknown to the manifest, or has a different SHA-256, so a run is never made on
    data that is not the frozen dataset."""
    folder = Path(folder)
    stored = json.loads((folder / "manifest.json").read_text())
    problems = []
    for name in sorted(set(stored["files"]) | set(FILES)):
        if name not in stored["files"]:
            problems.append(f"{name}: not in the manifest")
        elif not (folder / name).exists():
            problems.append(f"{name}: missing")
        else:
            found = hashlib.sha256((folder / name).read_bytes()).hexdigest()
            if found != stored["files"][name]["sha256"]:
                problems.append(f"{name}: sha256 {found[:10]} but the manifest says {stored['files'][name]['sha256'][:10]}")
    if problems:
        raise ValueError("the dataset does not match its manifest: " + "; ".join(problems))
    return stored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--seed", type=int, default=0, help="the --seed the dataset was built with")
    a = ap.parse_args()
    git = lambda *args: subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    m = manifest(a.folder, git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no")), a.seed)
    (a.folder / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True))
    print(f"wrote {a.folder / 'manifest.json'}  commit {m['commit'][:10]}  dirty={m['dirty']}")
    for name, info in m["files"].items():
        print(f"  {name:<26}{info.get('rows', ''):>6}  {info['sha256'][:16]}")


if __name__ == "__main__":
    main()
