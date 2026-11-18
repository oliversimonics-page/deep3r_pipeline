"""Dataset manifest: every data file is listed with size and SHA-256, so a modified or missing file is detected."""

import hashlib
from pathlib import Path

import yaml


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def build_manifest(root, files=None, notes=None):
    """List `files` (relative paths) under `root`; default: every file below it."""
    root = Path(root)
    rels = sorted(files) if files is not None else sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    entries = [{"path": r, "size": (root / r).stat().st_size, "sha256": sha256_file(root / r)} for r in rels]
    return {"version": 1, "notes": notes or {}, "files": entries}


def write_manifest(manifest, path):
    Path(path).write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")


def read_manifest(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def verify_manifest(manifest, root, check_unlisted=False):
    """Return a list of problems (empty list = everything matches)."""
    root = Path(root)
    problems, listed = [], set()
    for e in manifest["files"]:
        listed.add(e["path"])
        p = root / e["path"]
        if not p.is_file():
            problems.append(f"missing: {e['path']}")
        elif p.stat().st_size != e["size"]:
            problems.append(f"size differs: {e['path']} ({p.stat().st_size} != {e['size']})")
        elif sha256_file(p) != e["sha256"]:
            problems.append(f"checksum differs: {e['path']}")
    if check_unlisted:
        for p in root.rglob("*"):
            if p.is_file() and p.relative_to(root).as_posix() not in listed:
                problems.append(f"unlisted: {p.relative_to(root).as_posix()}")
    return problems
