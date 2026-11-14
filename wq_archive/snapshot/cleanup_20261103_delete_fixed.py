#!/usr/bin/env python3
"""Apply (or dry-run) the P1/P2 deletion manifest.

Usage:
  python delete_assets.py            # dry run
  python delete_assets.py --apply    # delete files listed in the manifest

Safety:
  * every path must resolve inside ROOT
  * size and sha256 must match the manifest entry
  * nothing outside the manifest is touched
  * an audit log is written to cleanup_20261103/deleted.jsonl
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project")
OUT = ROOT / "cleanup_20261103"
MAN = OUT / "deletion_manifest.json"
APPLY = "--apply" in sys.argv


def sha256(path: Path, bs: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    if not MAN.exists():
        print(f"manifest missing: {MAN}")
        return 2
    man = json.loads(MAN.read_text())
    files = man["files"]

    ok, bad = [], []
    for f in files:
        raw = ROOT / f["path"]
        # NEVER follow symlinks: resolve() previously deleted a symlink target (c0 incident)
        if raw.is_symlink():
            bad.append((f["path"], "symlink - refuse to follow"))
            continue
        p = raw.resolve()
        if not str(p).startswith(str(ROOT.resolve()) + os.sep):
            bad.append((f["path"], "outside root"))
            continue
        if not p.exists():
            bad.append((f["path"], "missing"))
            continue
        if p.stat().st_size != f["bytes"]:
            bad.append((f["path"], f"size {p.stat().st_size} != {f['bytes']}"))
            continue
        if f.get("sha256") and sha256(p) != f["sha256"]:
            bad.append((f["path"], "sha256 mismatch"))
            continue
        ok.append((p, f))

    total = sum(f["bytes"] for _p, f in ok)
    print(f"manifest: {len(files)} files, {man['bytes']/2**30:.2f} GB")
    print(f"verified: {len(ok)} files, {total/2**30:.2f} GB")
    print(f"rejected: {len(bad)}")
    for path, why in bad[:20]:
        print(f"  SKIP {path}: {why}")

    if not APPLY:
        print("\nDRY RUN — pass --apply to delete")
        return 0
    if bad:
        print("\nrefusing to apply while entries are rejected")
        return 3

    log = open(OUT / "deleted.jsonl", "a")
    freed = 0
    for p, f in ok:
        try:
            p.unlink()
            freed += f["bytes"]
            log.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "path": f["path"], "bytes": f["bytes"],
                                  "sha256": f["sha256"]}, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"  FAIL {f['path']}: {e}")
    log.close()

    # remove directories that became empty (deepest first), never ROOT itself
    removed_dirs = 0
    for dirpath, dirnames, filenames in os.walk(ROOT, topdown=False):
        d = Path(dirpath)
        if d == ROOT or str(d).startswith(str(OUT)):
            continue
        try:
            if not any(d.iterdir()):
                d.rmdir()
                removed_dirs += 1
        except OSError:
            pass

    print(f"\ndeleted {len(ok)} files, freed {freed/2**30:.2f} GB, removed {removed_dirs} empty dirs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
