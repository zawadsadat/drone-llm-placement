#!/usr/bin/env python
"""Download BFD-UAV2K, pinned to one revision and checked.

    python scripts/data_download.py [--dest data/bfd_uav2k]
    python scripts/data_download.py --dry-run          resolve the pinned revision, download nothing

Fetches BFD-UAV2K.zip from the Hugging Face dataset repository RealUAV-SD/UAV2K at revision
f735a95bc524cea2dae9a8318708ede925c14829, checks its size and SHA-256, extracts it and checks every
file against the release's own SHA256SUMS.csv. The dataset may not be redistributed (UAV2K Academic
Research License): keep the images out of any copy of this folder that is shared.
"""

from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import DATA_DIR, HF_REPO, HF_REVISION, ZIP_BYTES, ZIP_NAME, ZIP_SHA256, sha_file  # noqa: E402

SHORT = HF_REVISION[:7]
DATASET_FOLDER = "BFD-UAV2K-exact-dedup-r1"


def verify_tree(root: Path) -> tuple[int, int]:
    """(files listed in the release's SHA256SUMS.csv, files that are missing or differ)."""
    rows = list(csv.DictReader((root / "SHA256SUMS.csv").open()))
    cols = list(rows[0])
    pc, hc = next(c for c in cols if "path" in c.lower() or "file" in c.lower()), next(c for c in cols if "sha" in c.lower())
    bad = sum(1 for r in rows if not (root / r[pc]).is_file() or sha_file(root / r[pc]) != r[hc].lower())
    return len(rows), bad


def dry_run() -> int:
    """Resolve the short revision through the Hugging Face API; without a network, report the pinned hash."""
    resolved, how, listed = HF_REVISION, "pinned in scripts/common.py (the Hugging Face API is not reachable from here)", None
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        match = [c.commit_id for c in api.list_repo_commits(HF_REPO, repo_type="dataset") if c.commit_id.startswith(SHORT)]
        if len(match) != 1:
            print(f"{len(match)} commits of {HF_REPO} start with {SHORT}"); return 1
        info = api.dataset_info(HF_REPO, revision=match[0], files_metadata=True, timeout=20)
        resolved, how = str(info.sha), "resolved through the Hugging Face API"
        listed = next((s.size for s in info.siblings if s.rfilename == ZIP_NAME), None)
    except Exception as e:  # noqa: BLE001 - no network, or the hub does not answer
        how += f" [{type(e).__name__}]"
    print(f"repository https://huggingface.co/datasets/{HF_REPO}")
    print(f"revision {SHORT} -> {resolved} ({how})")
    print(f"archive {ZIP_NAME}: {ZIP_BYTES} bytes expected" + (f", {listed} bytes listed at that revision" if listed is not None else "") + f", SHA-256 {ZIP_SHA256}")
    if resolved != HF_REVISION or not resolved.startswith(SHORT):
        print("the resolved revision differs from the pinned one"); return 1
    if listed is not None and int(listed) != ZIP_BYTES:
        print("the archive size listed at that revision differs from the pinned one"); return 1
    print("dry run: nothing downloaded")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=DATA_DIR, help="folder that receives the archive and the extracted dataset")
    ap.add_argument("--verify-only", action="store_true", help="check an archive and a dataset folder that are already there")
    ap.add_argument("--dry-run", action="store_true", help="resolve the pinned revision and print it; download nothing")
    args = ap.parse_args()
    if args.dry_run:
        return dry_run()
    dest = args.dest.expanduser().resolve()
    z = dest / "archive" / ZIP_NAME
    if not z.is_file() and not args.verify_only:
        from huggingface_hub import hf_hub_download
        hf_hub_download(HF_REPO, ZIP_NAME, repo_type="dataset", revision=HF_REVISION, local_dir=str(dest / "archive"))
    if not z.is_file():
        print(f"{z} not found"); return 1
    if z.stat().st_size != ZIP_BYTES or sha_file(z) != ZIP_SHA256:
        print(f"{z}: size or SHA-256 differs from the pinned release"); return 1
    ex = dest / "extracted"
    if not (ex / DATASET_FOLDER / "data.yaml").is_file():
        with zipfile.ZipFile(z) as zf:
            zf.extractall(ex)
    n, bad = verify_tree(ex / DATASET_FOLDER)
    print(f"revision {HF_REVISION}: archive verified; {n} files in SHA256SUMS.csv, {bad} missing or different")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
