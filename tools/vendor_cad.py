#!/usr/bin/env python3
"""List the third-party CAD files that must be downloaded by hand.

Some vendor models (Feetech servo, Waveshare boards) come without a licence that allows
redistribution, so they are not in the repository. model/vendor/third_party.yaml says
where to get each one and where to put it. This tool prints what is missing.

    python tools/vendor_cad.py           # list status, exit 0
    python tools/vendor_cad.py --check   # exit 1 if any file is missing
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "model" / "vendor" / "third_party.yaml"


def load(manifest: Path = MANIFEST) -> list[dict]:
    files = yaml.safe_load(manifest.read_text())["files"]
    for f in files:
        f["abs"] = manifest.parent / f["path"]
    return files


def missing(manifest: Path = MANIFEST) -> list[dict]:
    return [f for f in load(manifest) if not f["abs"].is_file()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if a file is missing")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    args = ap.parse_args(argv)

    files = load(args.manifest)
    gone = [f for f in files if not f["abs"].is_file()]
    for f in files:
        ok = f not in gone
        print(f"[{'ok' if ok else 'missing'}] {f['path']}  ({f['part']})")
        if not ok:
            print(f"    get it from {f['source']}")
            print(f"    {f['how']}")
            print(f"    put it at {f['abs'].relative_to(ROOT) if f['abs'].is_relative_to(ROOT) else f['abs']}")
    if not gone:
        print("All third-party CAD files are present.")
    return 1 if (args.check and gone) else 0


if __name__ == "__main__":
    sys.exit(main())
