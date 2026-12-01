#!/usr/bin/env python3
"""Create or verify the immutable reconstruction metadata manifest."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from puro_repro.release import make_manifest, verify_bundle

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["create", "verify"])
    parser.add_argument("root")
    args = parser.parse_args()
    manifest = (make_manifest if args.operation == "create" else verify_bundle)(args.root)
    print(f"Verified {len(manifest['components'])} components and {len(manifest['files'])} files")
