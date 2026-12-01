#!/usr/bin/env python3
"""Download the four pinned raw Nemotron subsets into the required directory layout."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--raw-root', required=True, help='Local/shared destination; copy the whole root if using HDFS')
    p.add_argument('--dry-run', action='store_true', help='Check access and report full size, without downloading Parquet')
    args = p.parse_args()
    from puro_repro.common import checked_config
    from puro_repro.download import download_raw
    print(json.dumps(download_raw(checked_config(args.config), args.raw_root, dry_run=args.dry_run)), flush=True)


if __name__ == '__main__':
    main()
