#!/usr/bin/env python3
"""Reconstruct Puro from a frozen public release plus separately obtained Nemotron."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--raw-nemotron-root", required=True)
    p.add_argument("--output-root", required=True, help="New, immutable Spark output URI")
    p.add_argument("--phase1-root", help="Completed reconstruction, required for phase2 replay")
    p.add_argument("--hf-data-root", help="Local/shared snapshot with phase1/ and phase2/")
    p.add_argument("--metadata-root", help="Local/shared verified reconstruction/v1 bundle")
    p.add_argument("--tokenizer", help="Shared Qwen2 tokenizer directory")
    p.add_argument("--model", help="PreSelect-classifier.bin on driver")
    p.add_argument("--hf-cache")
    p.add_argument("--output-partitions", type=int, default=4096)
    p.add_argument("--score-validation-rows", type=int, default=2048)
    p.add_argument("--resume", action="store_true", help="Only completed components can be reused")
    return p


def main():
    args = parser().parse_args()
    if args.output_partitions < 1 or args.score_validation_rows < 1:
        raise ValueError("Partition and validation counts must be positive")
    from puro_repro.common import checked_config
    from puro_repro.build import prepare_assets, run
    config = checked_config(args.config)
    if config["metadata"]["status"] == "local-validation" and not args.metadata_root:
        raise ValueError("Local validation requires an explicit metadata bundle")
    catalog = json.loads((Path(args.config).parent / config["catalog"]).read_text())
    assets = prepare_assets(args, config)
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.appName("puro-reconstruct-" + config["phase"]).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        print(json.dumps(run(spark, config, catalog, args, assets)), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
