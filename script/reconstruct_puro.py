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
    p.add_argument("--preflight-only", action="store_true", help="Check raw bytes/schema and phase1 without downloading public assets")
    return p


def main():
    args = parser().parse_args()
    if args.output_partitions < 1 or args.score_validation_rows < 1:
        raise ValueError("Partition and validation counts must be positive")
    from puro_repro.common import checked_config
    from puro_repro.build import prepare_assets, run
    config = checked_config(args.config)
    catalog = json.loads((Path(args.config).parent / config["catalog"]).read_text())
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.appName("puro-reconstruct-" + config["phase"]).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        from puro_repro.integrity import preflight
        raw_inputs = preflight(spark, config, catalog, args)
        if args.preflight_only:
            print(json.dumps(dict(preflight="passed", raw_inputs=raw_inputs)), flush=True)
            return
        assets = prepare_assets(args, config)
        assets["raw_inputs"] = raw_inputs
        # Fail early when driver and workers do not see the same shared assets.
        from puro_repro.common import verify_tokenizer
        def check_worker(_):
            verify_tokenizer(assets["tokenizer"])
            yield True
        spark.sparkContext.parallelize(range(max(1, spark.sparkContext.defaultParallelism))).mapPartitions(check_worker).count()
        print(json.dumps(run(spark, config, catalog, args, assets)), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
