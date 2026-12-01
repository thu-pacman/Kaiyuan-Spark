#!/usr/bin/env python3
"""Re-run scoring/dedup/selection; compare fingerprints with historical metadata."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--input", required=True, help="Raw Parquet path for one Nemotron subset")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--tokenizer", required=True, help="Shared directory on every worker")
    parser.add_argument("--model", help="Shared PreSelect binary, required for HQ")
    parser.add_argument("--parallelism", type=int, default=256)
    parser.add_argument("--historical-metadata", help="One membership/phase1/SOURCE/data or progress/phase2/SOURCE/data")
    args = parser.parse_args()
    from puro_repro.common import checked_config, verify_file, verify_tokenizer, MODEL_SHA256
    from puro_repro.recipe import run_recipe
    from puro_repro.spark import require_new, put_json, token_metrics
    from pyspark.sql import SparkSession, functions as F
    config = checked_config(args.config)
    spec = config["nemotron"][args.source]
    verify_tokenizer(args.tokenizer)
    if spec["score"] == "preselect":
        if not args.model:
            raise ValueError("--model is required for PreSelect")
        verify_file(args.model, MODEL_SHA256)
    spark = SparkSession.builder.appName("puro-recipe-audit").getOrCreate()
    try:
        require_new(spark, args.output_root)
        frame = spark.read.option("recursiveFileLookup", "true").parquet(args.input)
        selected, thresholds = run_recipe(spark, frame, config, args.source, args.tokenizer, args.model, args.parallelism)
        selected.drop("text").write.mode("errorifexists").option("compression", "zstd").parquet(args.output_root + "/data")
        saved = spark.read.parquet(args.output_root + "/data")
        result = dict(mode="recipe-audit", phase=config["phase"], source=args.source, thresholds=thresholds,
                      **token_metrics(saved), historical_membership_verified=False,
                      note="Fresh recipe execution; partition-sensitive membership may differ")
        if args.historical_metadata:
            original = spark.read.parquet(args.historical_metadata).groupBy("token_sha256").agg(F.sum("multiplicity").alias("n"))
            actual = saved.groupBy("token_sha256").agg(F.count("*").alias("n"))
            differences = actual.join(original, "token_sha256", "full").select(F.coalesce(actual.n, F.lit(0)).alias("actual"), F.coalesce(original.n, F.lit(0)).alias("original"))
            row = differences.agg(F.sum(F.greatest(F.col("original") - F.col("actual"), F.lit(0))).alias("missing"), F.sum(F.greatest(F.col("actual") - F.col("original"), F.lit(0))).alias("extra")).first().asDict()
            result.update(row)
            result["historical_membership_verified"] = row == dict(missing=0, extra=0)
        put_json(spark, args.output_root + "/_AUDIT.json", result)
        print(json.dumps(result))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
