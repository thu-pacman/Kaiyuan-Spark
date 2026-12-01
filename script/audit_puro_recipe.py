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
    parser.add_argument("--tokenizer", help="Shared directory on every worker; downloaded if omitted")
    parser.add_argument("--model", help="Shared PreSelect binary, required for HQ")
    parser.add_argument("--hf-cache", help="Shared HF cache visible to workers")
    parser.add_argument("--parallelism", type=int, default=256)
    parser.add_argument("--historical-metadata", help="One membership/phase1/SOURCE/data or progress/phase2/SOURCE/data")
    parser.add_argument("--allow-membership-difference", action="store_true", help="Report differences without failing; not a historical reproduction")
    args = parser.parse_args()
    if args.parallelism < 1:
        raise ValueError("--parallelism must be positive")
    from puro_repro.common import checked_config, verify_file, verify_tokenizer, MODEL_SHA256
    from puro_repro.recipe import run_recipe
    from puro_repro.spark import require_new, put_json, token_metrics
    from pyspark.sql import SparkSession, functions as F
    config = checked_config(args.config)
    spec = config["nemotron"][args.source]
    from huggingface_hub import snapshot_download, hf_hub_download
    from puro_repro.common import BASE_REVISION, MODEL_REVISION
    if not args.tokenizer:
        snapshot = snapshot_download("thu-pacman/Puro-2B", repo_type="dataset", revision=BASE_REVISION,
                                     allow_patterns=["qwen2_tokenizer/*"], cache_dir=args.hf_cache)
        args.tokenizer = str(Path(snapshot) / "qwen2_tokenizer")
    verify_tokenizer(args.tokenizer)
    if spec["score"] == "preselect":
        if not args.model:
            args.model = hf_hub_download("hkust-nlp/preselect-fasttext-classifier", "PreSelect-classifier.bin",
                                        revision=MODEL_REVISION, cache_dir=args.hf_cache)
        verify_file(args.model, MODEL_SHA256)
    spark = SparkSession.builder.appName("puro-recipe-audit").getOrCreate()
    try:
        require_new(spark, args.output_root)
        frame = spark.read.option("recursiveFileLookup", "true").parquet(args.input)
        layout = dict(input_files=sorted(frame.inputFiles()), input_partitions=frame.rdd.getNumPartitions(),
                      requested_parallelism=args.parallelism, spark_version=spark.version,
                      spark_conf={k:v for k,v in spark.sparkContext.getConf().getAll() if k in ("spark.sql.shuffle.partitions", "spark.default.parallelism", "spark.sql.adaptive.enabled")})
        selected, thresholds = run_recipe(spark, frame, config, args.source, args.tokenizer, args.model, args.parallelism)
        selected.drop("text").write.mode("errorifexists").option("compression", "zstd").parquet(args.output_root + "/data")
        saved = spark.read.parquet(args.output_root + "/data")
        result = dict(input_layout=layout, mode="recipe-audit", phase=config["phase"], source=args.source, thresholds=thresholds,
                      **token_metrics(saved), historical_membership_verified=False,
                      note="Fresh recipe execution; partition-sensitive membership may differ")
        if args.historical_metadata:
            original = spark.read.parquet(args.historical_metadata).groupBy("token_sha256").agg(F.sum("multiplicity").alias("n"))
            actual = saved.groupBy("token_sha256").agg(F.count("*").alias("n"))
            differences = actual.join(original, "token_sha256", "full").select(F.coalesce(actual.n, F.lit(0)).alias("actual"), F.coalesce(original.n, F.lit(0)).alias("original"))
            row = differences.agg(F.sum(F.greatest(F.col("original") - F.col("actual"), F.lit(0))).alias("missing"), F.sum(F.greatest(F.col("actual") - F.col("original"), F.lit(0))).alias("extra")).first().asDict()
            row = {k:int(v or 0) for k,v in row.items()}
            result.update(row)
            result["historical_membership_verified"] = row == dict(missing=0, extra=0)
        put_json(spark, args.output_root + "/_AUDIT.json", result)
        print(json.dumps(result))
        if args.historical_metadata and not result["historical_membership_verified"] and not args.allow_membership_difference:
            raise ValueError("Historical membership differs; see _AUDIT.json for missing/extra counts")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
