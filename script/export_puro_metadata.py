#!/usr/bin/env python3
"""Publisher-only: export metadata from historical Puro materializations.

The private input plan is supplied at runtime and is never uploaded. No text,
token arrays, upstream credentials, or private filesystem paths enter sidecars.
Each component is independently resumable and verified before completion.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def export_one(spark, entry, root, kind):
    from pyspark.sql import functions as F
    from puro_repro.spark import add_hash, score_column, read_json, put_json, hadoop_fs, metadata_metrics
    phase, source = entry["phase"], entry["source_id"]
    path = f"{root}/{kind}/{phase}/{source}"
    done = path + "/_COMPLETE.json"
    fs, jdone = hadoop_fs(spark, done)
    if fs.exists(jdone):
        return read_json(spark, done)
    fs, jpath = hadoop_fs(spark, path)
    if fs.exists(jpath):
        raise FileExistsError(f"Incomplete output requires a new run root: {path}")
    source_path = entry["score_input_path"] if kind == "scores" else entry["input_path"]
    frame = spark.read.option("mergeSchema", "false").parquet(source_path)
    frame = add_hash(frame).withColumn("sequence_length", F.size("text_tokenized").cast("long"))
    if phase == "phase1" or "token_count" not in frame.columns:
        frame = frame.withColumn("token_count", F.col("sequence_length"))
    frame = frame.filter(F.col("token_count") > 0)
    score = score_column(frame, entry["score_column"]) if kind in ("membership", "scores") else F.lit(None).cast("double")
    fields = [F.lit(phase).alias("phase"), F.lit(source).alias("source_id"),
              F.lit(entry["dataset_id"]).alias("dataset_id"), F.lit(entry["domain"]).alias("domain_category"),
              "token_sha256", "sequence_length", F.col("token_count").cast("long"), score.alias("score"),
              F.col("local_progress").cast("double") if kind == "progress" else F.lit(None).cast("double").alias("local_progress"),
              F.col("local_bucket").cast("int") if kind == "progress" else F.lit(None).cast("int").alias("local_bucket")]
    metadata = frame.select(*fields)
    # Counts preserve repeated exposure while avoiding billions of duplicate keys.
    metadata = metadata.groupBy(*metadata.columns).agg(F.count("*").alias("multiplicity"))
    target = max(1, min(256, math.ceil(entry.get("expected", {}).get("rows", 10_000_000) / 2_000_000)))
    metadata.repartition(target, "token_sha256").write.mode("errorifexists").option("compression", "zstd").parquet(path + "/data")
    saved = spark.read.parquet(path + "/data")
    metrics = metadata_metrics(saved)
    expected = entry.get("expected", {})
    if expected and metrics != expected:
        raise ValueError(f"Historical totals mismatch for {phase}/{source}/{kind}: {metrics} != {expected}")
    result = dict(phase=phase, source_id=source, kind=kind, **metrics)
    put_json(spark, done, result)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--source", action="append")
    args = parser.parse_args()
    from pyspark.sql import SparkSession
    from puro_repro.spark import put_json, hadoop_fs
    spark = SparkSession.builder.appName("puro-historical-metadata-v1").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    plan = json.loads(Path(args.plan).read_text())
    results = []
    for entry in plan["sources"]:
        if args.source and entry["source_id"] not in args.source:
            continue
        kind = "membership" if entry["phase"] == "phase1" else "progress"
        results.append(export_one(spark, entry, args.output_root, kind))
        if entry["phase"] == "phase2" and entry["score_column"]:
            results.append(export_one(spark, entry, args.output_root, "scores"))
    marker = args.output_root.rstrip("/") + ("/_PARTIAL.json" if args.source else "/_EXPORT_COMPLETE.json")
    put_json(spark, marker, {"version": 1, "partial": bool(args.source), "components": results,
                           "token_hash": "SHA256(UTF8('puro-token-json-v1:' + compact JSON int array))"})
    spark.stop()


if __name__ == "__main__":
    main()
