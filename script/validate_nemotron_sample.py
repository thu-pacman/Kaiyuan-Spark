#!/usr/bin/env python3
"""Bounded raw Nemotron sample -> historical phase1 membership and score checks."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="One raw Nemotron subset, Parquet URI")
    parser.add_argument("--source", choices=["nemotron-high-quality", "nemotron-high-quality-synthetic", "nemotron-synthetic-code", "nemotron-cc-math-v1-4plus"], default="nemotron-high-quality")
    parser.add_argument("--metadata-root", required=True, help="Verified shared local metadata bundle")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--model", help="Required for HQ score checks")
    parser.add_argument("--raw-rows", type=int, default=2048)
    parser.add_argument("--output", required=True, help="New JSON report URI; no raw text is written")
    args = parser.parse_args()
    if args.raw_rows < 1:
        raise ValueError("--raw-rows must be positive")
    from puro_repro.common import verify_tokenizer, verify_file, MODEL_SHA256, shared_file_uri
    from puro_repro.release import verify_bundle
    from puro_repro.build import tokenize, validate_scoring
    from puro_repro.spark import restore_documents, token_metrics, put_json, require_new
    from pyspark.sql import SparkSession, functions as F
    verify_bundle(args.metadata_root)
    verify_tokenizer(args.tokenizer)
    scored = args.source in ("nemotron-high-quality", "nemotron-high-quality-synthetic")
    if scored:
        if not args.model:
            raise ValueError("HQ sources require --model")
        verify_file(args.model, MODEL_SHA256)
    spark = SparkSession.builder.appName("puro-nemotron-membership-smoke").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        require_new(spark, args.output)
        rows = spark.read.option("recursiveFileLookup", "true").parquet(args.input).select("text").take(args.raw_rows)
        raw = spark.createDataFrame([(r.text,) for r in rows], "text string")
        tokenized = tokenize(raw, args.tokenizer, args.source, raw=True).cache()
        tokenized.count()
        path = shared_file_uri(Path(args.metadata_root) / "membership/phase1" / args.source / "data")
        keys = ["source_id", "token_sha256"]
        metadata = (spark.read.parquet(path)
                    .join(F.broadcast(tokenized.select(*keys).distinct()), keys, "inner").cache())
        metadata.count()
        unique = metadata.groupBy(*keys).agg(F.sum("multiplicity").alias("n")).filter("n = 1").select(*keys)
        # A bounded raw sample need not contain every copy of a repeated page;
        # this smoke test therefore checks unique historical occurrences.
        metadata = metadata.join(unique, keys, "inner")
        restored = restore_documents(tokenized, metadata, allow_excess=True).cache()
        counts = token_metrics(restored)
        if not counts["rows"]:
            raise ValueError("No historical selection recovered; increase sample size or check the raw snapshot")
        report = dict(scope="bounded raw Nemotron restoration smoke, not a full raw rebuild", source=args.source,
                      raw_sample_rows=len(rows), **counts,
                      restored_document_ids_unique=restored.select("document_id").distinct().count() == counts["rows"])
        if scored:
            report["score_check"] = validate_scoring(restored, args.model, args.raw_rows)
        put_json(spark, args.output, report)
        print(json.dumps(report), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
