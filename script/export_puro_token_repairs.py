#!/usr/bin/env python3
"""Publisher-only sparse repairs for non-invertible public HF detokenization.

Only public HF components may enter this export; the four separately
obtained Nemotron subsets are excluded. Original token
arrays are stored only when decode -> encode changes them. Nemotron remains
independently downloaded by users and is never redistributed here.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def repairs(rows, tokenizer_path):
    from puro_repro.runtime import load_tokenizer
    from puro_repro.common import token_hash
    tokenizer = load_tokenizer(tokenizer_path)
    pending = []
    pending_tokens = 0
    def convert(batch):
        originals = [r.text_tokenized for r in batch]
        texts = tokenizer.batch_decode(originals, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for ids, canonical in zip(originals, encoded):
            if ids != canonical:
                yield (token_hash(ids), token_hash(canonical), ids)
    for row in rows:
        if pending and (len(pending) >= 256 or pending_tokens + len(row.text_tokenized) > 500_000):
            yield from convert(pending)
            pending = []
            pending_tokens = 0
        pending.append(row)
        pending_tokens += len(row.text_tokenized)
    if pending:
        yield from convert(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--source", action="append")
    parser.add_argument("--source-workers", type=int, default=1,
                        help="Independent source jobs submitted concurrently to avoid idle long tails")
    args = parser.parse_args()
    if args.source_workers < 1:
        parser.error("--source-workers must be positive")
    from pyspark.sql import SparkSession, functions as F
    from puro_repro.spark import require_new, hadoop_fs, put_json, read_json
    from puro_repro.common import verify_tokenizer
    verify_tokenizer(args.tokenizer)
    spark = SparkSession.builder.appName("puro-public-token-repairs").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    def export_one(entry):
        output = f"{args.output_root}/{entry['phase']}/{entry['source_id']}"
        fs, done = hadoop_fs(spark, output + "/_COMPLETE.json")
        if fs.exists(done):
            return read_json(spark, output + "/_COMPLETE.json")
        require_new(spark, output)
        original = spark.read.parquet(entry["input_path"]).select("text_tokenized").filter(F.size("text_tokenized") > 0)
        path = args.tokenizer
        schema = "token_sha256 binary, hf_token_sha256 binary, text_tokenized array<int>"
        frame = spark.createDataFrame(original.rdd.mapPartitions(lambda rows: repairs(rows, path)), schema)
        frame = frame.dropDuplicates(["token_sha256"]).withColumn("source_id", F.lit(entry["source_id"]))
        partitions = 64 if entry.get("expected", {}).get("rows", 0) > 1_000_000 else 8
        frame.repartition(partitions, "token_sha256").write.mode("errorifexists").option("compression", "zstd").parquet(output + "/data")
        saved = spark.read.parquet(output + "/data")
        count = saved.count()
        result = dict(phase=entry["phase"], source_id=entry["source_id"], repair_hashes=count,
                      decode={"skip_special_tokens": True, "clean_up_tokenization_spaces": True})
        put_json(spark, output + "/_COMPLETE.json", result)
        print(json.dumps(result), flush=True)
        return result
    entries = [entry for entry in json.loads(Path(args.plan).read_text())["sources"]
               if entry["input_kind"] == "hf"
               and (not args.source or entry["source_id"] in args.source)]
    # Each job writes its own immutable component directory. map preserves the
    # plan order in the final marker even when jobs finish in another order.
    with ThreadPoolExecutor(max_workers=args.source_workers) as pool:
        results = list(pool.map(export_one, entries))
    put_json(spark, args.output_root.rstrip("/") + ("/_PARTIAL.json" if args.source else "/_REPAIRS_COMPLETE.json"),
             dict(version=1, partial=bool(args.source), components=results))
    spark.stop()


if __name__ == "__main__":
    main()
