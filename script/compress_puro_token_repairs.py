#!/usr/bin/env python3
"""Publisher-only: losslessly compress completed token-repair exports.

Multiple immutable export roots can be consumed while independent source exports
finish. Only verified complete components are read. No Nemotron raw arrays enter
this step; the input is limited to previously public HF components.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def compress_rows(rows, tokenizer_path):
    from puro_repro.common import token_hash
    from puro_repro.runtime import load_tokenizer
    from puro_repro.token_patch import encode_patch, decode_patch
    tokenizer = load_tokenizer(tokenizer_path)
    def convert(batch):
        texts = tokenizer.batch_decode([r.text_tokenized for r in batch], skip_special_tokens=True,
                                       clean_up_tokenization_spaces=True)
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for row, canonical in zip(batch, encoded):
            original = row.text_tokenized
            if token_hash(original) != bytes(row.token_sha256) or token_hash(canonical) != bytes(row.hf_token_sha256):
                raise ValueError("Original or public-text token fingerprint differs")
            patch = encode_patch(original, canonical, validated=True)
            # Both fingerprints were checked above. Exact array equality also
            # proves that the recovered array has that same original SHA-256.
            if decode_patch(canonical, patch, len(original), validated_dictionary=True) != original:
                raise ValueError("Lossless token-patch verification failed")
            yield row.source_id, bytes(row.token_sha256), bytes(row.hf_token_sha256), patch, len(original)
    pending, tokens = [], 0
    for row in rows:
        if pending and (len(pending) >= 256 or tokens + len(row.text_tokenized) > 500_000):
            yield from convert(pending)
            pending, tokens = [], 0
        pending.append(row)
        tokens += len(row.text_tokenized)
    if pending:
        yield from convert(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--input-root", action="append", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--source-workers", type=int, default=8)
    args = parser.parse_args()
    if args.source_workers < 1:
        parser.error("--source-workers must be positive")
    from pyspark.sql import SparkSession
    from puro_repro.common import verify_tokenizer
    from puro_repro.spark import hadoop_fs, read_json, put_json, require_new
    from puro_repro.token_patch import CODEC
    verify_tokenizer(args.tokenizer)
    spark = SparkSession.builder.appName("puro-lossless-token-patches").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    entries = [e for e in json.loads(Path(args.plan).read_text())["sources"] if e["input_kind"] == "hf"]

    def convert(entry):
        suffix = "/" + entry["phase"] + "/" + entry["source_id"]
        output = args.output_root.rstrip("/") + suffix
        fs, done = hadoop_fs(spark, output + "/_COMPLETE.json")
        if fs.exists(done):
            return read_json(spark, output + "/_COMPLETE.json")
        require_new(spark, output)
        while True:
            selected = None
            for root in args.input_root:
                candidate = root.rstrip("/") + suffix
                source_fs, marker = hadoop_fs(spark, candidate + "/_COMPLETE.json")
                if source_fs.exists(marker):
                    selected = candidate
                    break
            if selected is not None:
                break
            time.sleep(10)
        original_marker = read_json(spark, selected + "/_COMPLETE.json")
        frame = spark.read.parquet(selected + "/data")
        tokenizer_path = args.tokenizer
        schema = "source_id string, token_sha256 binary, hf_token_sha256 binary, token_patch binary, original_length int"
        patches = spark.createDataFrame(frame.rdd.mapPartitions(lambda rows: compress_rows(rows, tokenizer_path)), schema)
        partitions = max(1, min(256, (original_marker["repair_hashes"] + 249_999) // 250_000))
        patches.repartition(partitions, "token_sha256").write.mode("errorifexists").option("compression", "zstd").parquet(output + "/data")
        count = spark.read.parquet(output + "/data").count()
        if count != original_marker["repair_hashes"]:
            raise ValueError("Token-patch count differs from original repair count")
        result = dict(phase=entry["phase"], source_id=entry["source_id"], repair_hashes=count,
                      codec=CODEC, all_rows_roundtrip_verified=True, decode=original_marker["decode"])
        put_json(spark, output + "/_COMPLETE.json", result)
        print(json.dumps(result), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.source_workers) as pool:
        results = list(pool.map(convert, entries))
    put_json(spark, args.output_root.rstrip("/") + "/_REPAIRS_COMPLETE.json",
             dict(version=1, partial=False, codec=CODEC, components=results))
    spark.stop()


if __name__ == "__main__":
    main()
