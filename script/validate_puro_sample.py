#!/usr/bin/env python3
"""Validate one public HF source through restoration, replay and both orderings.

This is a source-level smoke test, not a full-pool reconstruction certificate.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=str(Path(__file__).resolve().parents[1] / "configs/Puro_2B/reconstruction/catalog.json"))
    parser.add_argument("--source", default="alpaca-zh")
    parser.add_argument("--metadata-root", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--hf-cache")
    parser.add_argument("--allow-partial-metadata", action="store_true", help="Publisher's pre-release smoke test only")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    from puro_repro.common import BASE_REVISION, verify_tokenizer, verify_file
    from puro_repro.release import verify_bundle
    from puro_repro.build import build_component, schedule, write_ordered
    from puro_repro.spark import stable_rand, token_metrics, put_json, require_new
    from pyspark.sql import SparkSession, functions as F
    if not args.allow_partial_metadata:
        verify_bundle(args.metadata_root)
    verify_tokenizer(args.tokenizer)
    catalog = json.loads(Path(args.catalog).read_text())
    sources = [s for s in catalog["sources"] if s["source_id"] == args.source]
    if {s["phase"] for s in sources} != {"phase1", "phase2"} or any(s["input_kind"] != "hf" for s in sources):
        raise ValueError("Choose one public HF source present in both phases")
    inventory = json.loads((Path(args.catalog).parent / "hf_inventory.json").read_text())
    expected_hashes = {s["path"]: s["sha256"] for s in inventory["files"]}
    for s in sources:
        for path in s["hf_paths"]:
            downloaded = hf_hub_download("thu-pacman/Puro-2B", path, repo_type="dataset", revision=BASE_REVISION, cache_dir=args.hf_cache)
            verify_file(downloaded, expected_hashes[path])
            hf_root = str(Path(downloaded).parents[len(Path(path).parts) - 1])
    spark = SparkSession.builder.appName("puro-source-smoke-test").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        require_new(spark, args.output_root)
        assets = dict(metadata=args.metadata_root, tokenizer=args.tokenizer, hf_root=hf_root, model=None)
        reports = []
        for source in sources:
            options = SimpleNamespace(output_root=args.output_root + "/" + source["phase"], resume=False, raw_nemotron_root=None, score_validation_rows=1)
            reports.append(build_component(spark, source, options, assets))
        phase1 = spark.read.parquet(args.output_root + "/phase1/components/" + args.source + "/data")
        phase2 = spark.read.parquet(args.output_root + "/phase2/components/" + args.source + "/data")
        replay = phase1.filter(stable_rand(catalog["replay_seed"], F.col("text_tokenized"), F.lit("phase1")) < catalog["replay_ratio"])
        replay_metrics = token_metrics(replay)
        sample_catalog = dict(catalog, expected_phase2_tokens=token_metrics(phase2)["tokens"],
                              expected_replay_rows=replay_metrics["rows"], expected_replay_tokens=replay_metrics["tokens"])
        curriculum, _ = schedule(phase2, phase1, sample_catalog)
        write_ordered(spark, curriculum, args.output_root + "/curriculum", ["schedule_bucket", "order_key", "document_id"], 4)
        frozen = spark.read.parquet(args.output_root + "/curriculum/data")
        uniform = frozen.withColumn("order_key", stable_rand(catalog["uniform_seed"], F.col("document_id")))
        write_ordered(spark, uniform, args.output_root + "/uniform", ["order_key", "document_id"], 4)
        ud = spark.read.parquet(args.output_root + "/uniform/data")
        if frozen.select("document_id").exceptAll(ud.select("document_id")).count() or ud.select("document_id").exceptAll(frozen.select("document_id")).count():
            raise ValueError("Uniform/curriculum multisets differ")
        result = dict(scope="one-source smoke test; full-pool totals not tested", source=args.source,
                      components=reports, replay=replay_metrics, output=token_metrics(ud), paired_document_multiset_equal=True)
        put_json(spark, args.output_root + "/_VALIDATION.json", result)
        print(json.dumps(result), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
