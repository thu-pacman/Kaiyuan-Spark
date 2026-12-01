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
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/Puro_2B/reconstruction/phase2.yaml"))
    parser.add_argument("--source", default="alpaca-zh")
    parser.add_argument("--metadata-root")
    parser.add_argument("--tokenizer")
    parser.add_argument("--hf-data-root")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--hf-cache")
    args = parser.parse_args()
    from puro_repro.common import checked_config
    from puro_repro.download import prepare_assets
    from puro_repro.build import build_component, schedule, write_ordered
    from puro_repro.spark import stable_rand, token_metrics, put_json, require_new
    from puro_repro.verify import verify_order, verify_pair
    from puro_repro.integrity import verify_materialized
    from pyspark.sql import SparkSession, functions as F
    config = checked_config(args.config)
    catalog = json.loads((Path(args.config).parent / config["catalog"]).read_text())
    sources = [s for s in catalog["sources"] if s["source_id"] == args.source]
    if {s["phase"] for s in sources} != {"phase1", "phase2"} or any(s["input_kind"] != "hf" for s in sources):
        raise ValueError("Choose one public HF source present in both phases")
    selected = {(s["phase"], s["source_id"]) for s in sources}
    assets = prepare_assets(args, config, selected=selected, model=False)
    spark = SparkSession.builder.appName("puro-source-smoke-test").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        require_new(spark, args.output_root)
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
        verify_pair(frozen, ud)
        ordering_checks = {}
        for name in ["uniform", "curriculum"]:
            verify_materialized(spark, args.output_root + "/" + name, ordered=True)
            ordering_checks[name] = verify_order(spark, args.output_root + "/" + name)
        result = dict(scope="one-source smoke test; full-pool and scored sources not certified", source=args.source,
                      metadata_revision=config["metadata"]["revision"], ordering_checks=ordering_checks,
                      tokenizer_path=assets["tokenizer"],
                      components=reports, replay=replay_metrics, output=token_metrics(ud), paired_document_multiset_equal=True)
        if args.source == "alpaca-zh":
            if any({k:r[k] for k in ("rows", "tokens")} != dict(rows=48818,tokens=6950232) for r in reports) or replay_metrics != dict(rows=2407,tokens=330418) or result["output"] != dict(rows=51225,tokens=7280650):
                raise ValueError("Released Alpaca smoke totals differ")
        put_json(spark, args.output_root + "/_VALIDATION.json", result)
        print(json.dumps(result), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
