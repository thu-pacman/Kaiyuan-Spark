"""Reconstruct the historical document multiset, then make an explicit ordering."""
from __future__ import annotations

import json
from pathlib import Path

from .common import MODEL_REVISION, MODEL_SHA256, BASE_REVISION, TOKENIZER_SHA256, verify_file, verify_tokenizer, shared_file_uri
from .spark import (add_hash, restore_documents, restore_hf_documents, attach_scores, stable_rand, require_new,
                    hadoop_fs, read_json, put_json, metadata_metrics, token_metrics)

NEMOTRON_PATHS = {
    "nemotron-high-quality": "Nemotron-CC-v2/High-Quality",
    "nemotron-high-quality-synthetic": "Nemotron-CC-v2/High-Quality-Synthetic",
    "nemotron-synthetic-code": "Nemotron-Pretraining-Code-v1/Synthetic-Code",
    "nemotron-cc-math-v1-4plus": "Nemotron-CC-Math-v1/4plus",
}


def tokenize(frame, tokenizer_path, source, *, raw=False):
    """Batch tokenizer. Model assets must be on a filesystem shared by workers."""
    from pyspark.sql.types import StructType, StructField, StringType, ArrayType, IntegerType
    schema = StructType([StructField("source_id", StringType(), False),
                         StructField("text_tokenized", ArrayType(IntegerType(), False), False),
                         StructField("raw_text", StringType(), True)])

    def batches(rows):
        from puro_repro.runtime import load_tokenizer
        tokenizer = load_tokenizer(tokenizer_path)
        pending = []
        pending_characters = 0
        def encode(texts):
            encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
            return ((source, ids, text if raw else None) for text, ids in zip(texts, encoded))
        for row in rows:
            if row.text is None or not isinstance(row.text, str):
                raise ValueError("Input text must be a non-null string")
            if pending and (len(pending) >= 256 or pending_characters + len(row.text) > 2_000_000):
                yield from encode(pending)
                pending = []
                pending_characters = 0
            pending.append(row.text)
            pending_characters += len(row.text)
        if pending:
            yield from encode(pending)
    return add_hash(frame.sparkSession.createDataFrame(frame.select("text").rdd.mapPartitions(batches), schema))


def prepare_assets(args, config):
    from huggingface_hub import snapshot_download, hf_hub_download
    from .release import verify_bundle
    if args.tokenizer:
        tokenizer = args.tokenizer
    else:
        snapshot = snapshot_download("thu-pacman/Puro-2B", repo_type="dataset", revision=BASE_REVISION,
                                     allow_patterns=["qwen2_tokenizer/*"], cache_dir=args.hf_cache)
        tokenizer = str(Path(snapshot) / "qwen2_tokenizer")
    verify_tokenizer(tokenizer)
    if args.metadata_root:
        metadata = args.metadata_root
    else:
        revision = config["metadata"]["revision"]
        if not revision or len(revision) != 40:
            raise ValueError("A fixed, published metadata commit is required")
        snapshot = snapshot_download("thu-pacman/Puro-2B", repo_type="dataset", revision=revision,
                                     allow_patterns=["reconstruction/v1/**"],
                                     ignore_patterns=["reconstruction/v1/repairs/**"], cache_dir=args.hf_cache)
        metadata = str(Path(snapshot) / "reconstruction/v1")
    verify_bundle(metadata)
    if args.hf_data_root:
        hf_root = args.hf_data_root
    else:
        hf_root = snapshot_download("thu-pacman/Puro-2B", repo_type="dataset", revision=BASE_REVISION,
                                   allow_patterns=[config["phase"] + "/**/*.parquet"], cache_dir=args.hf_cache)
    model = args.model
    if not model:
        model = hf_hub_download("hkust-nlp/preselect-fasttext-classifier", "PreSelect-classifier.bin",
                                revision=MODEL_REVISION, cache_dir=args.hf_cache)
    verify_file(model, MODEL_SHA256)
    inventory = json.loads((Path(args.config).resolve().parent / config["hf_inventory"]).read_text())
    for entry in inventory["files"]:
        if entry["path"].startswith(config["phase"] + "/"):
            verify_file(Path(hf_root) / entry["path"], entry["sha256"])
    return dict(tokenizer=tokenizer, metadata=metadata, hf_root=hf_root, model=model)


def validate_scoring(frame, model_path, maximum=2048):
    """Recompute on the original text, not on a decode/re-encode approximation."""
    import fasttext
    model = fasttext.load_model(model_path)
    checked, largest = 0, 0.0
    # take() uses Spark's bounded collect path; limit().toLocalIterator() can
    # materialize a global limit shuffle over every input partition.
    for row in frame.select("raw_text", "score").take(maximum):
        clean = row.raw_text.replace("\n", " ").replace("\r", " ").strip().lower()
        if not clean:
            actual = 0.0
        else:
            labels, probabilities = model.predict(clean, k=2)
            actual = float(probabilities[list(labels).index("__label__1")])
        error = abs(actual - row.score)
        largest = max(largest, error)
        if error > 1e-6:
            raise ValueError(f"PreSelect score differs from historical score by {error}")
        checked += 1
    if checked == 0:
        raise ValueError("No retained documents available for score verification")
    return dict(checked=checked, maximum_absolute_error=largest)


def load_metadata(spark, assets, phase, source):
    from pyspark.sql import functions as F
    base = shared_file_uri(assets["metadata"])
    kind = "membership" if phase == "phase1" else "progress"
    path = f"{base}/{kind}/{phase}/{source['source_id']}"
    done = read_json(spark, path + "/_COMPLETE.json")
    frame = spark.read.parquet(path + "/data")
    if metadata_metrics(frame) != {k: done[k] for k in ("rows", "tokens")}:
        raise ValueError(f"Invalid metadata counts: {path}")
    if phase == "phase2" and source["score_column"]:
        scores_path = f"{base}/scores/{phase}/{source['source_id']}"
        scores = spark.read.parquet(scores_path + "/data")
        if metadata_metrics(scores) != metadata_metrics(frame):
            raise ValueError("Score and progress sidecars have different totals")
        keys = ["source_id", "token_sha256"]
        a = frame.groupBy(*keys).agg(F.sum("multiplicity").alias("n"))
        b = scores.groupBy(*keys).agg(F.sum("multiplicity").alias("n"))
        if a.exceptAll(b).limit(1).count() or b.exceptAll(a).limit(1).count():
            raise ValueError("Score and progress sidecar fingerprint multisets differ")
        frame = attach_scores(frame, scores)
    if source["score_column"] and frame.filter(F.col("score").isNull() | F.isnan("score") | (F.abs(F.col("score")) == float("inf"))).limit(1).count():
        raise ValueError("A historically scored source has missing or invalid scores")
    return frame, done


def build_component(spark, source, args, assets):
    from pyspark.sql import functions as F
    phase, cid = source["phase"], source["source_id"]
    output = f"{args.output_root}/components/{cid}"
    fs, done_path = hadoop_fs(spark, output + "/_COMPLETE.json")
    if args.resume and fs.exists(done_path):
        return read_json(spark, output + "/_COMPLETE.json")
    require_new(spark, output)
    metadata, expected = load_metadata(spark, assets, phase, source)
    if source["input_kind"] == "nemotron":
        if not args.raw_nemotron_root:
            raise ValueError("--raw-nemotron-root is required")
        raw_path = args.raw_nemotron_root.rstrip("/") + "/" + NEMOTRON_PATHS[cid]
        raw = spark.read.option("recursiveFileLookup", "true").parquet(raw_path)
        tokenized = tokenize(raw, assets["tokenizer"], cid, raw=True)
    else:
        files = [shared_file_uri(Path(assets["hf_root"]) / p) for p in source["hf_paths"]]
        raw = spark.read.parquet(*files)
        if raw.filter(F.col("source_component_id") != source["hf_source_id"]).limit(1).count():
            raise ValueError("HF source component mapping differs from the frozen inventory")
        # The historical pool excludes zero-token documents. HF may still
        # contain these rows (notably MegaMath code-block).
        tokenized = tokenize(raw.filter(F.col("token_count") > 0), assets["tokenizer"], cid)
    # Disk-backed persistence avoids repeated tokenization through count/join actions.
    from pyspark import StorageLevel
    tokenized = tokenized.persist(StorageLevel.DISK_ONLY)
    try:
        if source["input_kind"] == "hf":
            repair_path = shared_file_uri(Path(assets["metadata"]) / "patches" / phase / cid)
            read_json(spark, repair_path + "/_COMPLETE.json")
            repairs = spark.read.parquet(repair_path + "/data")
            restored = restore_hf_documents(tokenized, metadata, repairs)
        else:
            restored = restore_documents(tokenized, metadata, allow_excess=True)
        scoring = None
        if cid in ("nemotron-high-quality", "nemotron-high-quality-synthetic"):
            scoring = validate_scoring(restored, assets["model"], args.score_validation_rows)
        restored = restored.drop("raw_text").withColumn("score_direction", F.lit(source["score_direction"]))
        restored.write.mode("errorifexists").option("compression", "zstd").parquet(output + "/data")
        metrics = token_metrics(spark.read.parquet(output + "/data"))
        if metrics != {k: expected[k] for k in ("rows", "tokens")}:
            raise ValueError(f"Historical component totals differ: {phase}/{cid}")
        result = dict(phase=phase, source_id=cid, **metrics, score_validation=scoring)
        put_json(spark, output + "/_COMPLETE.json", result)
        return result
    finally:
        tokenized.unpersist()


def schedule(frame, replay, catalog):
    from pyspark.sql import functions as F
    seed = catalog["curriculum_seed"]
    sampled = replay.withColumn("__u", stable_rand(catalog["replay_seed"], F.col("text_tokenized"), F.lit("phase1")))
    sampled = sampled.filter(F.col("__u") < catalog["replay_ratio"])
    replay_metrics = token_metrics(sampled)
    for name in ("rows", "tokens"):
        if replay_metrics[name] != catalog["expected_replay_" + name]:
            raise ValueError(f"Historical replay {name} differs: {replay_metrics}")
    transition_buckets = int(__import__("math").ceil(2 * replay_metrics["tokens"] / catalog["bucket_target_tokens"]))
    fraction = replay_metrics["tokens"] / float(catalog["expected_phase2_tokens"])
    old = sampled.withColumn("__t", 1 - F.sqrt(1 - F.col("__u") / catalog["replay_ratio"]))
    new = frame.filter(F.col("local_progress") < fraction).withColumn("__t", F.sqrt(F.col("local_progress") / fraction))
    def transition(rows, old_side):
        # The historical merge used the aggregate string 'phase1' for replay keys.
        key_source = F.lit("phase1") if old_side else F.col("source_id")
        return (rows.withColumn("segment", F.lit("transition"))
                .withColumn("schedule_bucket", F.least(F.floor(F.col("__t") * transition_buckets).cast("int"), F.lit(transition_buckets - 1)))
                .withColumn("order_key", stable_rand(seed, F.col("text_tokenized"), key_source, F.lit("transition")))
                .drop("__u", "__t"))
    rest = (frame.filter(F.col("local_progress") >= fraction)
            .withColumn("segment", F.lit("phase2"))
            .withColumn("schedule_bucket", F.col("local_bucket") + transition_buckets)
            .withColumn("order_key", stable_rand(seed + 1, F.col("text_tokenized"), F.col("source_id"), F.col("local_bucket"))))
    return transition(old, True).unionByName(transition(new, False), allowMissingColumns=True).unionByName(rest, allowMissingColumns=True), replay_metrics


def write_ordered(spark, frame, path, columns, partitions, *, resume=False):
    """Range partitions and an explicit file manifest define the logical order."""
    from pyspark.sql import functions as F
    fs, done = hadoop_fs(spark, path + "/_COMPLETE.json")
    if resume and fs.exists(done):
        return read_json(spark, path + "/_COMPLETE.json")
    require_new(spark, path)
    ordered = frame.repartitionByRange(partitions, *columns).sortWithinPartitions(*columns)
    ordered.write.mode("errorifexists").option("compression", "zstd").parquet(path + "/data")
    fs, jpath = hadoop_fs(spark, path + "/data")
    files = sorted(str(s.getPath().getName()) for s in fs.listStatus(jpath) if str(s.getPath().getName()).endswith(".parquet"))
    put_json(spark, path + "/_READ_ORDER.json", {"version": 1, "sort_columns": columns, "files": ["data/" + f for f in files]})
    put_json(spark, path + "/_COMPLETE.json", token_metrics(spark.read.parquet(path + "/data")))


def run(spark, config, catalog, args, assets):
    from pyspark.sql import functions as F
    root = args.output_root.rstrip("/")
    args.output_root = root
    identity = {"config": config, "catalog": catalog, "raw_nemotron_root": args.raw_nemotron_root,
                "phase1_root": args.phase1_root, "output_partitions": args.output_partitions,
                "score_validation_rows": args.score_validation_rows,
                "tokenizer_sha256": TOKENIZER_SHA256, "model_sha256": MODEL_SHA256,
                "metadata_manifest_sha256": __import__("puro_repro.common", fromlist=["file_sha256"]).file_sha256(Path(assets["metadata"]) / "_METADATA_MANIFEST.json")}
    if args.resume:
        if read_json(spark, root + "/_BUILD_PLAN.json") != identity:
            raise ValueError("Resume plan differs from the recorded build plan")
        fs, done = hadoop_fs(spark, root + "/_COMPLETE.json")
        if fs.exists(done):
            return read_json(spark, root + "/_COMPLETE.json")
    else:
        require_new(spark, root)
        put_json(spark, root + "/_BUILD_PLAN.json", identity)
    sources = [s for s in catalog["sources"] if s["phase"] == config["phase"]]
    results = [build_component(spark, s, args, assets) for s in sources]
    pool = spark.read.parquet(*[root + "/components/" + s["source_id"] + "/data" for s in sources])
    if config["phase"] == "phase1":
        total = token_metrics(pool)
        if total != dict(rows=catalog["expected_phase1_rows"], tokens=catalog["expected_phase1_tokens"]):
            raise ValueError("Phase1 totals differ from historical pool")
        uniform = pool.withColumn("order_key", stable_rand(catalog["phase1_order_seed"], F.col("document_id")))
        write_ordered(spark, uniform, root + "/uniform", ["order_key", "document_id"], args.output_partitions, resume=args.resume)
    else:
        if not args.phase1_root:
            raise ValueError("--phase1-root must point to a completed phase1 reconstruction")
        read_json(spark, args.phase1_root.rstrip("/") + "/_COMPLETE.json")
        replay = spark.read.parquet(args.phase1_root.rstrip("/") + "/components/*/data")
        scheduled, replay_metrics = schedule(pool, replay, catalog)
        write_ordered(spark, scheduled, root + "/curriculum", ["schedule_bucket", "order_key", "document_id"], args.output_partitions, resume=args.resume)
        same = spark.read.parquet(root + "/curriculum/data")
        uniform = same.withColumn("order_key", stable_rand(catalog["uniform_seed"], F.col("document_id")))
        write_ordered(spark, uniform, root + "/uniform", ["order_key", "document_id"], args.output_partitions, resume=args.resume)
        total = token_metrics(same)
        if total != dict(rows=catalog["expected_phase2_rows"] + replay_metrics["rows"],
                         tokens=catalog["expected_phase2_tokens"] + replay_metrics["tokens"]):
            raise ValueError("Phase2 plus replay totals differ")
    result = {"version": 1, "phase": config["phase"], "components": results, "status": "complete",
              "scope": "historical document multiset and buckets; versioned deterministic ordering"}
    put_json(spark, root + "/_COMPLETE.json", result)
    return result
