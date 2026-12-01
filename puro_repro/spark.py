"""Spark primitives with explicit multiset and ordering semantics."""
from __future__ import annotations

from .common import TOKEN_HASH_PREFIX


def add_hash(frame):
    from pyspark.sql import functions as F
    return frame.withColumn("token_sha256", F.unhex(F.sha2(F.concat(F.lit(TOKEN_HASH_PREFIX), F.to_json("text_tokenized")), 256)))


def stable_rand(seed, *columns):
    from pyspark.sql import functions as F
    return F.pmod(F.xxhash64(*columns, F.lit(str(seed))), F.lit(1_000_000_007)).cast("double") / F.lit(1_000_000_007.0)


def hadoop_fs(spark, path):
    jpath = spark._jvm.org.apache.hadoop.fs.Path(path)
    return jpath.getFileSystem(spark._jsc.hadoopConfiguration()), jpath


def require_new(spark, path):
    fs, jpath = hadoop_fs(spark, path)
    if fs.exists(jpath):
        raise FileExistsError(path)


def read_json(spark, path):
    import json
    # Spark's file source ignores names beginning with '_', including explicitly
    # requested completion markers. Read this small file through Hadoop instead.
    fs, jpath = hadoop_fs(spark, path)
    stream = fs.open(jpath)
    try:
        return json.loads(str(spark._jvm.org.apache.commons.io.IOUtils.toString(stream, "UTF-8")))
    finally:
        stream.close()


def put_json(spark, path, data):
    import json
    fs, jpath = hadoop_fs(spark, path)
    stream = fs.create(jpath, False)
    try:
        stream.write(bytearray((json.dumps(data, indent=2, allow_nan=False) + "\n").encode()))
    finally:
        stream.close()


def has_column(frame, path):
    from pyspark.sql.types import StructType
    if path in frame.columns:
        return True
    current = frame.schema
    for part in path.split("."):
        if not isinstance(current, StructType) or part not in current.names:
            return False
        current = current[part].dataType
    return True


def score_column(frame, name):
    from pyspark.sql import functions as F
    if not name:
        return F.lit(None).cast("double")
    if not has_column(frame, name):
        raise ValueError(f"Required score column missing: {name}")
    return F.col(f"`{name}`" if name in frame.columns else name).cast("double")


def token_metrics(frame):
    from pyspark.sql import functions as F
    return frame.agg(F.count("*").alias("rows"), F.sum("token_count").alias("tokens")).first().asDict()


def metadata_metrics(frame):
    from pyspark.sql import functions as F
    row = frame.agg(F.sum("multiplicity").alias("rows"), F.sum(F.col("token_count") * F.col("multiplicity")).alias("tokens")).first()
    return {k: int(v or 0) for k, v in row.asDict().items()}


def restore_documents(raw, metadata, *, allow_excess=False):
    """One token array per hash; expand only metadata occurrences, never a many-to-many join.

    A raw Nemotron snapshot can contain extra copies of a retained document.
    HF materialized components must match the metadata multiset exactly.
    Scores and progress for indistinguishable duplicate token arrays are
    represented as metadata variants with their original multiplicities.
    """
    from pyspark.sql import functions as F
    keys = ["source_id", "token_sha256"]
    counts = raw.groupBy(*keys).agg(F.count("*").alias("available"))
    required = metadata.groupBy(*keys).agg(F.sum("multiplicity").alias("required"))
    joined = required.join(counts, keys, "full")
    bad = F.col("available").isNull() | (F.col("available") < F.col("required"))
    if not allow_excess:
        bad = bad | F.col("required").isNull() | (F.col("available") != F.col("required"))
    else:
        bad = F.col("required").isNotNull() & bad
    mismatches = joined.filter(bad)
    if mismatches.limit(1).count():
        report = mismatches.agg(F.count("*").alias("mismatched_fingerprints"),
            F.sum(F.greatest(F.coalesce("required", F.lit(0)) - F.coalesce("available", F.lit(0)), F.lit(0))).alias("missing_occurrences")).first().asDict()
        report["examples"] = [dict(source_id=r.source_id, token_sha256=bytes(r.token_sha256).hex(),
                                  required=r.required, available=r.available) for r in mismatches.limit(5).collect()]
        raise ValueError("Document fingerprint/multiplicity mismatch: " + __import__("json").dumps(report))
    return _restore_payload(raw, metadata)


def _restore_payload(raw, metadata):
    from pyspark.sql import functions as F
    keys = ["source_id", "token_sha256"]
    # Metadata carries historical counters. Raw arrays must have consistent lengths.
    payload = ["text_tokenized"] + (["raw_text"] if "raw_text" in raw.columns else [])
    representatives = raw.select(*keys, *payload).dropDuplicates(keys)
    restored = metadata.join(representatives, keys, "inner")
    if restored.filter(F.size("text_tokenized") != F.col("sequence_length")).limit(1).count():
        raise ValueError("Re-tokenized sequence length differs from the historical array")
    restored = restored.withColumn("occurrence", F.explode(F.sequence(F.lit(0).cast("long"), F.col("multiplicity") - 1)))
    variant = F.to_json(F.struct("score", "local_progress", "local_bucket", "token_count"), {"ignoreNullFields": "false"})
    return restored.withColumn("document_id", F.sha2(F.concat_ws(":", F.col("phase"), F.col("source_id"), F.hex("token_sha256"), variant, F.col("occurrence")), 256)).drop("multiplicity")


def restore_hf_documents(raw, metadata, repairs):
    """Verify the public text multiset before restoring sparse original token arrays."""
    from pyspark.sql import functions as F
    keys = ["source_id", "token_sha256"]
    if repairs.groupBy(*keys).count().filter("count != 1").limit(1).count():
        raise ValueError("Duplicate repair mapping")
    if "token_patch" in repairs.columns:
        from .token_patch import decode_patch
        canonical = (raw.select("source_id", F.col("token_sha256").alias("hf_token_sha256"),
                                F.col("text_tokenized").alias("canonical_tokens"))
                     .dropDuplicates(["source_id", "hf_token_sha256"]))
        recover = F.udf(decode_patch, "array<int>")
        repairs = (repairs.join(canonical, ["source_id", "hf_token_sha256"], "left")
                   .withColumn("text_tokenized", recover("canonical_tokens", "token_patch", "original_length", "token_sha256"))
                   .select(*keys, "hf_token_sha256", "text_tokenized"))
    checked = add_hash(repairs.withColumnRenamed("token_sha256", "original_sha256"))
    if checked.filter(F.col("token_sha256") != F.col("original_sha256")).limit(1).count():
        raise ValueError("Invalid original token array in repair table")
    required = metadata.groupBy(*keys).agg(F.sum("multiplicity").alias("required"))
    canonical = (required.join(repairs.select(*keys, "hf_token_sha256"), keys, "left")
                 .withColumn("canonical_hash", F.coalesce("hf_token_sha256", "token_sha256"))
                 .groupBy("source_id", "canonical_hash").agg(F.sum("required").alias("required")))
    counts = raw.groupBy(*keys).agg(F.count("*").alias("available")).withColumnRenamed("token_sha256", "canonical_hash")
    joined = canonical.join(counts, ["source_id", "canonical_hash"], "full")
    if joined.filter(F.col("available").isNull() | F.col("required").isNull() | (F.col("available") != F.col("required"))).limit(1).count():
        raise ValueError("HF decoded-text multiset differs from historical membership plus repairs")
    payload = raw.select(*keys, "text_tokenized").unionByName(repairs.select(*keys, "text_tokenized"))
    return _restore_payload(payload, metadata)


def attach_scores(progress, scores):
    """Match score and progress multisets without multiplying repeated documents."""
    from pyspark.sql import functions as F, Window
    keys = ["source_id", "token_sha256"]
    left = progress.withColumn("__n", F.explode(F.sequence(F.lit(1).cast("long"), F.col("multiplicity"))))
    right = scores.withColumn("__n", F.explode(F.sequence(F.lit(1).cast("long"), F.col("multiplicity"))))
    window = Window.partitionBy(*keys)
    left = left.withColumn("__ordinal", F.row_number().over(window.orderBy(F.col("local_progress").asc(), "__n")))
    right = right.withColumn("__ordinal", F.row_number().over(window.orderBy(F.col("score").asc_nulls_first(), "__n")))
    result = left.drop("score").join(right.select(*keys, "__ordinal", "score"), keys + ["__ordinal"], "left")
    # The caller checks source totals and the score sidecar multiset first.
    result = result.drop("__n", "__ordinal", "multiplicity")
    return result.groupBy(*result.columns).agg(F.count("*").alias("multiplicity"))
