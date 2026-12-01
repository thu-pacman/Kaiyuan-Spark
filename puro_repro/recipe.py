"""Historical recipe re-execution for independent scoring/selection audits.

Unlike fingerprint restoration, Spark sampling, MinHash representatives and
approximate quantiles can change with the input partition layout. This mode
never claims historical membership without comparing it to the frozen mask.
"""
from __future__ import annotations


def preselect_probability(text, model):
    clean = text.replace("\n", " ").replace("\r", " ").strip().lower()
    if not clean:
        return 0.0
    labels, probabilities = model.predict(clean, k=2)
    return float(probabilities[list(labels).index("__label__1")])


def quality_interval(frame, start, end, *, relative_error=1e-4):
    from pyspark.sql import functions as F
    if not 0 <= start <= end <= 1:
        raise ValueError("Invalid quality quantile interval")
    jitter = F.pmod(F.xxhash64(F.col("text_tokenized").cast("string")), F.lit(1_000_000_007)).cast("double") / 1_000_000_007.0
    ranked = frame.withColumn("__selection_score", F.col("score") + jitter * 1e-9)
    thresholds = ranked.approxQuantile("__selection_score", [float(1 - end), float(1 - start)], float(relative_error))
    if len(thresholds) != 2:
        raise ValueError("Cannot calculate quality thresholds")
    low, high = sorted(thresholds)
    return ranked.filter(F.col("__selection_score").between(low, high)).drop("__selection_score"), thresholds


def run_recipe(spark, frame, config, source_id, tokenizer_path, model_path, parallelism):
    from pyspark.sql import functions as F
    from pyspark.sql.types import FloatType, ArrayType, IntegerType
    from .spark import add_hash, score_column
    spec = config["nemotron"][source_id]
    if spec["score"] == "preselect":
        def score(text):
            import fasttext
            if not hasattr(score, "model"):
                score.model = fasttext.load_model(model_path)
            return preselect_probability(text, score.model)
        frame = frame.withColumn("score", F.udf(score, FloatType())("text").cast("double"))
    elif spec["score"]:
        frame = frame.withColumn("score", score_column(frame, spec["score"]))
    else:
        frame = frame.withColumn("score", F.lit(None).cast("double"))
    if spec["dedup"] == "minhash":
        from datafiner.deduplication.minhash import MinHash
        options = {k: v for k, v in config["minhash"].items() if k != "representative"}
        frame = MinHash(spark, num_parallel=parallelism, **options).minhash(frame)
    def encode(text):
        from transformers import AutoTokenizer
        if not hasattr(encode, "tokenizer"):
            encode.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        return encode.tokenizer.encode(text, add_special_tokens=False)
    frame = frame.withColumn("text_tokenized", F.udf(encode, ArrayType(IntegerType()))("text"))
    frame = frame.withColumn("token_count", F.size("text_tokenized").cast("long"))
    thresholds = None
    if "quality_quantile" in spec:
        frame, thresholds = quality_interval(frame, *spec["quality_quantile"], relative_error=config["quantile"]["relative_error"])
    else:
        frame = frame.sample(withReplacement=False, fraction=spec["sample_fraction"], seed=spec["sample_seed"])
    # Historical phase2 components excluded empty token arrays. Membership
    # exports use the positive-token pool for both phases.
    return add_hash(frame.filter(F.col("token_count") > 0)), thresholds
