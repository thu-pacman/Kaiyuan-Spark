"""The public fingerprint and immutable manifest contract."""
from __future__ import annotations

import hashlib
import json
import math
import numbers
from pathlib import Path

TOKEN_HASH_PREFIX = "puro-token-json-v1:"
MODEL_REVISION = "467086fdc507d674dbb041971f1e9cae3c6e2140"
MODEL_SHA256 = "5018a14b97edfbcd83e472160bcfca76f89f117b576bb7fa29d1db912f9702ff"
BASE_REVISION = "9bc9fe5cba2375cd083cb15b8f576620b943a7f6"
TOKENIZER_SHA256 = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
}


def token_hash(tokens):
    values = []
    for x in tokens:
        # Spark arrays and tokenizers return ordinary Python ints. Avoid an ABC
        # registry lookup for every token, retaining support for NumPy integers.
        if type(x) is not int:
            if isinstance(x, bool) or not isinstance(x, numbers.Integral):
                raise ValueError("Token IDs must be integers")
            x = int(x)
        if x < 0 or x >= 2**31:
            raise ValueError("Token IDs must be nonnegative int32 values")
        values.append(x)
    return hashlib.sha256((TOKEN_HASH_PREFIX + json.dumps(values, separators=(",", ":"))).encode()).digest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def shared_file_uri(path):
    """Asset snapshots are shared local files, independent of Hadoop defaultFS."""
    return Path(path).resolve().as_uri()


def verify_file(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}; expected={expected}, actual={actual}")


def verify_tokenizer(path):
    for name, expected in TOKENIZER_SHA256.items():
        verify_file(Path(path) / name, expected)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Completion markers and manifests are immutable too.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def finite_score(value):
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def checked_config(path):
    import yaml
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    if config.get("version") != 1 or config.get("phase") not in ("phase1", "phase2"):
        raise ValueError("Expected a version 1 phase1/phase2 reconstruction config")
    allowed = {"version", "phase", "catalog", "hf_inventory", "release", "raw_provenance", "metadata", "selection_mode",
               "nemotron", "scoring", "minhash", "quantile", "curriculum", "scope"}
    if set(config) != allowed:
        raise ValueError(f"Missing or unsupported config keys: {set(config) ^ allowed}")
    if config["selection_mode"] != "historical-membership":
        raise ValueError("Only selection_mode=historical-membership is supported")
    release = json.loads((path.parent / config["release"]).read_text())
    if release.get("version") != 1 or release["base_dataset_revision"] != BASE_REVISION:
        raise ValueError("Unsupported release identity")
    if config["metadata"] != release["metadata"] or config["metadata"]["status"] != "published":
        raise ValueError("Metadata identity differs from release lock")
    import re
    for field, length in [("revision", 40), ("manifest_sha256", 64)]:
        if not re.fullmatch("[0-9a-f]{" + str(length) + "}", config["metadata"].get(field, "")):
            raise ValueError(f"Invalid metadata {field}")
    for filename, digest in [(config["catalog"], release["catalog_sha256"]),
                             (config["hf_inventory"], release["hf_inventory_sha256"])]:
        verify_file(path.parent / filename, digest)
    provenance = release.get("raw_provenance")
    if not isinstance(provenance, dict) or set(provenance) != {"file", "sha256"}:
        raise ValueError("Release is missing the raw provenance lock")
    if config["raw_provenance"] != provenance["file"]:
        raise ValueError("Raw provenance identity differs from release lock")
    verify_file(path.parent / config["raw_provenance"], provenance["sha256"])
    scope = release.get("reproducibility_scope")
    if not isinstance(scope, dict) or set(scope) != {"file", "sha256"}:
        raise ValueError("Release is missing the reproducibility scope lock")
    verify_file(path.parent / scope["file"], scope["sha256"])
    if set(config["nemotron"]) != set(release["raw"]):
        raise ValueError("Nemotron component identities differ")
    for key, spec in config["nemotron"].items():
        if {"repo": spec["upstream_repo"], "revision": spec["observed_revision"], "subset": spec["subset"]} != release["raw"][key]:
            raise ValueError(f"Raw snapshot identity differs: {key}")
        expected = {"upstream_repo", "subset", "observed_revision", "historical_revision", "score", "dedup"}
        expected |= {"quality_quantile"} if key != "nemotron-synthetic-code" else {"sample_fraction", "sample_seed"}
        if set(spec) != expected:
            raise ValueError(f"Unknown or missing Nemotron options: {key}")
        if "quality_quantile" in spec and not 0 <= spec["quality_quantile"][0] <= spec["quality_quantile"][1] <= 1:
            raise ValueError("Invalid quality interval")
        if "sample_fraction" in spec and (not 0 <= spec["sample_fraction"] <= 1 or type(spec["sample_seed"]) is not int):
            raise ValueError("Invalid random sampling parameters")
        if spec["score"] not in (None, "preselect", "metadata.nemocurator_scores") or spec["dedup"] not in (None, "minhash"):
            raise ValueError("Unsupported scoring or deduplication method")
    catalog = json.loads((path.parent / config["catalog"]).read_text())
    expected_curriculum = dict(mode="uniform" if config["phase"] == "phase1" else "historical-progress",
        local_buckets=catalog["phase2_buckets"], score_bins=256, tie_hash_shards=64, random_bins=4096,
        relative_error=.01, null_score="lowest-quality", within_bucket=f"stable xxhash64 seed {catalog['curriculum_seed']}",
        replay_fraction=0 if config["phase"] == "phase1" else catalog["replay_ratio"])
    if config["curriculum"] != expected_curriculum:
        raise ValueError("Curriculum options differ from the frozen catalog; saved buckets cannot be reconfigured")
    if config["scoring"] != dict(repo="hkust-nlp/preselect-fasttext-classifier", revision=MODEL_REVISION,
            file="PreSelect-classifier.bin", sha256=MODEL_SHA256, label="__label__1", num_labels=2,
            output_dtype="float32", preprocessing="replace LF and CR with space; strip; lowercase; empty -> 0; no clamp"):
        raise ValueError("Unsupported scoring options")
    if config["quantile"] != dict(direction="desc", relative_error=.0001, tie_breaker_scale=1e-9,
                                    inclusive_bounds=True, tie_columns=["text_tokenized"]):
        raise ValueError("Unsupported quantile options")
    if config["minhash"] != dict(num_permutations=128, threshold=.7, seed=1234, ngram_size=5,
            min_length=5, language="en", representative="legacy monotonically_increasing_id; partition dependent"):
        raise ValueError("Unsupported MinHash options")
    return config


def implementation_identity():
    """Hash executable source, excluding docs and release pins; works without Git."""
    root = Path(__file__).resolve().parents[1]
    paths = sorted(list((root / "puro_repro").glob("*.py")) + list((root / "script").glob("*puro*.py"))
                   + [root / "requirements-puro-repro.txt"])
    return hashlib.sha256("\n".join(f"{p.relative_to(root)}:{file_sha256(p)}" for p in paths).encode()).hexdigest()
