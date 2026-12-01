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
    config = yaml.safe_load(Path(path).read_text())
    if config.get("version") != 1 or config.get("phase") not in ("phase1", "phase2"):
        raise ValueError("Expected a version 1 phase1/phase2 reconstruction config")
    if config.get("metadata", {}).get("status") not in ("published", "local-validation"):
        raise ValueError("Metadata release is not complete")
    return config
