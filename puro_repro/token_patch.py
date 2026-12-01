"""Lossless original-token recovery using public HF tokens as a Zstandard dictionary."""
from array import array
import sys

from .common import token_hash

CODEC = "zstd-dict-u32le-v1"


def _bytes(tokens):
    values = array("I", tokens)
    if values.itemsize != 4:
        raise ValueError("A 32-bit unsigned integer array is required")
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def encode_patch(original, canonical, *, validated=False):
    import zstandard as zstd
    # The exporter has already checked both fingerprints; avoid hashing every
    # token repeatedly while retaining validation for ordinary callers.
    if not validated:
        token_hash(original)
        token_hash(canonical)
    raw, dictionary = _bytes(original), _bytes(canonical)
    # Large documents must be able to reference the full public-token dictionary.
    window = min(27, max(10, (max(1, len(raw) + len(dictionary)) - 1).bit_length()))
    parameters = zstd.ZstdCompressionParameters.from_level(3, window_log=window)
    data = zstd.ZstdCompressionDict(dictionary, dict_type=zstd.DICT_TYPE_RAWCONTENT) if dictionary else None
    return zstd.ZstdCompressor(compression_params=parameters, dict_data=data).compress(raw)


def decode_patch(canonical, patch, original_length, expected_hash=None, *, validated_dictionary=False):
    import zstandard as zstd
    if canonical is None or patch is None or original_length is None or original_length < 0:
        raise ValueError("Missing or invalid token-patch input")
    if not validated_dictionary:
        token_hash(canonical)
    dictionary = _bytes(canonical)
    data = zstd.ZstdCompressionDict(dictionary, dict_type=zstd.DICT_TYPE_RAWCONTENT) if dictionary else None
    raw = zstd.ZstdDecompressor(dict_data=data).decompress(bytes(patch), max_output_size=max(1, original_length * 4))
    if len(raw) != original_length * 4:
        raise ValueError("Token-patch length differs from original length")
    values = array("I")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    tokens = values.tolist()
    if expected_hash is not None:
        if token_hash(tokens) != bytes(expected_hash):
            raise ValueError("Recovered token fingerprint differs from original SHA-256")
    elif any(x >= 2**31 for x in tokens):
        raise ValueError("Recovered token IDs exceed nonnegative int32")
    return tokens
