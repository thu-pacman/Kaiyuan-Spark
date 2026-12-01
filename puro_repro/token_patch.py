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


def encode_patch(original, canonical):
    import zstandard as zstd
    token_hash(original)
    token_hash(canonical)
    raw, dictionary = _bytes(original), _bytes(canonical)
    # Large documents must be able to reference the full public-token dictionary.
    window = min(27, max(10, (max(1, len(raw) + len(dictionary)) - 1).bit_length()))
    parameters = zstd.ZstdCompressionParameters.from_level(3, window_log=window)
    data = zstd.ZstdCompressionDict(dictionary, dict_type=zstd.DICT_TYPE_RAWCONTENT) if dictionary else None
    return zstd.ZstdCompressor(compression_params=parameters, dict_data=data).compress(raw)


def decode_patch(canonical, patch, original_length, expected_hash=None):
    import zstandard as zstd
    if canonical is None or patch is None or original_length is None or original_length < 0:
        raise ValueError("Missing or invalid token-patch input")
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
    actual = token_hash(tokens)
    if expected_hash is not None and actual != bytes(expected_hash):
        raise ValueError("Recovered token fingerprint differs from original SHA-256")
    return tokens
