"""Optional YARN archive assets; also works with an ordinary shared environment."""
import os
import sys
from functools import lru_cache
from pathlib import Path


def worker_dependencies():
    from pyspark import SparkFiles
    root = Path(SparkFiles.get("puro_env")) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    if root.is_dir() and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@lru_cache(maxsize=2)
def load_tokenizer(path):
    worker_dependencies()
    from pyspark import SparkFiles
    from transformers import AutoTokenizer
    from .common import verify_tokenizer
    distributed = Path(SparkFiles.get("puro_tokenizer"))
    if distributed.is_dir():
        path = str(distributed)
    verify_tokenizer(path)
    return AutoTokenizer.from_pretrained(path, local_files_only=True)
