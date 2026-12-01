import json
import os
import tempfile
import unittest
from pathlib import Path

from puro_repro.common import token_hash, verify_file, write_json
from puro_repro.recipe import preselect_probability


class ContractTests(unittest.TestCase):
    def test_publication_scopes_only_owned_lfs_rules(self):
        from script.publish_puro_metadata import scope_lfs_attributes
        original = b"original.parquet filter=lfs diff=lfs merge=lfs -text\n"
        rule = b"reconstruction/v1/patches/a.parquet filter=lfs diff=lfs merge=lfs -text\n"
        self.assertEqual(scope_lfs_attributes(original, original, "reconstruction/v1"), b"")
        self.assertEqual(scope_lfs_attributes(original, original + rule, "reconstruction/v1"),
                         b"patches/a.parquet filter=lfs diff=lfs merge=lfs -text\n")
        for changed in (b"modified\n" + rule,
                        original + rule.replace(b"reconstruction/v1/", b"other/"),
                        original + rule.replace(b"patches/a.parquet", b"../a.parquet")):
            with self.assertRaises(ValueError):
                scope_lfs_attributes(original, changed, "reconstruction/v1")

    def test_lossless_token_patch_and_rejected_corruption(self):
        from puro_repro.token_patch import encode_patch, decode_patch
        import zstandard
        for original, canonical in [([], []), ([1, 2, 3], []), ([0, 2**31 - 1], [17]),
                                    ([1, 2, 3, 4], [1, 3, 4])]:
            patch = encode_patch(original, canonical)
            self.assertEqual(encode_patch(original, canonical, validated=True), patch)
            self.assertEqual(decode_patch(canonical, patch, len(original), validated_dictionary=True), original)
            self.assertEqual(decode_patch(canonical, patch, len(original), token_hash(original)), original)
            with self.assertRaises(ValueError):
                decode_patch(canonical, patch, len(original) + 1)
            with self.assertRaises(ValueError):
                decode_patch(canonical, patch, len(original), b"x" * 32)
        broken = bytearray(encode_patch([2, 3], [1]))
        broken[-1] ^= 1
        with self.assertRaises((ValueError, zstandard.ZstdError)):
            decode_patch([1], broken, 2, token_hash([2, 3]))

    def test_token_patch_uses_large_public_dictionary(self):
        from puro_repro.token_patch import encode_patch, decode_patch
        canonical = list(range(65536)) * 12
        original = canonical[:1234] + [151643] + canonical[1234:]
        patch = encode_patch(original, canonical)
        self.assertLess(len(patch), len(original))
        self.assertEqual(decode_patch(canonical, patch, len(original), token_hash(original)), original)

    def test_hash_contract_and_invalid_ids(self):
        import hashlib
        import numpy as np
        self.assertEqual(token_hash([1, 23]), hashlib.sha256(b"puro-token-json-v1:[1,23]").digest())
        self.assertNotEqual(token_hash([1, 23]), token_hash([12, 3]))
        self.assertEqual(token_hash([np.int32(1), np.int64(23)]), token_hash([1, 23]))
        for value in ([1.5], [-1], [2**31], [True], [np.bool_(True)], [np.uint64(2**31)]):
            with self.assertRaises(ValueError):
                token_hash(value)

    def test_immutable_manifest_and_checksum(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "manifest.json"
            write_json(path, {"version": 1})
            with self.assertRaises(FileExistsError):
                write_json(path, {})
            with self.assertRaises(ValueError):
                verify_file(path, "0" * 64)

    def test_score_preprocessing_and_label(self):
        class Model:
            def predict(self, text, k):
                self.text, self.k = text, k
                return ["__label__0", "__label__1"], [0.2, 0.80001]
        model = Model()
        self.assertEqual(preselect_probability("\n Hello\rWORLD \n", model), 0.80001)
        self.assertEqual((model.text, model.k), ("hello world", 2))
        self.assertEqual(preselect_probability("  \n\r", model), 0)

    def test_catalog_complete_and_public_inventory(self):
        root = Path(__file__).resolve().parents[1] / "configs/Puro_2B/reconstruction"
        catalog = json.loads((root / "catalog.json").read_text())
        inventory = json.loads((root / "hf_inventory.json").read_text())
        self.assertEqual(len(catalog["sources"]), 110)
        self.assertEqual(len(inventory["files"]), 388)
        self.assertEqual(len({s["source_id"] for s in catalog["sources"] if s["phase"] == "phase2"}), 92)
        public = [s for s in catalog["sources"] if s["input_kind"] == "hf"]
        self.assertEqual(len(public), 102)
        self.assertEqual(sum(len(s["hf_paths"]) for s in public), 388)


@unittest.skipUnless(os.environ.get("PURO_SPARK_TESTS") == "1", "Set PURO_SPARK_TESTS=1 for local Spark integration")
class SparkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession
        cls.spark = (SparkSession.builder.master("local[2]").appName("puro-contract-tests")
                     .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "2")
                     .config("spark.hadoop.fs.defaultFS", "file:///")
                     .config("spark.sql.adaptive.enabled", "false").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def metadata(self, rows):
        return self.spark.createDataFrame(rows, "phase string, source_id string, token_sha256 binary, sequence_length long, token_count long, score double, local_progress double, local_bucket int, multiplicity long")

    def test_python_spark_hash_equivalence(self):
        from puro_repro.spark import add_hash
        rows = [([1, 23],), ([0, 2**31 - 1],), ([],)]
        actual = add_hash(self.spark.createDataFrame(rows, "text_tokenized array<int>")).collect()
        for row in actual:
            self.assertEqual(bytes(row.token_sha256), token_hash(row.text_tokenized))

    @unittest.skipUnless(os.environ.get("PURO_TEST_TOKENIZER"), "Set PURO_TEST_TOKENIZER to verified shared tokenizer assets")
    def test_batch_tokenizer_matches_individual_encoding(self):
        from puro_repro.build import tokenize
        from transformers import AutoTokenizer
        path = os.environ["PURO_TEST_TOKENIZER"]
        texts = [f"文档{i}. hello\n" for i in range(257)]
        raw = self.spark.createDataFrame([(t,) for t in texts], "text string").coalesce(1)
        restored = tokenize(raw, path, "sample", raw=True).collect()
        expected = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.assertEqual(len(restored), 257)
        for row in restored:
            self.assertEqual(row.text_tokenized, expected.encode(row.raw_text, add_special_tokens=False))
            self.assertEqual(bytes(row.token_sha256), token_hash(row.text_tokenized))

    def test_duplicate_preservation_and_partition_independence(self):
        from puro_repro.spark import add_hash, restore_documents, attach_scores
        raw = add_hash(self.spark.createDataFrame([("x", [1, 2]), ("x", [1, 2]), ("x", [3])], "source_id string, text_tokenized array<int>"))
        progress = self.metadata([("phase2", "x", token_hash([1, 2]), 2, 2, None, .1, 0, 2), ("phase2", "x", token_hash([3]), 1, 1, None, .9, 3, 1)])
        scores = self.metadata([("phase2", "x", token_hash([1, 2]), 2, 2, .3, None, None, 2), ("phase2", "x", token_hash([3]), 1, 1, .9, None, None, 1)])
        meta = attach_scores(progress, scores)
        a = restore_documents(raw, meta).collect()
        b = restore_documents(raw.repartition(3), attach_scores(progress.repartition(3), scores.repartition(2))).collect()
        self.assertEqual(len(a), 3)
        self.assertEqual(len({r.document_id for r in a}), 3)
        self.assertEqual(sorted(r.document_id for r in a), sorted(r.document_id for r in b))

    def test_missing_document_fails_and_raw_superset_is_allowed(self):
        from puro_repro.spark import add_hash, restore_documents
        raw = add_hash(self.spark.createDataFrame([("x", [1]), ("x", [2])], "source_id string, text_tokenized array<int>"))
        metadata = self.metadata([("phase1", "x", token_hash([1]), 1, 1, None, None, None, 1)])
        with self.assertRaises(ValueError):
            restore_documents(raw, metadata)
        self.assertEqual(restore_documents(raw, metadata, allow_excess=True).count(), 1)
        with self.assertRaises(ValueError):
            restore_documents(raw.filter("text_tokenized[0] = 2"), metadata, allow_excess=True)

    def test_hf_noninvertible_token_repairs(self):
        from puro_repro.spark import add_hash, restore_hf_documents
        raw = add_hash(self.spark.createDataFrame([("x", [1]), ("x", [1])], "source_id string, text_tokenized array<int>"))
        metadata = self.metadata([("phase1", "x", token_hash([2, 3]), 2, 2, None, None, None, 2)])
        repairs = self.spark.createDataFrame([("x", token_hash([2, 3]), token_hash([1]), [2, 3])], "source_id string, token_sha256 binary, hf_token_sha256 binary, text_tokenized array<int>")
        restored = restore_hf_documents(raw, metadata, repairs).collect()
        self.assertEqual([r.text_tokenized for r in restored], [[2, 3], [2, 3]])
        self.assertEqual(len({r.document_id for r in restored}), 2)
        with self.assertRaises(ValueError):
            restore_hf_documents(raw.limit(1), metadata, repairs)

    def test_hf_dictionary_patch_restores_duplicate_occurrences(self):
        from puro_repro.spark import add_hash, restore_hf_documents
        from puro_repro.token_patch import encode_patch
        raw = add_hash(self.spark.createDataFrame([("x", [1]), ("x", [1])], "source_id string, text_tokenized array<int>"))
        metadata = self.metadata([("phase1", "x", token_hash([2, 3]), 2, 2, None, None, None, 2)])
        patches = self.spark.createDataFrame([("x", token_hash([2, 3]), token_hash([1]), encode_patch([2, 3], [1]), 2)],
                    "source_id string, token_sha256 binary, hf_token_sha256 binary, token_patch binary, original_length int")
        restored = restore_hf_documents(raw, metadata, patches).collect()
        self.assertEqual([r.text_tokenized for r in restored], [[2, 3], [2, 3]])
        self.assertEqual(len({r.document_id for r in restored}), 2)

    def test_missing_score_column_fails(self):
        from puro_repro.spark import score_column
        raw = self.spark.createDataFrame([(1,)], "id int")
        with self.assertRaises(ValueError):
            score_column(raw, "missing.score")

    def test_quality_interval_uses_high_score_as_high_quality(self):
        from puro_repro.recipe import quality_interval
        rows = self.spark.createDataFrame([([i], float(i)) for i in range(100)], "text_tokenized array<int>, score double")
        chosen, bounds = quality_interval(rows, 0, .05, relative_error=0)
        self.assertGreaterEqual(min(r.score for r in chosen.collect()), 94)
        self.assertAlmostEqual(max(bounds), 99, places=7)

    def test_lazy_minhash_import_and_unique_documents(self):
        from datafiner.deduplication.minhash import MinHash
        from datafiner.register import CLASS_REGISTRY
        self.assertIs(CLASS_REGISTRY["MinHash"], MinHash)
        frame = self.spark.createDataFrame([("alpha beta gamma delta epsilon zeta",), ("unique other content with many words",)], "text string")
        result = MinHash(self.spark, 128, .7, 2, seed=1234).minhash(frame)
        self.assertEqual(result.count(), 2)

    def test_ordered_output_manifest_and_no_overwrite(self):
        from puro_repro.build import write_ordered
        from pyspark.sql import functions as F
        frame = self.spark.createDataFrame([(3, 1), (1, 1), (2, 1)], "key int, token_count long")
        with tempfile.TemporaryDirectory() as root:
            output = root + "/ordered"
            write_ordered(self.spark, frame, output, ["key"], 2)
            manifest = json.loads(Path(output, "_READ_ORDER.json").read_text())
            from puro_repro.spark import read_json
            self.assertEqual(read_json(self.spark, output + "/_READ_ORDER.json"), manifest)
            import pyarrow.parquet as pq
            keys = [v for f in manifest["files"] for v in pq.read_table(Path(output, f), columns=["key"]).column("key").to_pylist()]
            self.assertEqual(keys, [1, 2, 3])
            with self.assertRaises(FileExistsError):
                write_ordered(self.spark, frame, output, ["key"], 2)


if __name__ == "__main__":
    unittest.main()
