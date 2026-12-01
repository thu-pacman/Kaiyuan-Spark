# Reconstructing Puro phase1 and phase2

Start with the [step-by-step quickstart](QUICKSTART_zh.md) and
[source composition tables](SOURCES.md). Clone branch `Puro-2B-v1`.
Running the raw Nemotron scoring/selection recipe alone does not require the
full metadata bundle; restoring the historical complete mixtures does.

The two configs in [`configs/Puro_2B/reconstruction`](../../configs/Puro_2B/reconstruction)
reconstruct the **historical document multiset and saved curriculum buckets**
from the public Puro components plus separately obtained NVIDIA Nemotron data.
They retain source IDs, original scores, token fingerprints and document IDs.
They produce explicit, deterministic uniform and curriculum document orderings.
They do not reproduce the byte layout or exact packed sequences of the original
training release. Original phase1 shuffling was unseeded; the historical uniform
implementation also depended on filenames and Spark row IDs.

```mermaid
flowchart LR
    H["Pinned public HF components"] --> T["Tokenize + sparse token repairs"]
    N["Separately downloaded Nemotron"] --> B["Batch tokenization"]
    T --> M["Verify historical fingerprint multiset"]
    B --> M
    S["Original scores + saved local progress"] --> P["Restored source components"]
    M --> P
    P --> P1["Phase1 uniform"]
    P1 --> R["Fixed 5% replay predicate"]
    P --> P2["Phase2 + historical transition"]
    R --> P2
    P2 --> C["Curriculum: bucket, hash, document ID"]
    P2 --> U["Uniform: hash, document ID"]
```

## Inputs and fixed identities

| Asset | Identity |
| --- | --- |
| Public components and tokenizer | `thu-pacman/Puro-2B@9bc9fe5cba2375cd083cb15b8f576620b943a7f6` |
| PreSelect model | `hkust-nlp/preselect-fasttext-classifier@467086fdc507d674dbb041971f1e9cae3c6e2140` |
| Model binary SHA-256 | `5018a14b97edfbcd83e472160bcfca76f89f117b576bb7fa29d1db912f9702ff` |
| Metadata | Fixed HF commit in `phase1.yaml` and `phase2.yaml`, under `reconstruction/v1/` |

`hf_inventory.json` records all 388 original Parquet paths, file sizes, SHA-256
values, source IDs and row counts. `catalog.json` describes 18 phase1 and 92
phase2 logical components. Phase2 has 15 sources with historical quality scores;
the other 77 remain explicitly unscored and use saved random progress. Scores
across different sources are not treated as a common numerical scale.

The existing HF Parquet components are already selected. Do not apply their
nominal sampling fractions a second time. Nemotron raw text is not redistributed
in this metadata release; obtain it under the upstream terms and arrange it as:

```text
/shared/raw-nemotron/
  Nemotron-CC-v2/High-Quality/**/*.parquet
  Nemotron-CC-v2/High-Quality-Synthetic/**/*.parquet
  Nemotron-Pretraining-Code-v1/Synthetic-Code/**/*.parquet
  Nemotron-CC-Math-v1/4plus/**/*.parquet
```

The source YAMLs record upstream revisions observed when this reconstruction
was prepared. The revisions of the **historical raw inputs were not recorded**;
the observed revisions must not be described as the original snapshots.
Reconstruction accepts a raw snapshot only if it contains every selected token
fingerprint with sufficient multiplicity. Missing documents cause failure. A
new upstream revision is not accepted as equivalent merely because its name
matches. A full reconstruction also checks every component's historical token
and row totals.

## What the two selection modes mean

The default `reconstruct_puro.py` mode restores saved membership. It tokenizes
the raw Nemotron text, joins the frozen SHA-256 mask, restores original scores
and saved curriculum progress, and verifies counts. For HQ and HQ-Synthetic it
also recomputes PreSelect on 2,048 retained original texts per source by default.
The score check fails on disagreement. This avoids relying on partition-sensitive
sampling to rediscover a historical random selection.

`audit_puro_recipe.py` independently re-runs the historical recipe:

| Nemotron component | Scoring / preprocessing | Phase1 selection | Phase2 selection |
| --- | --- | --- | --- |
| HQ | PreSelect; MinHash | quality quantiles 5%–25% | top 75% |
| HQ-Synthetic | PreSelect; MinHash | quality quantiles 5%–15% | top 5% |
| Synthetic-Code | no quality scorer, no additional dedup | Spark sample 10%, seed 42 | Spark sample 15%, seed 20260601 |
| Math 4plus | provider `metadata.nemocurator_scores`, no additional dedup | quality quantiles 5%–25% | top 5% |

PreSelect replaces LF/CR with spaces, strips, lowercases, predicts both labels,
and takes `__label__1`. Empty input scores zero. Historical output is float32;
values slightly above 1 are preserved. The model card's example cutoff of 0.5
is not the Puro filter.

MinHash requests 128 permutations, threshold 0.7, seed 1234, 5-word shingles,
minimum length 5 and English normalization. The implementation optimizes its
band/row layout. Quantile selection uses descending quality, Spark
`approxQuantile` relative error `1e-4`, inclusive bounds, and the historical
`xxhash64(cast(text_tokenized AS string))` tie perturbation scaled by `1e-9`.
Spark sampling, approximate quantiles and the legacy MinHash representative
choice depend on the input layout. A fresh recipe execution therefore reports
whether its selected multiset actually agrees with the historical mask; a seed
alone is not evidence that it does.

## Install and run

Use Python 3.9, Java 11 and Spark 3.4.1. Install the same environment on driver
and workers; no GPU framework is required for this path:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-puro-repro.txt
python -m zipfile -c /shared/puro_repro.zip puro_repro datafiner
```

HF snapshots, metadata and tokenizer paths must be visible at the **same local
path on every worker**, for example on NFS. Use `--hf-cache /shared/hf-cache`.
Parquet outputs and raw Nemotron input may instead use `hdfs://` or `obs://`
URIs supported by your Hadoop installation. Supply storage credentials through
your own Hadoop configuration, never through committed YAMLs.

```bash
spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro_repro.zip \
  script/reconstruct_puro.py \
  --config configs/Puro_2B/reconstruction/phase1.yaml \
  --raw-nemotron-root hdfs:///datasets/raw-nemotron \
  --hf-cache /shared/hf-cache \
  --output-root hdfs:///datasets/puro-reconstructed/v1/phase1

spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro_repro.zip \
  script/reconstruct_puro.py \
  --config configs/Puro_2B/reconstruction/phase2.yaml \
  --raw-nemotron-root hdfs:///datasets/raw-nemotron \
  --hf-cache /shared/hf-cache \
  --phase1-root hdfs:///datasets/puro-reconstructed/v1/phase1 \
  --output-root hdfs:///datasets/puro-reconstructed/v1/phase2
```

Optional offline paths are `--hf-data-root`, `--metadata-root`, `--tokenizer`
and `--model`. Offline assets undergo the same checksum checks. Full metadata
verification reads every bundle file once. Raw text is batch-tokenized and
persisted on disk while validation and joins run. Sources are independently
materialized to bound lineage and allow restart.

Outputs are immutable: an existing path fails. `--resume` only reuses completed
components/orderings with the identical build plan; an incomplete component
requires a fresh run root. No raw or previous dataset is overwritten.

## Curriculum and output contract

The saved phase2 local progress comes from at most 256 score bins × 64 hash
shards, or 4,096 random bins for unscored sources, followed by token-weighted
mapping to 376 local buckets. Missing quality scores historically belong at the
lowest-quality end. The published threshold CSV retained only 12 significant
digits, so `historical_thresholds.json` is diagnostic, not a lossless way to
recompute those bins. The metadata includes the actual full-precision
`local_progress` and `local_bucket` instead.

The phase1 replay predicate is
`pmod(xxhash64(text_tokenized, 'phase1', '20260601'), 1000000007) / 1000000007 < 0.05`.
The historical transition contains 32,858,672 replay documents and
21,933,027,646 replay tokens. It occupies 18 schedule buckets; the rest retains
the saved local bucket offset. The exact transition transforms and hash key
order are implemented in `puro_repro.build.schedule`.

Expected document-level totals, before packing:

| Pool | Documents | Tokens |
| --- | ---: | ---: |
| Phase1 | 657,633,510 | 438,835,130,204 |
| Phase2 components | 1,113,815,852 | 938,059,901,951 |
| Phase2 with replay | 1,146,674,524 | 959,992,929,597 |

Each output contains `components/SOURCE/data/`, `_BUILD_PLAN.json` and a final
`_COMPLETE.json`. Phase1 produces `uniform/`; phase2 produces both `uniform/`
and `curriculum/` from the same restored document multiset. Every ordered output
includes `_READ_ORDER.json`; consume its files in order and preserve the row
order within each Parquet file. Plain Spark `read.parquet()` does not promise
iteration order. The sort keys define the logical ordering independently of the
number of output partitions. This branch intentionally stops at document-level
Parquet; downstream packing must follow this explicit manifest. Disable both
file and document shuffling in the packer to preserve curriculum order.

`document_id` combines phase, source, original token SHA-256, score/progress
variant and duplicate occurrence. Equal text appearing twice remains two
occurrences. Separate score and progress sidecars are paired by ordinal within
equal token hashes, then regrouped with multiplicities; this cannot multiply
duplicate documents. For indistinguishable token-identical copies, the pairing
of historical metadata variants is canonical rather than an assertion about a
lost original row ID.

## Why public HF token repairs are needed

Detokenization can remove special tokens or clean punctuation spaces. Encoding
that public text again need not recover the original token array. The sparse
`patches/PHASE/SOURCE/` sidecars losslessly encode the original arrays for these
public HF documents outside the four separately obtained Nemotron subsets.
They contain both token fingerprints, original length and a Zstandard frame.
The dictionary is the re-encoded public token array serialized as little-endian
uint32 values; it is not duplicated in the sidecar. The codec is
`zstd-dict-u32le-v1`, implemented in `puro_repro.token_patch`.
The builder first verifies the complete public text fingerprint multiset against
membership plus repairs; it then restores original arrays and verifies their
SHA-256 and lengths. This also preserves original counters and replay decisions.
Repairs exclude raw text and token arrays from the four separately obtained
Nemotron subsets; the already public Terminal Corpus follows the HF path.
Every published patch is decompressed and checked against its original array
and SHA-256 during publication. Recovery repeats the SHA-256 check. The release
manifest defines the required files; any files from an unsealed staging attempt
outside that manifest are not release inputs.

## Validation and independent recipe audit

Run the source smoke test locally before a large reconstruction:

```bash
spark-submit --master 'local[4]' script/validate_puro_sample.py \
  --metadata-root /shared/hf-cache/PATH_TO_SNAPSHOT/reconstruction/v1 \
  --tokenizer /shared/hf-cache/PATH_TO_BASE_SNAPSHOT/qwen2_tokenizer \
  --hf-cache /shared/hf-cache \
  --output-root file:///shared/puro-smoke-v1

PURO_SPARK_TESTS=1 python -m unittest
```

`PURO_TEST_TOKENIZER=/shared/qwen2_tokenizer` also enables the batch-versus-single
tokenization test. To check a bounded real Nemotron sample without rebuilding
the full pool:

```bash
spark-submit --master 'local[8]' script/validate_nemotron_sample.py \
  --input hdfs:///datasets/raw-nemotron/Nemotron-CC-v2/High-Quality \
  --metadata-root /shared/metadata \
  --tokenizer /shared/qwen2_tokenizer \
  --model /shared/PreSelect-classifier.bin \
  --output file:///shared/nemotron-smoke-v1.json
```

The released validation recovered 407 historical HQ selections from 2,048 raw
examples and recomputed all 407 scores with zero error. It checks unique
historical occurrences because a bounded raw sample cannot be expected to
contain every duplicate copy from the entire upstream corpus.

The dictionary-patch smoke test restored all 48,818 Alpaca documents in each
phase. With replay, both orderings contained the same 51,225 document IDs and
7,280,650 tokens; see [`token_patch_validation.json`](token_patch_validation.json).

All 125 exported metadata components match their historical row/token totals.
Every score and progress metadata row was checked for missing or non-finite
values and valid progress/bucket ranges; see
[`metadata_value_validation.json`](metadata_value_validation.json).
All 102 public HF patch components passed row-by-row roundtrip checks against
their original token arrays and fingerprints; see
[`token_patch_export_validation.json`](token_patch_export_validation.json).
These checks do not imply that a full raw Nemotron reconstruction was run.

To audit a raw Nemotron recipe, including scoring and selection, run:

```bash
spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro_repro.zip \
  script/audit_puro_recipe.py \
  --config configs/Puro_2B/reconstruction/phase2.yaml \
  --source nemotron-high-quality \
  --input hdfs:///datasets/raw-nemotron/Nemotron-CC-v2/High-Quality \
  --tokenizer /shared/qwen2_tokenizer \
  --model /shared/PreSelect-classifier.bin \
  --historical-metadata /shared/metadata/progress/phase2/nemotron-high-quality/data \
  --output-root hdfs:///datasets/puro-recipe-audit/v1/hq
```

For YARN environments without shared tokenizer/dependency paths, an optional
archive named `puro_tokenizer` supplies the tokenizer and `puro_env` supplies
`lib/python3.9/site-packages`. `puro_repro.runtime` locates them through
`SparkFiles`. Driver and worker Python major/minor versions must still match.
Assets and input metadata otherwise require a shared filesystem.

Publisher-only scripts export membership/progress/scores from an externally
supplied private plan and export sparse token repairs. The publisher then runs
`compress_puro_token_repairs.py` to create and verify dictionary-compressed
patches from completed repair exports. The private plan is never
included in the public bundle. `puro_metadata_bundle.py create|verify ROOT`
hashes the release and rejects incomplete sets of components. No historical
full raw reconstruction is claimed solely from a small smoke test; the release
validation report records the actual checks performed.
The publisher keeps added LFS rules in `reconstruction/v1/.gitattributes` and
restores the original root attributes. It rejects root changes beyond appended
LFS rules belonging to this release prefix.
