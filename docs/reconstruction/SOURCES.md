# Puro-2B source composition / 数据来源组成

This table describes the complete recipe, including four Nemotron families that must be obtained separately. It is generated from the frozen source catalog. Phase2 shares exclude the phase1 replay transition. Token figures in B are rounded; document counts are exact.

完整配方包含需要从 NVIDIA 单独获取的四类 Nemotron。`HF text` 表示文本位于本仓库的 phase1/phase2；`NVIDIA raw` 表示必须另行获取原始文本。表中有原始质量分数的 source 各自使用自己的评分尺度，不能跨 source 直接比较。

## Four Nemotron recipes / 四类 Nemotron 配方

| Source | Score / 分数 | Phase1 | Phase2 |
| --- | --- | --- | --- |
| High-Quality | PreSelect, MinHash seed 1234 | quality rank 5%–25% | top 75% |
| High-Quality-Synthetic | PreSelect, MinHash seed 1234 | quality rank 5%–15% | top 5% |
| Synthetic-Code | unscored / 无质量分数 | sample 10%, seed 42 | sample 15%, seed 20260601 |
| CC-Math 4plus | metadata.nemocurator_scores | quality rank 5%–25% | top 5% |

Quality rank is measured from highest quality. These are source-level selection rules, not cross-source mixture weights. The raw HQ/HQ-Synthetic inputs additionally undergo the configured MinHash deduplication.

## Phase totals / 阶段总量

| Pool | Documents | Tokens (B) | Public HF text tokens (B) | Separately obtained Nemotron tokens (B) |
| --- | ---: | ---: | ---: | ---: |
| phase1 | 657,633,510 | 438.835 | 205.098 | 233.737 |
| phase2 | 1,113,815,852 | 938.060 | 422.346 | 515.714 |

The phase2 training mixture adds 32,858,672 phase1 replay documents (21.933B tokens). This is repeated exposure from phase1, not another independent source.

## phase1: 18 sources

| Source ID | Domain | Documents | Tokens (B) | Share | Original score | Text input |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `nemotron-high-quality` | en | 140,837,400 | 107.506 | 24.50% | yes / 有 | NVIDIA raw |
| `nemotron-high-quality-synthetic` | en | 279,175,907 | 97.667 | 22.26% | yes / 有 | NVIDIA raw |
| `fineweb-edu-dedup` | en | 57,924,543 | 59.795 | 13.63% | yes / 有 | HF text |
| `arxiv` | en | 1,558,306 | 28.932 | 6.59% | no / 无 | HF text |
| `cosmopedia-v2` | en | 39,134,000 | 27.411 | 6.25% | no / 无 | HF text |
| `fineweb-edu-chinese-dedup-cleaned` | cn | 14,858,468 | 19.735 | 4.50% | yes / 有 | HF text |
| `nemotron-synthetic-code` | code | 31,269,702 | 17.088 | 3.89% | no / 无 | NVIDIA raw |
| `fineweb-edu-chinese-v2.2-3_4-top20` | cn | 11,474,094 | 16.505 | 3.76% | yes / 有 | HF text |
| `swallow-code-v2` | code | 7,166,347 | 14.121 | 3.22% | yes / 有 | HF text |
| `nemotron-cc-math-v1-4plus` | math | 9,280,539 | 11.476 | 2.61% | yes / 有 | NVIDIA raw |
| `chinesewebtext2-highquality-top50` | cn | 25,529,283 | 11.047 | 2.52% | yes / 有 | HF text |
| `finemath` | math | 6,699,493 | 10.099 | 2.30% | yes / 有 | HF text |
| `swallow-math-v2` | math | 7,782,738 | 9.989 | 2.28% | no / 无 | HF text |
| `python-edu` | code | 7,678,447 | 3.414 | 0.78% | yes / 有 | HF text |
| `undl-zh2en-aligned` | cn | 15,331,650 | 1.752 | 0.40% | no / 无 | HF text |
| `baidu-baike` | cn | 587,820 | 1.193 | 0.27% | no / 无 | HF text |
| `finewiki-zh` | cn | 1,295,955 | 1.100 | 0.25% | no / 无 | HF text |
| `alpaca-zh` | cn | 48,818 | 0.007 | 0.00% | no / 无 | HF text |

## phase2: 92 sources

| Source ID | Domain | Documents | Tokens (B) | Share | Original score | Text input |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `nemotron-high-quality` | en | 528,185,018 | 447.968 | 47.75% | yes / 有 | NVIDIA raw |
| `megamath-megamath-text-code-block` | math | 50,173,857 | 42.766 | 4.56% | no / 无 | HF text |
| `nemotron-high-quality-synthetic` | en | 139,722,815 | 39.640 | 4.23% | yes / 有 | NVIDIA raw |
| `fineweb-edu-chinese-dedup-cleaned` | cn | 24,581,110 | 34.790 | 3.71% | yes / 有 | HF text |
| `pac-ultradata-math__ultradata-math-l2-preview` | math | 13,707,851 | 34.434 | 3.67% | no / 无 | HF text |
| `dclm-dedup` | en | 48,059,199 | 33.767 | 3.60% | yes / 有 | HF text |
| `pac-fineweb-edu-v2-2__4-5` | cn | 17,787,395 | 28.110 | 3.00% | yes / 有 | HF text |
| `cosmopedia-v2` | en | 39,134,000 | 27.411 | 2.92% | no / 无 | HF text |
| `nemotron-synthetic-code` | code | 46,912,409 | 25.635 | 2.73% | no / 无 | NVIDIA raw |
| `pac-ultradata-math__ultradata-math-l3-textbook-exercise-synthetic` | math | 26,005,670 | 24.679 | 2.63% | no / 无 | HF text |
| `pac-ultradata-math__ultradata-math-l3-qa-synthetic` | math | 27,113,894 | 23.385 | 2.49% | no / 无 | HF text |
| `pac-ultradata-math__ultradata-math-l3-conversation-synthetic` | math | 16,881,040 | 18.430 | 1.96% | no / 无 | HF text |
| `chinesewebtext2-highquality-top50` | cn | 38,836,028 | 17.504 | 1.87% | yes / 有 | HF text |
| `pac-ultradata-math__ultradata-math-l3-multi-style-synthetic` | math | 11,445,446 | 17.404 | 1.86% | no / 无 | HF text |
| `pac-coderforge__trajectories-tokenized-qwencoder` | code | 357,405 | 15.778 | 1.68% | yes / 有 | HF text |
| `megamath-megamath-web-pro` | math | 14,978,856 | 13.451 | 1.43% | yes / 有 | HF text |
| `swallow-math-v2` | math | 10,373,722 | 13.317 | 1.42% | no / 无 | HF text |
| `open-web-math` | math | 6,315,233 | 13.230 | 1.41% | yes / 有 | HF text |
| `swallow-code-v2` | code | 4,308,390 | 9.296 | 0.99% | yes / 有 | HF text |
| `finewiki-en` | en | 6,614,655 | 8.736 | 0.93% | no / 无 | HF text |
| `automathtext` | math | 4,936,292 | 8.714 | 0.93% | yes / 有 | HF text |
| `zh-dedup-global-pac-score` | cn | 13,028,273 | 5.772 | 0.62% | yes / 有 | HF text |
| `stackexchange` | code | 8,948,151 | 5.539 | 0.59% | no / 无 | HF text |
| `pac-python-code-large__python-code-large` | code | 2,207,240 | 4.369 | 0.47% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__dataset-adapters` | sft | 226,313 | 3.956 | 0.42% | no / 无 | HF text |
| `sft-jiuzhang3-0-corpus-pt-cot` | sft | 4,381,357 | 3.575 | 0.38% | no / 无 | HF text |
| `nemotron-cc-math-v1-4plus` | math | 2,258,394 | 2.470 | 0.26% | yes / 有 | NVIDIA raw |
| `pac-github-top-code__train` | code | 704,846 | 1.479 | 0.16% | no / 无 | HF text |
| `pac-stem-reasoning-complex__data` | math | 118,255 | 1.208 | 0.13% | no / 无 | HF text |
| `baidu-baike` | cn | 587,820 | 1.193 | 0.13% | no / 无 | HF text |
| `finewiki-zh` | cn | 1,295,955 | 1.100 | 0.12% | no / 无 | HF text |
| `pac-codeforces-cots__solutions` | code | 47,780 | 0.661 | 0.07% | no / 无 | HF text |
| `tulu-3-sft-0225` | sft | 866,137 | 0.640 | 0.07% | no / 无 | HF text |
| `pac-codeforces-cots__solutions-decontaminated` | code | 40,665 | 0.553 | 0.06% | no / 无 | HF text |
| `pac-toolbench__data` | sft | 188,304 | 0.470 | 0.05% | no / 无 | HF text |
| `pac-numinamath-cot__data` | math | 859,594 | 0.439 | 0.05% | no / 无 | HF text |
| `pac-toolmind-web-qa__toolmind-web-qa` | sft | 12,425 | 0.427 | 0.05% | no / 无 | HF text |
| `pac-codeforces-cots__solutions-w-editorials` | code | 29,180 | 0.352 | 0.04% | no / 无 | HF text |
| `pac-toolmind__graph-syn-datasets` | sft | 163,180 | 0.303 | 0.03% | no / 无 | HF text |
| `pac-codeforces-cots__solutions-w-editorials-decontaminated` | code | 24,490 | 0.290 | 0.03% | no / 无 | HF text |
| `pac-codeforces-cots__test-input-generator` | code | 20,620 | 0.245 | 0.03% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__debugging-medium-debugging` | sft | 11,467 | 0.232 | 0.02% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__scientific-computing-medium-scientific_computing` | sft | 13,483 | 0.230 | 0.02% | no / 无 | HF text |
| `pac-jupyter-agent__data` | code | 102,778 | 0.229 | 0.02% | yes / 有 | HF text |
| `pac-nemotron-terminal-corpus__data-science-medium-data_science` | sft | 11,645 | 0.225 | 0.02% | no / 无 | HF text |
| `pac-codeforces-cots__solutions-short-and-long-decontaminated` | code | 16,266 | 0.223 | 0.02% | no / 无 | HF text |
| `pac-toolmind__open-datasets` | sft | 205,431 | 0.222 | 0.02% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__security-medium-security` | sft | 11,046 | 0.204 | 0.02% | no / 无 | HF text |
| `slimorca` | sft | 517,982 | 0.199 | 0.02% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__file-operations-medium-file_operations` | sft | 10,291 | 0.199 | 0.02% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__software-engineering-medium-software_engineering` | sft | 10,602 | 0.191 | 0.02% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__system-administration` | sft | 7,776 | 0.141 | 0.02% | no / 无 | HF text |
| `pac-codeforces-cots__solutions-w-editorials-py` | code | 11,672 | 0.141 | 0.02% | no / 无 | HF text |
| `pac-codeforces-cots__solutions-py` | code | 9,556 | 0.132 | 0.01% | no / 无 | HF text |
| `pac-fineproofs-sft__data` | math | 4,281 | 0.130 | 0.01% | yes / 有 | HF text |
| `pac-multi-turn-long-context__question-answering` | sft | 3,000 | 0.126 | 0.01% | no / 无 | HF text |
| `pac-codeforces-cots__solutions-w-editorials-py-decontaminated` | code | 9,796 | 0.116 | 0.01% | no / 无 | HF text |
| `pac-longalpaca__longalpaca-12k` | sft | 12,000 | 0.115 | 0.01% | no / 无 | HF text |
| `pac-organic-cot__organic-cot-reasoning-sft` | sft | 194,958 | 0.113 | 0.01% | no / 无 | HF text |
| `pac-codeforces-cots__solutions-py-decontaminated` | code | 8,133 | 0.110 | 0.01% | no / 无 | HF text |
| `pac-openthoughts-agent__data` | sft | 15,209 | 0.109 | 0.01% | no / 无 | HF text |
| `pac-codeforces-cots__checker-interactor` | code | 35,718 | 0.106 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__data-querying-medium-data_querying` | sft | 4,535 | 0.088 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__dependency-management` | sft | 4,994 | 0.079 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__security` | sft | 4,977 | 0.076 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__software-engineering` | sft | 4,957 | 0.075 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__dependency-management-medium-dependency_management` | sft | 4,941 | 0.075 | 0.01% | no / 无 | HF text |
| `pac-github-top-code__validation` | code | 34,506 | 0.074 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__data-science` | sft | 4,976 | 0.064 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__data-querying` | sft | 5,000 | 0.063 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__scientific-computing` | sft | 4,999 | 0.060 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__debugging` | sft | 4,965 | 0.060 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__data-processing-medium-data_processing` | sft | 3,343 | 0.058 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__data-processing` | sft | 4,987 | 0.057 | 0.01% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__file-operations` | sft | 4,954 | 0.057 | 0.01% | no / 无 | HF text |
| `pac-multi-turn-long-context__summarization` | sft | 1,500 | 0.037 | 0.00% | no / 无 | HF text |
| `pac-longcodeu__cu-dfa` | code | 500 | 0.017 | 0.00% | no / 无 | HF text |
| `pac-multi-turn-long-context__needle-in-haystack` | sft | 500 | 0.016 | 0.00% | no / 无 | HF text |
| `pac-multi-turn-long-context__question-answering-single_turn-question_answering` | sft | 1,150 | 0.016 | 0.00% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__data-science-mixed-data_science` | sft | 944 | 0.013 | 0.00% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__data-processing-mixed-data_processing` | sft | 957 | 0.013 | 0.00% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__debugging-mixed-debugging` | sft | 950 | 0.013 | 0.00% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__file-operations-mixed-file_operations` | sft | 851 | 0.012 | 0.00% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__security-mixed-security` | sft | 987 | 0.012 | 0.00% | no / 无 | HF text |
| `pac-multi-turn-long-context__summarization-single_turn-summarization` | sft | 597 | 0.011 | 0.00% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__scientific-computing-mixed-scientific_computing` | sft | 1,000 | 0.011 | 0.00% | no / 无 | HF text |
| `pac-nemotron-terminal-corpus__model-training` | sft | 214 | 0.007 | 0.00% | no / 无 | HF text |
| `alpaca-zh` | cn | 48,818 | 0.007 | 0.00% | no / 无 | HF text |
| `pac-multi-turn-long-context__needle-in-haystack-single_turn-needle_in_haystack` | sft | 500 | 0.007 | 0.00% | no / 无 | HF text |
| `pac-multi-turn-long-context__few-shot-learning` | sft | 398 | 0.003 | 0.00% | no / 无 | HF text |
| `pac-multi-turn-long-context__few-shot-learning-single_turn-few_shot_learning` | sft | 398 | 0.003 | 0.00% | no / 无 | HF text |
| `pac-toolbench__benchmark` | sft | 1,100 | 0.000 | 0.00% | no / 无 | HF text |

## Meaning of the fields / 字段说明

- Source ID is the logical source identifier used by reconstruction; the machine-readable catalog maps it to public HF component IDs and files.
- Original score means a historical quality score is available. An unscored source remains null; a new scorer is not invented for it.
- The full recipe has 18 phase1 and 92 phase2 logical sources. Public text covers 14 phase1 and 88 phase2 sources; four per phase require the separately obtained raw Nemotron inputs.
- A phase2 source with no score uses its recorded random curriculum progress, rather than numerical comparison with another source.

See the [usage guide](https://github.com/thu-pacman/Kaiyuan-Spark/blob/Puro-2B-v1.1/docs/reconstruction/QUICKSTART_zh.md) for runnable commands, and [phase1/phase2 configs](https://github.com/thu-pacman/Kaiyuan-Spark/tree/Puro-2B-v1.1/configs/Puro_2B/reconstruction) for pinned assets and exact settings.
