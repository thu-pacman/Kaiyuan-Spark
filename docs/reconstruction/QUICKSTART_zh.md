# Puro-2B 数据复现：先选你要做的事

代码分支是 **[`Puro-2B-v1`](https://github.com/thu-pacman/Kaiyuan-Spark/tree/Puro-2B-v1)**。
[phase1 配置](https://github.com/thu-pacman/Kaiyuan-Spark/blob/Puro-2B-v1/configs/Puro_2B/reconstruction/phase1.yaml) 和
[phase2 配置](https://github.com/thu-pacman/Kaiyuan-Spark/blob/Puro-2B-v1/configs/Puro_2B/reconstruction/phase2.yaml)
是运行入口。[完整 source 组成表](https://huggingface.co/datasets/thu-pacman/Puro-2B/blob/main/SOURCES.md) 列出了每个来源的文档数、token 数、分数可用性和输入位置。

| 你的目标 | 看哪一节 | 是否需要 114 GB 辅助元数据 |
| --- | --- | --- |
| 从原始 Nemotron 重跑打分、去重、筛选或随机抽样 | A | 不需要；只在额外比对历史名单时下载对应 source 的名单 |
| 恢复完整 phase1/phase2 的历史入选文档、source、分数和课程顺序 | B | 需要；程序自动下载、校验和使用 |
| 直接读取 HF 已发布的文本 | C | 不需要 |

`phase1/`、`phase2/` 是已经发布的文本数据。`reconstruction/v1/` 是用于恢复历史选择与顺序的辅助元数据，**不是另一份可以直接训练的文本数据**。无需手工合并里面的 Parquet。

## 共同准备：代码和环境

使用 Python 3.9、Java 11、Spark 3.4.1。YARN 的 driver 和 worker 需要相同的 Python 依赖。

```bash
git clone --branch Puro-2B-v1 --single-branch https://github.com/thu-pacman/Kaiyuan-Spark.git
cd Kaiyuan-Spark
# 请换成所有 worker 都能以相同路径读取的共享目录，例如 NFS。
mkdir -p /shared/puro-repro
python3.9 -m venv /shared/puro-repro/env
. /shared/puro-repro/env/bin/activate
pip install -r requirements-puro-repro.txt
export PYSPARK_PYTHON=/shared/puro-repro/env/bin/python
python -m zipfile -c /shared/puro-repro/puro_repro.zip puro_repro datafiner
```

下文的 `/shared/` 和 `hdfs:///datasets/` 都是需要替换的路径示例，不依赖作者的服务器。单机检查可把 `--master yarn --deploy-mode client` 换成 `--master 'local[4]'`；原始数据和输出也可以使用本地文件 URI。

<a id="nemotron-recipe"></a>

## A. 只重跑 Nemotron 的原始配方

### A1. 准备原始文本

这四类原始文本需要从 NVIDIA 上游获取，并遵守上游访问条件。当前配置记录了观察到的 revision；历史训练输入的 revision 未留存，已明确标为 `unknown`。

| `--source` 参数 | 上游数据 | `--input` 示例 |
| --- | --- | --- |
| `nemotron-high-quality` | [Nemotron-CC-v2 / High-Quality](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) | `hdfs:///datasets/raw-nemotron/Nemotron-CC-v2/High-Quality` |
| `nemotron-high-quality-synthetic` | [Nemotron-CC-v2 / High-Quality-Synthetic](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) | `hdfs:///datasets/raw-nemotron/Nemotron-CC-v2/High-Quality-Synthetic` |
| `nemotron-synthetic-code` | [Nemotron-Pretraining-Code-v1 / Synthetic-Code](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Code-v1) | `hdfs:///datasets/raw-nemotron/Nemotron-Pretraining-Code-v1/Synthetic-Code` |
| `nemotron-cc-math-v1-4plus` | [Nemotron-CC-Math-v1 / 4plus](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1) | `hdfs:///datasets/raw-nemotron/Nemotron-CC-Math-v1/4plus` |

每个输入目录可递归包含多个 Parquet，文本列为 `text`。Math 还需要上游的 `metadata.nemocurator_scores`。只试一个 source 时，只准备它的原始数据即可。

### A2. 下载固定的 tokenizer 和 PreSelect 模型

下面只下载 tokenizer 和模型，不会下载 phase1/phase2 文本或整套辅助元数据。HQ 和 HQ-Synthetic 使用这个 PreSelect；Synthetic-Code 不打质量分，Math 使用提供方已有分数。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download

snapshot_download(
    "thu-pacman/Puro-2B", repo_type="dataset",
    revision="9bc9fe5cba2375cd083cb15b8f576620b943a7f6",
    allow_patterns=["qwen2_tokenizer/*"],
    local_dir="/shared/puro-repro/base",
)
hf_hub_download(
    "hkust-nlp/preselect-fasttext-classifier", "PreSelect-classifier.bin",
    revision="467086fdc507d674dbb041971f1e9cae3c6e2140",
    local_dir="/shared/puro-repro/preselect",
)
PY
```

PreSelect 的 SHA-256 为 `5018a14b97edfbcd83e472160bcfca76f89f117b576bb7fa29d1db912f9702ff`，脚本会校验。Puro 使用质量分位区间筛选，**不是模型示例里的固定 0.5 cutoff**。

### A3. 运行打分和筛选

以 phase2 的 HQ 为例：

```bash
spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro-repro/puro_repro.zip \
  script/audit_puro_recipe.py \
  --config configs/Puro_2B/reconstruction/phase2.yaml \
  --source nemotron-high-quality \
  --input hdfs:///datasets/raw-nemotron/Nemotron-CC-v2/High-Quality \
  --tokenizer /shared/puro-repro/base/qwen2_tokenizer \
  --model /shared/puro-repro/preselect/PreSelect-classifier.bin \
  --output-root hdfs:///datasets/puro-recipe-v1/phase2/nemotron-high-quality
```

换成 `phase1.yaml` 就运行 phase1 配方；换 `--source` 和 `--input` 就运行表中的其他 source。每次指定新的输出路径，脚本拒绝覆盖已有输出。

| Source | 评分和去重 | Phase1 | Phase2 |
| --- | --- | --- | --- |
| HQ | PreSelect；MinHash | 质量从高到低第 5%–25% | top 75% |
| HQ-Synthetic | PreSelect；MinHash | 质量从高到低第 5%–15% | top 5% |
| Synthetic-Code | 无额外评分、无额外去重 | 随机 10%，seed `42` | 随机 15%，seed `20260601` |
| Math 4plus | 上游 `metadata.nemocurator_scores` | 质量从高到低第 5%–25% | top 5% |

输出中的 `data/` 是本次配方筛选后的文档级 Parquet，保留 token、指纹和质量分数（无分数的 source 为 null）；`_AUDIT.json` 记录阈值、文档数和 token 数。

首次可用少量输入文件检查环境。分位数是针对本次输入集合计算的，完整执行应使用该 source 的完整输入。Spark 抽样、近似分位数和旧 MinHash 代表文档的选择受输入分片影响，因此相同 seed 不能单独证明入选文档与历史版本完全一致。

<a id="compare-one-source"></a>

### A4. 可选：只下载一个 source 的历史名单进行比对

例如，只检查 phase2 HQ 的历史入选集合，不必下载其他 source 的 metadata：

```bash
python - <<'PY'
from pathlib import Path
import yaml
from huggingface_hub import snapshot_download

config = yaml.safe_load(Path("configs/Puro_2B/reconstruction/phase2.yaml").read_text())
snapshot_download(
    "thu-pacman/Puro-2B", repo_type="dataset",
    revision=config["metadata"]["revision"],
    allow_patterns=["reconstruction/v1/progress/phase2/nemotron-high-quality/**"],
    local_dir="/shared/puro-repro/one-source",
)
PY
```

在 A3 命令中增加以下参数，并使用新的输出目录：

```text
--historical-metadata file:///shared/puro-repro/one-source/reconstruction/v1/progress/phase2/nemotron-high-quality/data
```

`_AUDIT.json` 会报告 `missing`、`extra` 和 `historical_membership_verified`。不提供名单时，该标志为 false，表示尚未比对历史集合；它本身不是程序报错。Phase1 对应的名单目录是 `membership/phase1/SOURCE/data`。

<a id="full-reconstruction"></a>

## B. 恢复完整 phase1 / phase2，并保留 source、score、课程桶

这个入口使用冻结的历史文档指纹名单、原始分数和课程进度来恢复完整混合池。它不会重新发现随机抽样名单或全量重新打分；HQ/HQ-Synthetic 默认在保留的原始文本上各抽取最多 2,048 条重新计算 PreSelect 作为核验。需要独立重跑完整打分和筛选时，使用 A。

先按 A1 的目录树准备全部四类原始 Nemotron。脚本还会自动下载所需的公共 HF 文本、约 **114 GB** 的元数据、固定 tokenizer 和模型。公共 HF 文本文件约为 phase1 **276 GB**、phase2 **451 GB**，不包含需要单独获取的四类 NVIDIA 原始文本。共享缓存可供两个阶段和各 worker 复用。

### B1. 先构建 phase1

```bash
spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro-repro/puro_repro.zip \
  script/reconstruct_puro.py \
  --config configs/Puro_2B/reconstruction/phase1.yaml \
  --raw-nemotron-root hdfs:///datasets/raw-nemotron \
  --hf-cache /shared/puro-repro/hf-cache \
  --output-root hdfs:///datasets/puro-reproduced-v1/phase1
```

### B2. 使用完成的 phase1 构建 phase2

```bash
spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro-repro/puro_repro.zip \
  script/reconstruct_puro.py \
  --config configs/Puro_2B/reconstruction/phase2.yaml \
  --raw-nemotron-root hdfs:///datasets/raw-nemotron \
  --hf-cache /shared/puro-repro/hf-cache \
  --phase1-root hdfs:///datasets/puro-reproduced-v1/phase1 \
  --output-root hdfs:///datasets/puro-reproduced-v1/phase2
```

无需手工下载、拼接 `membership/`、`progress/`、`scores/` 或 `patches/`，脚本会按配置中的固定 revision 读取并校验它们。只有已完成且构建计划一致的组件可以用 `--resume` 复用；不完整输出需要换新目录。

### B3. 使用输出

```text
puro-reproduced-v1/
  phase1/
    components/SOURCE/data/     每个来源的文档及标注
    uniform/                   Phase1 均匀顺序
    _COMPLETE.json              全阶段成功标记
  phase2/
    components/SOURCE/data/     每个来源的文档及标注
    uniform/                   同一批文档的均匀顺序
    curriculum/                同一批文档的课程顺序，含 phase1 replay
    _COMPLETE.json              全阶段成功标记
```

| 输出字段/文件 | 用途 |
| --- | --- |
| `source_id`、`dataset_id` | 来源追溯 |
| `document_id` | 文档及重复出现次数的稳定标识 |
| `text_tokenized` | 恢复的原始 token 数组 |
| `score`、`score_direction` | source 自己的原始质量分数及方向；未评分来源为 null |
| `local_progress`、`local_bucket` | source 内的历史课程位置 |
| `schedule_bucket`、`order_key` | phase2 含 replay 的课程位置和桶内次序 |
| `_READ_ORDER.json` | 有序输出的 Parquet 文件读取顺序 |

UD/CMA 应读取对应 `uniform/` 或 `curriculum/` 下的 `_READ_ORDER.json`，按列出的文件顺序和文件内行顺序消费。输出是文档级 Parquet；打包成训练样本是后续步骤。打包时关闭文件和文档 shuffle，才能保留课程顺序。这里恢复历史文档集合和课程进度，使用新的确定性文档顺序；未恢复原 packed 字节布局。

<a id="read-text"></a>

## C. 只读取已发布文本

这条路径不需要 clone 代码，也不需要辅助 metadata：

```bash
pip install datasets
```

```python
from datasets import load_dataset

data = load_dataset(
    "thu-pacman/Puro-2B", "phase2", split="train", streaming=True,
    revision="9bc9fe5cba2375cd083cb15b8f576620b943a7f6",
)
row = next(iter(data))
print(row["source_component_id"], row["token_count"])
print(row["text"][:500])
```

把 `phase2` 换成 `phase1` 即可读取另一阶段。这里的文本文件不是最终课程排列，也没有完整原始 score；需要这些标注与顺序时使用 B。

## HF 各目录到底是什么

| 路径 | 含义 | 需要自己合并吗 |
| --- | --- | --- |
| `phase1/`、`phase2/` | 公开的 component 文本 Parquet | C 可直接按 HF config 读取；B 自动处理 |
| `qwen2_tokenizer/` | 原始 tokenizer | A 下载；B 自动下载 |
| `reconstruction/v1/membership/` | Phase1 入选文档指纹、重复次数和可用原分数 | 不需要，B 自动处理 |
| `reconstruction/v1/progress/` | Phase2 入选文档指纹、source 内课程位置 | 不需要，B 自动处理 |
| `reconstruction/v1/scores/` | Phase2 的 15 个已评分 source 的原始分数 | 不需要，B 自动处理 |
| `reconstruction/v1/patches/` | 公共文本重新编码时，恢复原 token 所需的差异补丁 | 不需要，B 自动处理；不包含四类另行获取的 Nemotron 原文 |
| `catalog.json`、`hf_inventory.json` | 程序读取的来源映射、计数、文件校验信息 | 查组成请读人类可读的 `SOURCES.md` |
| `reconstruction/v1/audit/` | 历史阈值、真实样本验证、完整元数据检查、补丁核验报告 | 可选阅读；不需要手工使用 |
| `_COMPLETE.json`、`_METADATA_MANIFEST.json` | 组件成功标记、整套文件的大小及 SHA-256 | 程序校验；不是训练样本 |

完整英文实现说明和验证记录见 [GitHub reconstruction guide](https://github.com/thu-pacman/Kaiyuan-Spark/blob/Puro-2B-v1/docs/reconstruction/README.md)。已完成真实样本和完整辅助元数据审计；未执行全量原始 Nemotron 重建。观察到的上游 revision 与未知的历史 raw revision 在配置中分开记录。
