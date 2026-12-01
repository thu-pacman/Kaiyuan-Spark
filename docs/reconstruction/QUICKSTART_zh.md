# Puro-2B 文档级数据复现

本指南恢复历史文档及原 token、source、可用原始 score 和课程桶，并生成新的确定性文档顺序。现存 Spark/YARN 运行记录还保留了 Nemotron 输入路径、phase1 自动 shuffle seed、Synthetic-Code 抽样 seed 和 phase2 shuffle 参数。对四类 Nemotron，发布采用一个明确假设：历史运行期间 upstream repo ID、subset 路径和数据文件集合没有变化。在这个假设下，保存的 membership/progress metadata 使文档级历史数据在 fingerprint 和 multiplicity 验收通过后可恢复；独立重跑配方还要求相同 raw bytes、预处理、运行环境和 Spark partition layout。原始 packed 字节布局和逐 step 顺序仍在本发布范围之外。全量 raw 两阶段重建尚未执行，发布验收范围见 `RELEASE.json`。

| 目标 | 入口 |
| --- | --- |
| 直接读取已公开文本组件 | [读取文本](#read-text)，不需要 Spark 或辅助 metadata |
| 先验证恢复是否可运行 | [小样本验证](#smoke)，不需要 NVIDIA 权限或全量 metadata |
| 恢复完整 phase1 / phase2 | [下载和构建](#full-reconstruction) |
| 独立重跑 Nemotron 打分筛选 | [配方](#nemotron-recipe)，不需要全量 metadata |

[SOURCES.md](SOURCES.md) 列出全部来源、文档数、token 数和分数可用性。[HISTORICAL_LOGS_zh.md](HISTORICAL_LOGS_zh.md) 记录实际作业、路径和 seed。HF 的 `phase1/`、`phase2/` 只含其中公开文本组件；完整配方还需另行获取四类 NVIDIA raw 数据。

## 环境与固定版本

使用 Python 3.9、Java 11、Spark 3.4.1；安装 fasttext 需要 C++ 编译器和 Python 开发头文件。以下 `/shared` 是所有 driver/worker 以相同路径可见的共享目录，需替换为自己的路径。

```bash
git clone --branch Puro-2B-v1 --single-branch https://github.com/thu-pacman/Kaiyuan-Spark.git
cd Kaiyuan-Spark
python3.9 -m venv /shared/puro-env
. /shared/puro-env/bin/activate
pip install -r requirements-puro-repro.txt
export PYSPARK_PYTHON=/shared/puro-env/bin/python
python -m zipfile -c /shared/puro-repro.zip puro_repro datafiner
```

发布名和分支均为 `Puro-2B-v1`。配置旁的 `release.json` 固定基础 HF、metadata revision/manifest SHA-256、catalog、文件 inventory 和 raw revisions。`raw_provenance.json` 说明 raw revision 的历史身份假设及找到的运行证据。HF 根目录 `RELEASE.json` 给出代码完整 commit；需要冻结代码时，执行 `git checkout --detach <code.commit>`，使用该字段的实际值。

<a id="smoke"></a>

## 1. 先跑真实小样本

```bash
spark-submit --master 'local[4]' \
  script/validate_puro_sample.py \
  --hf-cache /shared/puro-cache \
  --output-root file:///shared/puro-smoke-v1
```

程序自动下载两个 phase 的 Alpaca 文本、约 3.9 MB 对应 metadata、tokenizer 和发布清单；不下载其余约 114 GB metadata 或 PreSelect。输出目录必须不存在。

验收成功时，每阶段为 **48,818 文档 / 6,950,232 tokens**；replay 为 **2,407 文档 / 330,418 tokens**；UD/CMA 各为 **51,225 文档 / 7,280,650 tokens**。`_VALIDATION.json` 记录逐文件顺序检查、文件校验和及配对多重集结果。这只验证一个未评分的公开来源，不证明全量 raw 覆盖或真实评分来源均已通过。

<a id="full-reconstruction"></a>

## 2. 下载 NVIDIA raw

先按上游要求申请或接受访问条款，再登录具有权限的 HF 账号。访问 token 不写入配置或命令参数：

```bash
huggingface-cli login
python script/download_puro.py \
  --config configs/Puro_2B/reconstruction/phase1.yaml \
  --raw-root /shared/raw-nemotron --dry-run
```

`--dry-run` 检查四类数据权限和文件清单，报告字节数，不下载 Parquet。确认容量后执行：

```bash
python script/download_puro.py \
  --config configs/Puro_2B/reconstruction/phase1.yaml \
  --raw-root /shared/raw-nemotron
```

| 来源目录 | 固定 NVIDIA revision |
| --- | --- |
| [`Nemotron-CC-v2/High-Quality/`](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2/tree/2669787c66d18601c0e91167fd520be6c1245865/High-Quality) | `2669787c66d18601c0e91167fd520be6c1245865` |
| [`Nemotron-CC-v2/High-Quality-Synthetic/`](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2/tree/2669787c66d18601c0e91167fd520be6c1245865/High-Quality-Synthetic) | 同上 |
| [`Nemotron-Pretraining-Code-v1/Synthetic-Code/`](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Code-v1/tree/01393d3bd890ddc5c15da8a2c9afb57391277659/Synthetic-Code) | `01393d3bd890ddc5c15da8a2c9afb57391277659` |
| [`Nemotron-CC-Math-v1/4plus/`](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1/tree/397a2502f2028c659ba411a6c4935b464a7f03aa/4plus) | `397a2502f2028c659ba411a6c4935b464a7f03aa` |

两个 phase 复用同一 raw 下载。脚本保持上述目录，并生成 `_RAW_MANIFEST.json`，记录 revision、路径、大小和 SHA-256；重跑会复用下载缓存并校验内容。迁移到 HDFS 时应整体复制目录及该 manifest。

**输入假设与检查：** CC-v2/Code 为 manual gated，Math 为 gated；需要相应授权。历史 event log 显示了四类数据的实际上游路径和成功作业，服务器仍保留对应 OBS raw 副本；本发布假设这些 upstream ID、subset 路径和文件集合在历史运行期间没有变化。原始 HF commit 没有历史记录，因此不把固定 revision 宣称为已证明的历史 commit。构建会严格检查 raw schema、文件 SHA-256、历史 token fingerprint 和 multiplicity；缺失时退出。名称相同或 seed 相同都不能代替这些检查。

## 3. 构建两阶段

```bash
spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro-repro.zip \
  script/reconstruct_puro.py \
  --config configs/Puro_2B/reconstruction/phase1.yaml \
  --raw-nemotron-root file:///shared/raw-nemotron \
  --hf-cache /shared/puro-cache \
  --output-root hdfs:///datasets/puro-v1/phase1

spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro-repro.zip \
  script/reconstruct_puro.py \
  --config configs/Puro_2B/reconstruction/phase2.yaml \
  --raw-nemotron-root file:///shared/raw-nemotron \
  --hf-cache /shared/puro-cache \
  --phase1-root hdfs:///datasets/puro-v1/phase1 \
  --output-root hdfs:///datasets/puro-v1/phase2
```

单机可将 `--master yarn --deploy-mode client` 换成 `--master 'local[4]'`，输出改为 `file:///...`。driver 和 worker 必须共享 cache、Python 环境和 raw 路径；HDFS/OBS 原始数据与输出需自行配置 Hadoop 存储访问。

构建首先检查 raw schema、实际文件哈希及 phase1 身份，再自动获取本阶段需要的公共文本与 metadata。公共文本约为 phase1 **276 GB**、phase2 **451 GB**；全部 metadata 约 **114 GB**，缓存可跨阶段复用。这些是输入体积，另需输出、raw tokenization 缓存和排序 shuffle 空间；全量运行成本尚未实测。原文件校验和续跑校验都需要顺序读取相应文件。

可在构建命令增加 `--preflight-only`，仅检查输入，不下载公共文本/metadata。离线可指定 `--metadata-root`、`--hf-data-root`、`--tokenizer`、`--model`，仍使用固定发布身份和校验和。手工准备且无 `_RAW_MANIFEST.json` 的 raw 会记录实际文件哈希，但不会标记为已验证的上游 snapshot。

每次用新输出目录。失败后 `--resume` 仅复用构建计划一致、文件哈希及计数重新核验通过的完成组件；不完整组件需要新 root，已完成结果可保留。升级代码或更换输入后使用新 root。

## 4. 验收与读取结果

```bash
spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro-repro.zip \
  script/verify_puro.py \
  --config configs/Puro_2B/reconstruction/phase2.yaml \
  --output-root hdfs:///datasets/puro-v1/phase2
```

将配置和输出换成 phase1 可验收第一阶段。验收检查文件、计数、原 token 指纹、重复次数、可用分数、顺序及配对多重集；phase2 另检查 phase1 与 replay/课程映射。输出校验会额外读取所有相关文件。

| 输出 | 含义 |
| --- | --- |
| `components/SOURCE/data/` | 恢复的来源文档及标注 |
| `uniform/` | 全局确定性随机顺序 |
| `curriculum/` | phase2 的课程顺序，含 replay |
| `source_id` / `document_id` | 来源及文档出现次数的稳定身份 |
| `text_tokenized` | 恢复的原 token 数组 |
| `score` / `score_direction` | 来源自己的质量分数及方向；未评分来源为 null |
| `local_progress` / `local_bucket` | 来源内历史课程位置 / 376 个局部桶 |
| `schedule_bucket` / `order_key` | 含 replay 的全局课程桶 / 桶内顺序 |
| `_READ_ORDER.json` | 必须遵守的文件读取顺序；文件内按行顺序读取 |

不重新评分来发现历史入选名单；HQ/HQ-Synthetic 默认各检查最多 2,048 个保留文本的 PreSelect 分数。相同 token 的多个副本保留 multiplicity；其历史 score/progress 无原 row ID 的部分采用确定性配对。

文档级总量为 phase1 **438,835,130,204 tokens**，phase2 本体 **938,059,901,951**，加 replay 后 **959,992,929,597**。论文训练口径约 961B；与这里的文档级计数不同，差额尚未完整核对，不归因于某个未经验证的 packing 操作。

## 复现性边界（best-effort）

1. **历史文档级数据：条件可恢复。** 构建读取已发布的 membership/progress、score 和 token patch metadata，再从 raw 中恢复对应 fingerprint；通过 fingerprint、multiplicity、阶段总量和 UD/CMA 配对校验后，可以得到历史文档 token、source、score 和课程记录。
2. **独立重跑筛选：条件确定。** FastText 推理本身没有随机性；但 Spark 抽样、MinHash representative、近似 quantile 以及部分随机/order key 还依赖输入 partition、行序、文件路径、运行时和代码版本。相同 seed 只有在这些条件也一致时才足以重现结果。
3. **历史顺序和训练 packing：证据不完整。** 当前已找回 phase-level seed、输入路径、分区数和成功作业；仍缺完整 file-to-partition 消费映射、原始 packer manifest、worker/rank 读取状态，因此不声称恢复原始 NPY bytes 或逐 step 顺序。

机器可读的范围定义见 [`reproducibility_scope.json`](../../configs/Puro_2B/reconstruction/reproducibility_scope.json)。

<a id="read-text"></a>

## 直接读取公开文本

```python
from datasets import load_dataset
rows = load_dataset(
    "thu-pacman/Puro-2B", "phase2", split="train", streaming=True,
    revision="9bc9fe5cba2375cd083cb15b8f576620b943a7f6",
)
print(next(iter(rows)))
```

改成 `phase1` 可读取另一阶段。这里只读取公开文本组件，不是完整阶段，也没有完整历史 score 或训练顺序。

<a id="nemotron-recipe"></a>

## 可选：独立重跑 Nemotron 配方

```bash
spark-submit --master yarn --deploy-mode client \
  --py-files /shared/puro-repro.zip \
  script/audit_puro_recipe.py \
  --config configs/Puro_2B/reconstruction/phase2.yaml \
  --source nemotron-high-quality \
  --input file:///shared/raw-nemotron/Nemotron-CC-v2/High-Quality \
  --hf-cache /shared/puro-cache \
  --output-root hdfs:///datasets/puro-recipe-v1/phase2/hq
```

脚本自动获取固定 tokenizer/PreSelect；只重跑配方不下载全量 metadata。HQ/HQ-Synthetic 用 PreSelect + MinHash，Math 用 `metadata.nemocurator_scores`；质量区间按原配置执行，不是固定 0.5 cutoff。Synthetic-Code 为随机抽样：phase1 10% / seed 42，phase2 15% / seed 20260601。历史 phase1 最终混合的 Spark 自动 shuffle seed 是 `1969376778147899793`；它记录在运行证据中，不等同于发布代码为新文档顺序使用的 seed。

新执行的 Spark 抽样、近似分位数和 MinHash 代表选择受输入布局影响，不能保证历史名单相同。提供 `--historical-metadata` 指向对应 membership/progress 的 `data/` 后会比较指纹多重集，差异默认退出非零，并保留 `_AUDIT.json`。只有明确分析差异时才使用 `--allow-membership-difference`。

## 测试

先执行上面的 smoke。用其输出报告里的 `tokenizer_path`，无需自己查找 cache 目录：

```bash
export PURO_TEST_TOKENIZER="$(python -c 'import json; print(json.load(open("/shared/puro-smoke-v1/_VALIDATION.json"))["tokenizer_path"])')"
PURO_SPARK_TESTS=1 \
  python -m unittest tests.test_puro_reconstruction tests.test_puro_release -v
```

`PURO_TEST_TOKENIZER` 必须指向经校验的实际 tokenizer；未设置会跳过相关测试。若使用外部 Spark 安装而非 pip 安装 pyspark，还需将其 `python` 目录及 `python/lib/py4j-*-src.zip` 加入 `PYTHONPATH`。发布的 `RELEASE.json` 记录本次实际 passed/skipped 和真实 smoke 结果；它不是全量 raw 重建证明。
