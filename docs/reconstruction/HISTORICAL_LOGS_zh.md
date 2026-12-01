# 历史运行证据与输入假设

本页补充 `QUICKSTART_zh.md`，把现存 Spark/YARN 运行记录与公开的 Nemotron 输入身份连接起来。它记录了实际作业中出现的路径、seed 和分区参数；它不把当前 OBS 的 ETag 当作 SHA-256，也不把后来观察到的 HF commit 伪装成历史记录。

## 输入身份的发布口径

四个 Nemotron 运行的上游 repo ID、subset 和文件集合采用当前固定配置中的值。我们作出一个明确的复现假设：**历史运行期间这些 upstream ID、subset 路径和数据文件集合没有变化**。这个假设有两类运行证据支持：历史 Spark event log 保留了实际读取路径，服务器上仍有对应的 OBS raw 副本及对象清单。

原始 HF commit 没有写入历史运行记录，因此不能声称该 commit 已被证明。按这个假设，固定 revision 可以作为可复现输入；构建仍会用 metadata fingerprint 和 multiplicity 检查历史入选集合，缺失时退出。

对应的机器可读锁定信息在 [`raw_provenance.json`](../../configs/Puro_2B/reconstruction/raw_provenance.json)。其中的 OBS 文件数和字节数是 2026-12-01 的现存副本盘点，不是历史下载 manifest。

| 来源 | 历史 Spark 证据 | 当前 raw 副本 |
| --- | --- | ---: |
| Nemotron High-Quality | `application_1757846991348_0655` | 842 files / 1,109,093,755,119 bytes |
| Nemotron High-Quality-Synthetic | `application_1757846991348_0624` | 3,004 files / 2,166,577,949,167 bytes |
| Nemotron Synthetic-Code | `application_1757846991348_0965`, `_1128` | 316 files / 221,904,198,793 bytes |
| Nemotron CC-Math 4plus | source path is fixed in the recipe; raw OBS inventory retained | 46 files / 62,189,080,483 bytes |

## 找回的实际 seed 和顺序参数

| 阶段 | 作业 | 证据 |
| --- | --- | --- |
| phase1 最终混合 | `application_1757846991348_0987` | Spark 计划保存 `rand(1969376778147899793)`；18 个输入组件；640 个 shuffle 分区；输出 `phase1_v1` |
| phase2 课程合并 | `application_1757846991348_1157` | transition seed `20260601`，后续课程 seed `20260602`，schedule salt seed `20260698`；8192 个分区；SQL executions 完成 |
| phase2 uniform | `application_1757846991348_1161` | 输入 `phase2_v2_bytoken`；xxhash random seed `20260609`；386 个输出分区；SQL execution 完成 |
| Synthetic-Code phase1 | `application_1757846991348_0965` | 10% 无放回抽样，seed `42` |
| Synthetic-Code phase2 | `application_1757846991348_1128` | 15% 无放回抽样，seed `20260601` |

当前重建配置中的 deterministic ordering seed 是为发布的新文档顺序服务的；phase1 的历史 Spark 自动 seed 是另一个值。二者都应保留，不能混写成“原训练顺序已恢复”。

## best-effort 复现边界

这组证据支持以下分层判断：

1. **文档级历史集合是条件可恢复的。** 已发布的 membership/progress metadata 保存了 token fingerprint、multiplicity、score 和课程记录；只要 raw 包含这些 fingerprint，构建即可恢复历史文档级 token/source/score 集合。这个过程不要求原始 HF commit 标签或原始 Spark 行顺序。
2. **独立重跑配方是条件确定的。** FastText 对同一模型 bytes 和同一预处理文本没有随机性；但 Spark sample、partition-dependent MinHash representative、approximate quantile 以及依赖 input file/row ID 的随机排序，都要求相同的输入布局、代码和运行时。
3. **原始顺序与 packing 仍缺证据。**

   - 原始 HF commit 的历史证明和每个 raw 文件的历史 SHA-256；
   - Spark 输入文件到分区的完整消费映射及每篇文档在原作业中的精确位置；
   - Parquet 到 NPY 的原始 packer 命令、worker 消费顺序、尾部丢弃细节和 packed bytes；
   - 逐 step 的训练样本顺序。

因此本发布的准确表述是：**在固定 upstream 文件集合假设下，历史文档级数据可恢复；独立配方重跑在严格输入布局条件下可确定；原始 packed 训练数据逐字节和逐 step 顺序尚未验证。**
