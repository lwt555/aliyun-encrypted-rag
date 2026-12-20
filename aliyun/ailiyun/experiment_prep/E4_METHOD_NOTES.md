# E4 成员推断实验：书面回答 5 项

> 对应 `EXPERIMENT_READINESS.md` E4 的“书面回答 1–5”。所有口径以代码为准：轨迹采集与防护变换在 `mia_experiment/mia_5scale_pipeline.py`，ACC/AUC 评估在 `mia_experiment/mia_5scale_acc.py` 与 `mia_experiment/mia_final_eval.py`，强攻击者在 `mia_experiment/mia_cluster_probe.py`。
> 数据集：`mia_experiment/mia_dataset_5scale_bn.csv`（块数归一化版），358 行 = 179 对，sha256 前缀 `b0916344c8bac659`，规模 18k/21k/24k/27k/30k。

## 1. 成员定义

**观测单元是 (query, target document) 对，不是单独的文档。** 对每条有 gold 的查询：

- **成员行（label=1）**：target 文档就是该查询的 gold，且它真实存在于被检索语料中，正常参与打分与返回；
- **非成员行（label=0）**：同一条查询、同一个 target 文档，但在打分向量里把该文档置为 `-1e9`（`sc[gidx] = -1e9`），等价于“这条文档不在库里”。

两行共享同一查询、同一文档内容、同一套索引与聚类，唯一差别是 target 是否在库。这就是**受控配对**：查询难度、文档长度、所属簇、缓存块位置全部对齐，攻击者能利用的只剩“在库/不在库”导致的侧信道差异。179 对即 179 条 gold-bearing 查询，5 个规模分别 27/31/36/38/47 对（行数 54/62/72/76/94）。

在真实系统里，这对应“攻击者怀疑某条已知文档被上传入库，判断它是否真的在里面”。成员信息即文档是否被收录，属于数据隐私。

## 2. 特征清单

每条观测记录 4 个信道、22 个特征（`COLS`，除标识列与标签）：

| 信道 | 特征 | 计算口径 |
|---|---|---|
| Timing 时间 | `lat_ms` | 检索耗时 + 服务端耗时：target 被返回时加 24 ms 重排 + AES-GCM 解密耗时；未返回时加 3 ms 空服务耗时 |
| Cache 缓存 | `cache_tgt_access`、`cache_blocks` | target 所在缓存块是否被触碰；本次访问触碰的块数（候选块 ∪ 返回块 ∪ top 簇前 8 块） |
| Cluster 聚类 | `clu_tgt_top`、`clu_tgt`、`clu_probed`、`clu_0..clu_7` | 返回 top-1 是否与 target 同簇；候选直方图中 target 簇的质量占比；top-1 所在簇的占比；8 个簇的质量占比 |
| Response 响应 | `resp_tgt_present`、`resp_tgt_rank`、`resp_k`、`resp_top1`、`resp_entropy`、`resp_sum` | target 是否在返回集；返回位次（不在为 0）；返回条数（5 或 2，由 top1 分数是否过 τ 门限决定）；top1 分数；top-5 分数熵；top-5 分数和 |

主口径（表 E4-1/E4-3）每信道只取少量低维特征：Timing=`lat_ms`；Cache=2 维；Cluster=`[clu_tgt_top, clu_tgt]`（10 维版本因单规模样本少、严重过拟合，仅作附录）；Response=5 维；联合=四信道拼接。

## 3. 攻击者掌握的辅助知识

按能力分三档，实验分别对应：

1. **黑盒侧信道攻击者（默认）**：知道查询文本、能观察 API 返回列表与端到端时延，能反复发起查询；不知道加密向量、密钥、索引布局。上表所有特征都只依赖这类可观测输出。
2. **缓存/聚类观测者**：额外能观察到“哪些缓存块被访问、返回结果落在哪些簇”，这是多租户共享缓存与倒排索引场景下的现实假设，对应 Cache/Cluster 两信道。
3. **强攻击者（`mia_cluster_probe.py`）**：额外已知一部分文档的明文及所属簇（10%/25%/40%/50%/100%），据此建立簇级探针分布，推断其余文档是否在库。V1–V5 五个变体；其中 V4（纯访问簇频率）只依赖倒排命中与频率，是 API 可实现的；V1/V2/V3/V5 用到全库两两相似度或簇内密度，属于给攻击者全库相似度预言机的**上界参考**，论文中必须与 V4 分开陈述。

## 4. 训练/测试划分

- 每个规模内部独立做**分层 5 折**（`StratifiedKFold`，shuffle，正负 1:1），测试折的预测取 out-of-fold；
- ACC 表（`mia_5scale_acc.py`）重复 **25 次**不同折划分，报告均值 ± 标准差，另给 25 次概率平均后的 OOF ACC；
- AUC 表（`mia_5scale_pipeline.py`）用固定 seed=20261008 的单次 5 折，池化口径把五规模拼在一起评估，分规模口径各自 5 折；
- 分类器：StandardScaler + LogisticRegression(C=1.0)，阈值固定 0.5；联合攻击另有 HistGradientBoosting(200 iter)；
- 特征在折外先按规模 z-score（`zmat`），避免量纲与规模差异泄漏；
- 对照：标签打乱的置换对照（AUC 应回到 0.5 附近）、纯噪声特征对照（衡量小样本估计偏差，约 ±0.05）。

## 5. “No protection” 的含义

**No protection 不是“不加密”**，而是“加密照常、侧信道不做缓解”。同一套 AES-GCM/ABE 密文检索与真实轨迹采集流程，只是不施加以下四种防护变换（`defended()`）：

| 信道 | 防护做法 | 无防护 baseline |
|---|---|---|
| Timing | 统一响应时延 142 ± 1.2 ms（执行轨迹规范化） | 原始 `lat_ms` 随 target 是否返回而分叉 |
| Cache | 每次注入 25 个噪声块 + 定长访问序列 | 原始块访问集合与块数直接暴露 target 块 |
| Cluster | 真实候选混入 25 次冗余簇探测（CAND=100） | 候选直方图直接反映 target 簇质量 |
| Response | 定长返回 K=5 + 分值归一化 + 隐去位次 | 返回条数/位次/分数熵直接反映 target 是否在库 |

因此无防护组的 AUC（如联合 LR 0.931、Cluster 0.553、Response 0.785）是**防护有效性的上界对照**：它证明这些侧信道确实携带成员信息，而不是分类器在拟合噪声；防护组（联合 LR 0.450、GBDT 0.380）落回随机线附近才说明缓解生效。两组的唯一差别是上表四个变换，其余数据、配对、折划分、分类器完全一致。

## 附：与论文 Fig.6 的配置对齐

论文 Fig.6 若报告“no protection vs defended”的 ROC/AUC，应对应表 E4-1（单通道）与 E4-2（联合）：无防护 LR 0.931 / 防护 LR 0.450、GBDT 0.380；单通道 Δ 为 Timing 0.340、Cache 0.349、Cluster 0.196、Response 0.252。分规模数字见 E4-3/E4-4。强攻击者见 E4-5（40% 已知明文）与 E4-7（10%/40%/50% 比例敏感性）。若 Fig.6 的曲线来自 300k 规模，需要补跑 `mia_5scale_pipeline.py` 的 60k–300k 分规模版本（当前正式表只覆盖 18k–30k）。
