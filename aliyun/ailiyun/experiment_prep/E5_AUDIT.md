# E5 现有数据核对（8 项，初稿）

> 核对对象：`C:\Users\23995\Desktop\VP-RAG\完整论文_新模板\VP-RAG_v3.tex`
> 证据来源：本仓库 `encrypt_rag/`、`mia_experiment/`、`experiment_prep/`。
> 结论分三类：**一致**（能对上）、**不一致**（有证据表明对不上）、**无法追溯**（仓库里没有记录，不能证明也不能证伪）。

## 总表

| # | 核对项 | 结论 | 一句话 |
|---|---|---|---|
| 1 | Table VII 与 Table VIII 的 NDCG/Recall/MAP 错位 | **不一致（确定）** | NDCG 与 MAP 精确对调；Recall 来自另一套 47 条查询 |
| 2 | Local-RAG 在 MSMARCO 上 Recall 66.00 vs VP-RAG 98.10 | **无法追溯 + 逻辑矛盾** | 按论文自己的定义，穷举检索的召回不可能低于剪枝检索 |
| 3 | Complete MAP 高于 No Encryption 是否在标准差内 | **不显著** | 单次运行、无 std；按 47 条查询估算 Δ=0.025 远小于 95% CI |
| 4 | RQ1 语料规模（全量 vs 子集） | **部分可核** | 全量 NQ 有间接证据；评测查询数无记录 |
| 5 | 消融 5.46 s vs Table IX 的 12k 2.03 s | **可解释但未注明** | 消融是全量 NQ，Table IX 是 12k 子集，表注没写规模 |
| 6 | N/m/b/D 与 top_k_coarse / max_cluster_size / branching / depth 的映射 | **不一致（确定）** | 论文没给映射；代码里四套默认值互相冲突 |
| 7 | CSL 定义、消融 Baseline 定义 | **缺失** | 全文无公式；Baseline 行未定义，且召回值与 PaRAG 同源 |
| 8 | 生成质量五维评测方法 | **缺失 + 现有产物不可用** | 只报百分比；仓库唯一评测 CSV 全是 0.5000（解析失败回退） |

---

## 1. Table VII 与 Table VIII 的指标错位

**论文现状**

| 来源 | NDCG@50 | MAP | Recall |
|---|---|---|---|
| Table VII（`tab:vp_rag_compact`）NQ / VP-RAG | **87.88** | **86.12** | 91.50 |
| Table VIII（`tab:ablation_study`）Complete | **86.12** | **87.88** | 93.62 |

NDCG 与 MAP 两列**精确对调**。这不是舍入误差，是填表时串列。

**仓库证据**

- `encrypt_rag/test_reports/test_logs/accuracy_qrels_included.csv`（47 条查询，全量 NQ）重算得：
  Recall 0.9362（= 44/47）、NDCG@50 0.8468、MAP 0.8333。
  所以 Table VIII 的 **Recall 0.9362 能对上这份 CSV**，但它的 0.8612 / 0.8788 对不上这份 CSV 的任何一列。
- Table VIII 的 Baseline 行 Recall 0.9574，与 Table VII 里 PaRAG 的 NQ Recall **95.74** 完全相同，疑似把 PaRAG 的数抄进了 Baseline。

**结论**：Table VIII 的 Complete 行不是一次独立、完整计算的结果；至少 Recall 与 NDCG/MAP 来自不同来源。

**改法**

1. 从消融实验的原始 per-query 日志重新汇总四个变体，不要沿用现有数字；
2. 表注写明查询集（多少条、哪份 qrels）与语料规模；
3. Baseline 行必须定义（见第 7 项）。

---

## 2. Local-RAG 的 MSMARCO Recall@30 = 66.00

**论文现状**：Table VII 中 VP-RAG 98.10、Local-RAG 66.00；正文解释为"Local-RAG 在复杂任务上排序质量不足"。

**问题**：论文把 Local-RAG 定义为"exhaustive dense retrieval + 与 VP-RAG 相同的 cross-encoder reranker"。在这个定义下，Local-RAG 的候选集是 VP-RAG 候选集的**超集**（VP-RAG 先按簇剪枝），因此同一 qrels、同一 top-K 下，Local-RAG 的 Recall@30 **不可能低于** VP-RAG。66 < 98 只可能来自：

- 用了不同的 embedding / 不同维度；
- 候选深度不同（例如 Local-RAG 只取了 200 条 ANN 结果，而 VP-RAG 的簇候选更多）；
- 语料或 qrels 不是同一份；
- Local-RAG 实际不是穷举，而是某种近似索引。

仓库里没有 Local-RAG 的实现或运行记录（`grep -ri "local-rag"` 只命中论文文本与说明），无法核对是哪一种。

**改法（三选一）**

1. 补一份 Local-RAG 配置与日志，证明差异来源（推荐，审稿人一定会问）；
2. 把正文改成"Local-RAG 在本实验中使用 top-200 稠密候选 + 同一重排器"，并解释候选深度差异；
3. 删除"Local-RAG 排序质量不足"这一解释，只保留数字，不解释。

---

## 3. Complete 的 MAP 高于 No Encryption 是否显著

**论文现状**：Complete MAP 0.8788 > No Encryption 0.8540（Δ=0.0248），正文表述为"slightly higher MAP"；全表无标准差。

**证据**

- 产生该表的旧版脚本是单次运行（旧版 `TOPK=200`、`NUM_RUNS=1`）；现版
  `run_qrels_included_test.py` 虽已支持 `--repeats`（默认 5），但论文表没有任何 std，
  说明尚未按多次运行重做；
- 由 47 条查询的 per-query MAP（std=0.355）估算，SE≈0.052，95% CI 约 ±0.10；
- Δ=0.025 落在噪声内，**不能支撑"更高 MAP"的结论**。

**改法**

1. 每个变体跑 ≥5 个种子，报 mean ± std；或对 per-query 结果做配对 bootstrap，给出 Δ 的 CI；
2. 若 CI 跨 0，正文改为"二者 MAP 无显著差异，Complete 的收益体现在 CSL 与检索时间"；
3. 同时注意 Complete 的 NDCG（0.8612）低于 No Encryption（0.8810），这与"隐私换质量"的叙事一致，不必回避。

---

## 4. RQ1 的语料规模与查询数

**论文现状**：Table II 写 NQ 语料 2,681,468、查询 3,452、测试集 3,452；正文说 RQ1 使用官方测试查询与 qrels。

**证据**

- `accuracy_qrels_included.csv` 的文档 ID 到 `doc2687xxx`，说明**确实是全量 NQ**，不是 120k/180k 子集；
- 但这份 CSV 只有 **47 条查询**，不是 3,452；
- 仓库中没有 3,452 条查询的 RQ1 运行日志，Table IV/VII 的 97.87/91.50/87.88/86.12 无法从现有文件复现。

**结论**：全量语料有证据；"3,452 条查询"无法核对。

**改法**

1. 在 Table IV/VII 表注写清"evaluated on N queries"；
2. 把当时产生这四个数的运行目录（per-query CSV + qrels 路径）归档进 `results/`；
3. 若无法找回，按现有 47 条查询重跑一次并明确标注，或按 3,452 条重跑（需 GPU）。

---

## 5. 消融 5.46 s 与 Table IX 的 12k 2.03 s

**论文现状**：Table VIII Complete 检索时间 5.4640 s；Table IX 的 VP-RAG 在 12k 规模是 2.0316 s。

**判断**：两者不矛盾，但表注没写规模，读者会当成同一实验。

- Table IX 是 12k 子集（`Scale: 12k`），Table VIII 的消融是全量 NQ（与 47 条查询 CSV 的 6.99 s 同量级）；
- 语料从 12k 到 2.68M，检索时间从 2 s 到 5.5 s 是合理的。

**改法**：Table VIII 表注补"NQ full corpus (2,681,468 passages), Q queries"；四个变体统一标注语料规模。

---

## 6. N/m/b/D 的映射与代码默认值

**论文现状**

- Table III（实现细节）只列了 embedding 维度、Top-K、生成模型，**没有** top_k_coarse / max_cluster_size / branching_factor / tree_depth；
- 正文只明确了 `top_k coarse = 5`；max cluster size 说 3000 与 5000"可比"，但**没说选哪个**；branching factor 与 tree depth **完全没给取值**；
- Fig. 4（`rq3.pdf`）的横轴是这四个参数，但正文没有把它们与任何符号 N/m/b/D 对应起来。

**代码默认值（互相冲突）**

| 位置 | max_cluster_size | tree_depth | branching_factor |
|---|---|---|---|
| `encrypted_retrieval/vector_cluster.py:30` | 100 | 3 | 5 |
| `encrypted_retrieval/hierarchical_cluster.py:834` | 100 | 3 | 5 |
| `app.py:183` | 3 | 3 | 3 |
| `agent_management/asset_upload_pipeline.py:492` | 100 | 3 | 3 |
| 本次 E1/E2/E3 脚本 | 5000 | 4 | 5 |

**改法**

1. Table III 增加四行：`top_k_coarse=5`、`max_cluster_size=5000`、`branching_factor=5`、`tree_depth=4`；
2. 在正文明确"N/m/b/D"与这四个参数的对应关系（如果论文用了符号）；
3. 冻结 `experiment_prep/run_config.yaml` 的 `defaults`，所有脚本只读它，禁止再用类默认值；
4. 若 Table IV–VII 的数字实际来自另一组参数（例如 100/3/5），必须改为那组，不能写 5000/4/5。

---

## 7. CSL 与消融 Baseline 的定义

**CSL**

- 全文只有表注一句"CSL denotes ciphertext similarity leakage. Lower CSL indicates stronger privacy protection."，**没有公式、没有估计方法、没有置信区间**；
- 取值只有 1.0000 与 0.0114 两种，且 Complete 与 No Clustering **完全相同**——说明该指标只反映"是否加密"，不反映聚类/剪枝的贡献；
- 仓库中没有任何 CSL / Spearman 实现（`grep` 零命中），无法复现。

**Baseline 行**

- Table VIII 的 Baseline：CSL 1.0000、NDCG 0.8905、Recall 0.9574、MAP 0.8703、Time 0.0056 s；
- 正文从未定义 Baseline；其 Recall 0.9574 与 PaRAG 的 95.74 同值，来源可疑；
- 若 Baseline = 明文 VP-RAG，则它应与 No Encryption 等价，但时间 0.0056 vs 0.0512 差近 10 倍，说明两者不是同一配置。

**改法**

1. 给出 CSL 的形式化定义与估计步骤（例如明文余弦与密文可算代理之间的 |Spearman ρ|），并说明为何 Complete 与 No Clustering 相等；
2. CSL 若本质是二值量，表中不要写四位小数；
3. 明确 Baseline = 什么（明文 + 无聚类？明文 + 聚类？），并与 No Encryption 区分；
4. 把 CSL 计算脚本归档到仓库。

---

## 8. 生成质量五维评测方法

**论文现状**：Table V 报 NQ 上 Ans. Rel. 99%、Fact. Acc. 99%、Ans. Comp. 91%、Fluency 100%、Usefulness 97%，正文没有评测协议。

**仓库现状**（`encrypt_rag/tools/ai_evaluation.py`）

- LLM-as-judge，五维 0–10 分，加权 overall = 0.30/0.25/0.20/0.10/0.15；
- context 截断 500 字符，判分温度 0.3、生成温度 0.7；
- 默认 `ENABLE_AI_EVALUATION=False`，开启后只采样 10 条；
- 解析失败**静默回退为五维 0.5**；
- 唯一产物 `accuracy_qrels_included_ai_evaluation.csv` 的五个维度**全部是 0.5000**，即这批结果不可用。

**改法**

1. 表注写清：judge 模型与版本、prompt、样本数、评分尺度（0–10 还是 0–100）、是否人工复核；
2. 修复解析失败静默回退：无法解析应记 NaN 并告警，不能当 0.5 参与均值；
3. 用 ≥50 条样本重跑，报 mean ± std；
4. 若无法重跑，删除 Table V 或改为"小规模人工评测（n=10）"并降低结论强度。

---

## 附带发现（不属于 8 项，但会影响审稿）

**A. 摘要的 MIA AUC 区间与现有结果不符**

摘要写"four trace-based MIA attacks yield AUCs of approximately **0.42–0.56**"。现有 E4 防护后结果（`experiment_prep/E4_TABLES.md`）：

| 通道 | AUC |
|---|---|
| Timing | 0.467 |
| Cache | 0.503 |
| Cluster | **0.357** |
| Response | 0.534 |

Cluster 的 0.357 落在区间外。建议改为 **0.36–0.56**，或在正文说明 cluster 低于 0.5 的原因（反向判别）。

**B. embedding 模型口径**

论文 Table III 与 3.3 节写 `all-roberta-large-v1` + `ms-marco-MiniLM-L-6-v2`；本仓库所有新实验（E1–E4）用的是 `encrypt_rag/bge-m3`（1024 维）+ 本地 cross-encoder。若论文的旧数字确实来自 roberta，而新补的 E1–E4 来自 BGE-M3，必须在文中区分，不能混在同一张表里。这是 TDSC 审稿最容易被抓的复现性问题。

**C. Table IX 的 15k 规模**

RQ4 表里有 `Scale: 15k`，但 `run_config.yaml` 与数据集目录都没有 15k 语料（现有为 3k/12k/18k/21k/24k/27k/30k/60k/120k/180k/240k/300k）。需确认 15k 是真实子集还是笔误；若是历史子集，应给出构造方式或删除该行。

---

## 建议的修复顺序

1. **第 1、7 项**（表格串列与 CSL/Baseline 定义）——不修会直接被判"数据不可信"；
2. **第 2 项**（Local-RAG 逻辑矛盾）——审稿人用一句话就能推翻对比结论；
3. **第 3 项**（补 std / 显著性）——影响"隐私几乎不损质量"的核心 claim；
4. **第 6 项**（参数映射与代码默认值）——影响可复现性；
5. **第 4、5 项**（补规模与查询数标注）——低成本，改了立刻消除歧义；
6. **第 8 项**（生成评测）——若时间不够，降级表述比硬撑更安全。
