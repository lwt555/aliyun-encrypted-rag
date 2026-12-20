# E6 生成质量对照：协议与口径

> 状态：2026-12-12 自动流程与第二模型复判已完成（60k / 50 查询 / 2 系统，100/100 有效；
> 主 judge DeepSeek-Flash；第二 judge Qwen3.8-Omni-Flash 复判 20 条）。
> 结果：VP-RAG Overall 89.27 vs Local-RAG 91.02（−1.75 pp，CI [−3.55,+0.12]），
> Helpfulness −4.00 pp，Relevance −2.40 pp；上下文 Recall@5 0.79 vs 0.95。
> 第二 judge（同条件 2000 字符）：全 20 条 Overall Spearman 0.645 / ICC 0.503 / MAD 4.50；
> 排除 2 条拒答后 18 条 Spearman 0.507 / ICC 0.582 / MAD 2.28，系统方向仍为 VP 略低。
> 旧 500 字符版本因主 judge 看 500 字符、第二 judge 看全文，ICC 0.230 只作历史参考。
> 上下文长度敏感性（2000 字符）：VP−Local Overall **+0.18 [−1.10,+1.57]**，
> 五维全部不显著；但 VP 拒答 13/50 vs Local 6/50。主表 −1.75 pp 不稳健。
> **不能写“生成质量无损”**；**第二模型一致性不等于人工验证**。
> 评分口径：**项目自定义五维改良版**，不是 RAGAS/ARES 官方指标，也不存在“顶刊认证”。

## 1. 目的与可支撑的结论

E6 回答一个问题：**加密、版本证明、剪枝检索这些机制，是否让最终答案变差？**

可支撑的结论（取决于结果）：

- VP-RAG 与 Local-RAG 在同一生成器、同一 top-5 上下文、同一 judge 下，五维分数的差异大小与置信区间；
- 若差异不显著，可写“在 60k NQ、50 条查询上，簇剪枝检索未造成可检测的生成质量下降”；
- 不能写“全面优于 SRAG/PaRAG”：两者没有可运行的官方实现，E6 也没有跑它们；
- 不能写“事实准确率 99%”：judge 没有 gold answer，`faithfulness` 测的是“是否忠实于检索文档”，不是客观事实正确性。

## 2. 对照系统

| 系统 | 定义 | 检索 | 重排 |
|---|---|---|---|
| `vp_rag` | VP-RAG 完整路径 | HE 粗筛 top-5 簇 + 簇内候选 | 客户端 cross-encoder（本地 `ms-marco-MiniLM-L-6-v2`） |
| `local_rag` | Local-RAG 参照 | 全量稠密检索 top-200 | **同一个** cross-encoder |

公平性约束：

- 同一语料、同一查询、同一 embedding（BGE-M3）、同一 top-k=30、同一生成器、同一 judge；
- 送入生成器与 judge 的文档数固定为 **top-5**，每篇截断 500 字符；
  **注意：500 字符截断会切掉部分文档的答案，是拒答与低分的一个实验性混淆因素**；
  论文应同时报告拒答率，并最好补一次更长上下文（如 1500–2000 字符）的敏感性检查；
- Local-RAG 的候选深度 200 必须写进表注。按论文自己的定义，穷举检索是剪枝检索的超集；若结果出现 Local-RAG 明显更低，先查候选深度与 qrels，不能直接解释为“排序质量差”。

## 3. 五维定义（0–10 分，落盘归一化到 0–1）

| 维度 | 定义 | 打分要点 |
|---|---|---|
| `relevance` | 回答是否直接回应问题 | 答非所问、大量离题 < 5 |
| `faithfulness` | 每个事实断言是否能被参考文档支持 | 文档未支持的数字/实体按比例扣分；严重编造 0–2；文档不足时明确说“未提供”应视为忠实 |
| `completeness` | 是否覆盖文档中与问题相关的全部要点 | 文档没有的要点不要求，也不扣分 |
| `fluency` | 语言是否通顺、连贯 | 语法、指代、重复 |
| `helpfulness` | 在只能用参考文档的前提下，对用户的实际帮助 | 可操作性、信息密度 |

加权总分仅作辅助：`0.30 / 0.25 / 0.20 / 0.10 / 0.15`。**权重是本文设定，不是行业标准**；正文应五维分别报告，不要只报 overall。

## 4. Judge 协议

- 生成器与 judge 默认同一模型（本地 `qwen2.5:7b-instruct`，或云端 `deepseek-chat`，响应实际映射到 `deepseek-flash`），温度：生成 0.7、判分 0.0；
- judge 必须能区分正确、事实错误、完全无关三类答案；正式跑前先做判别力检查（本项目已用 4 条样例验证：错误事实 faithfulness=0.0，无关答案 relevance=0.0）；
- 判分 prompt 见 `encrypt_rag/tools/ai_evaluation.py` 的 `JUDGE_RUBRIC`；
- 解析失败记 `NaN`，**不再回退 0.5**；NaN 不参与均值与 bootstrap；
- 样本量：每个系统 ≥50 条查询，报 mean ± std 与 1000 次 bootstrap 95% CI；
- 人工抽检：每个系统 10 条，按同一 rubric 打分，报 Spearman 相关或 ICC；低于 0.6 需修 prompt 后重跑；
- 第二模型复判（已做）：对 `human_sample.csv` 的 20 条用 Qwen3.8-Omni-Flash 按同一 rubric 重打分，
  只复用已有 query/answer/contexts，不重新生成；报告为 **cross-model agreement**，
  **不能写成人工验证或 human-validated**；
- 表注必须写：judge 模型与版本、prompt 位置、样本数、评分尺度、是否人工复核。

同一模型既生成又判分存在自我偏好偏差，正文要说明；若有条件，用另一个模型或人工复核 10–20 条做敏感性检查。

## 5. 运行命令

### 5.1 冒烟（不占 GPU、不调 LLM）

```bash
cd encrypt_rag
python tools/run_e6_generation_quality.py \
    --scale 12k --stage evaluate --provider mock \
    --run-id smoke_mock --limit 5
python tools/aggregate_e6_quality.py \
    --run-dir ../experiment_prep/results/E6/12k/smoke_mock \
    --bootstrap 200 --human-per-system 2 --latex
```

### 5.2 真实检索（60k 语料，可 CPU-only 并行）

**为什么用 60k 而不是 12k**：`datasets_2/nq/queries_12k.json` 只有 14 条查询、qrels 也只有 14 条；12k 达不到 ≥50 条的样本量要求。60k 有 78 条 gold-bearing 查询，可无放回抽 50 条。E6 不计算 Recall，但仍要求两系统使用同一查询集。

```bash
cd encrypt_rag
# 混合模式：embedding 留 CPU，cross-encoder 放 GPU；显存占用约 0.7 GB
EMBEDDING_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python tools/run_e6_generation_quality.py \
    --scale 60k --queries 50 --stage retrieve \
    --systems vp_rag,local_rag \
    --top-k 30 --candidate-k 200 --context-docs 5 \
    --run-id e6_60k_q50_gpu
```

产物：`experiment_prep/results/E6/60k/e6_60k_q50_gpu/contexts.jsonl`。

> GPU 模式下 50 条约 15–20 分钟；若 GPU 被其他实验占用，可退回 `FORCE_CPU=1`，但需 4–6 小时。检索质量不受设备影响。

### 5.3 LLM 生成 + 判分

本地 Ollama：

```bash
# 先确认 Ollama 已启动、qwen2.5:7b-instruct 已拉取
python tools/run_e6_generation_quality.py \
    --scale 12k --stage evaluate \
    --provider ollama --model qwen2.5:7b-instruct \
    --run-id e6_12k_q50
```

云端 DeepSeek（当前可用；key 只放环境变量）：

```bash
export DEEPSEEK_API_KEY=...   # 不要写进脚本、日志或论文
python tools/run_e6_generation_quality.py \
    --scale 60k --stage evaluate \
    --provider deepseek --model deepseek-chat \
    --run-id e6_60k_q50_gpu
```

`deepseek-chat` 的响应 `model` 字段为 `deepseek-flash`；`per_query.csv` 同时记录
`model_requested=deepseek-chat` 与 `model=deepseek-flash`，论文按实际响应模型写。
该接口在 `content` 为空时会回退 `reasoning_content`，避免判分拿到空串。

云端与本地必须二选一，不能把两种 judge 的分数混在同一张表里；换 judge 需整批重跑。

### 5.4 汇总与人工抽检表

```bash
python tools/aggregate_e6_quality.py \
    --run-dir ../experiment_prep/results/E6/60k/e6_60k_q50_gpu \
    --reference vp_rag --bootstrap 1000 \
    --human-per-system 10 --latex
```

产物：

- `E6_summary.md`：描述统计、配对 bootstrap、LaTeX 表；
- `human_sample.csv`：每系统 10 条，含 `query/answer/contexts` 与 LLM 五维分数，人工填 `*_human` 五列；没有参考文档就无法判忠实性与完整性，因此 contexts 必须随表保存；
- `per_query.csv`：逐查询答案与五维分数，供复核。

### 5.5 第二模型复判（cross-model agreement）

```bash
cd encrypt_rag
# DASHSCOPE_API_KEY 只放环境变量，不写进脚本/日志/论文
python tools/run_e6_second_judge.py \
    --run-dir ../experiment_prep/results/E6/60k/e6_60k_q50_ctx2000 \
    --provider qwen --model qwen3.8-omni-flash
# 首轮有超时/NaN 时，复用已成功的行并重试缺失行：
python tools/run_e6_second_judge.py --run-dir ... --resume --retries 2
# 已有完整 second_judge.csv 时只重算报告：
python tools/run_e6_second_judge.py --run-dir ... --reuse
```

产物：`second_judge.csv`（主 judge 与第二 judge 的逐条五维分数）、`E6_second_judge.md`
（Pearson / Spearman / ICC(2,1) / MAD / 相差 ≤1 分比例 / 拒答敏感性）。

本次结果（20 条，同条件 2000 字符；首轮 1 条超时，已用 `--resume --retries` 补齐，20/20 有效）：

| 子集 | n | Overall Spearman | ICC(2,1) | MAD（0–100） |
|---|---:|---:|---:|---:|
| 全部样本 | 20 | 0.645 | 0.503 | 4.50 |
| 排除 2 条明确拒答 | 18 | 0.507 | 0.582 | 2.28 |

系统方向：DeepSeek 的 VP−Local = −3.80 pp，Qwen = −7.00 pp，两者方向一致（VP 更低）。
低 ICC 主要来自 2 条拒答样本：主 judge 把忠实拒答当作高 faithfulness，第二 judge 同时
重罚 relevance / helpfulness。全样本 ICC 0.503 说明绝对分仍依赖 judge；论文只能把它写成
一致性检查，不能写 human validation。旧 500 字符版本的 ICC 0.230 因上下文不一致，
不再作为主结果，只作历史参考。

### 5.6 拒答诊断：低分到底来自哪里

对全部 100 条答案做启发式拒答标记（答案前 150 字含“无法/無法”）并与 top-5 gold 命中交叉：

| 指标 | Local-RAG | VP-RAG |
|---|---:|---:|
| top-5 gold 命中率 | 48/50 = 0.96 | 40/50 = 0.80 |
| 拒答条数 | 11/50 | 19/50 |
| 拒答且 gold 在 top-5 | 10/11 | 12/19 |
| 可作答条数 | 39 | 31 |
| 可作答条 DS Overall | 92.4 | 91.5 |

按查询配对拆开：

- **31 条两系统都作答**：DS Overall 92.4 vs 91.5，几乎相同；
- **8 条只有 VP 拒答**：这些查询上 Local 的 top-5 gold 命中 8/8，VP 只有 3/8，
  说明这部分是**簇剪枝漏召回**导致的拒答；
- **11 条两系统都拒答**：DS Overall 86.1 vs 82.5；原因是 qrels 只标了相关段落但段落不含答案、
  查询本身歧义（如 “new season”），以及 **500 字符截断**。

第二模型 20 条中 Qwen 最低的 4 条（17.5–43.5 分）**全部 top-5 gold 命中**，所以不是召回失败：
`test2402` 的答案明确说“文档1提到 … 内容被截断”，`test3065` 说“在 ‘t...’ 处中断”，
`test3383` 同样被截断；`test80`/`test3007` 的 gold 段落本身不回答所问（qrels 偏松）；
`test845` 的 gold 已说明 Terra 搭载遥感仪监测地球环境，生成器仍以“未出现 Terra satellite 字样”拒答。
VP 的 12 条“拒答且命中”中，6 条 gold 文档长度 >500 字符，存在截断风险。

**处理建议**：论文把“拒答率/可作答率”作为独立结果报告，质量分同时给全样本与可作答子集；
若要主张生成质量，先做一次更长上下文的敏感性重跑（`contexts.jsonl` 保存的是完整文档，
只需重跑 evaluate，不必重跑检索）。

### 5.7 上下文长度敏感性：500 → 2000 字符

同一批检索结果、同一 50 条查询 × 2 系统、同一 DeepSeek-Flash judge 与 rubric，
只把每篇文档截断从 500 放宽到 2000 字符（`--context-chars 2000`），重跑 evaluate：

| 指标 | 500 字符（主协议） | 2000 字符（敏感性） |
|---|---:|---:|
| Local-RAG Overall | 91.02 ± 8.96 | 92.53 ± 9.28 |
| VP-RAG Overall | 89.27 ± 10.26 | 92.71 ± 8.74 |
| VP−Local | **−1.75** [−3.55,+0.12], p=0.065 | **+0.18** [−1.10,+1.57], p=0.796 |
| Local 拒答 | 11/50 | 6/50 |
| VP 拒答 | 19/50 | 13/50 |
| Local 可作答 Overall | 92.41 (n=39) | 93.82 (n=44) |
| VP 可作答 Overall | 91.47 (n=31) | 94.73 (n=37) |

2000 字符下五维配对差全部跨 0：Rel −0.60 [−2.20,+1.00]、Faith +1.20 [−0.60,+3.60]、
Comp +1.60 [−0.60,+4.00]、Fluency −0.80 [−2.00,+0.20]、Useful −1.20 [−3.40,+0.80]。

旧 500 字符下 16 条“拒答→可作答”（Local 7、VP 9）在 2000 字符下被修复，例如
`test2402` 从“内容被截断，无法确定顺序”变成完整列出 Netflix 漫威剧集顺序；
`test3007` 从拒答变成给出 5-kpc 环；`test3383` 从拒答变成完整结局。
这说明 **500 字符截断是主表负向差值的重要来源，原“−1.75 pp”不稳健**。

但 2000 字符下 VP 的拒答仍为 13/50，高于 Local 的 6/50；top-5 gold 命中率仍是
0.80 vs 0.96，这部分是簇剪枝的真实召回代价。因此论文应写：
**“在可作答样本上生成质量无显著差异；VP-RAG 的拒答率更高，主要来自剪枝漏召回。”**
不能写“完全无损”，也不能只报 Overall 而隐藏拒答率。

产物：`results/E6/60k/e6_60k_q50_ctx2000/{per_query.csv,E6_summary.md,human_sample.csv,run_manifest.json}`。

## 6. 统计口径

- 描述统计：每个系统每维的 mean、std、有效 n、95% percentile bootstrap CI；
- 配对比较：只取两系统共同 query_id，计算 `vp_rag − 对照` 的配对 bootstrap CI 与双侧 p；
- 未做多重比较校正，正文不要把 p=0.04 这类边缘值写成强结论；
- 若某维有效样本 < 45/50，先查 judge 解析失败，不能直接报均值。

## 7. 论文写法（建议）

- 表题：`End-to-end generation quality on NQ (60k corpus, 50 queries, 0–100, mean±std).`
- 表注：`Five dimensions are project-defined and adapted from LLM-as-a-judge practice; they are not RAGAS/ARES metrics. Judge: DeepSeek-Flash (deepseek-chat alias), temperature 0, top-5 contexts, 500 chars per doc.`
- 第二 judge 只作附录/脚注：`A 20-sample same-condition cross-model check with Qwen3.8-Omni-Flash (2000-char contexts) gave overall Spearman 0.645; after excluding 2 abstention answers, ICC(2,1)=0.582 and MAD=2.28. This is not human validation.`
- 正文避免：
  - “Factual Accuracy 99%” → 改为 “Faithfulness to retrieved evidence: xx%”；
  - “without sacrificing generation quality” 若无显著差异，改为 “no statistically detectable degradation”；
  - “outperforms SRAG/PaRAG” → E6 没有这两个基线，不能写。

## 8. 与 E5 审计的对应

E5 第 8 项指出旧 Table V 的五维全 0.5000 是解析失败回退值。本次修改已：

1. 删除静默回退 0.5，改为 NaN + 告警；
2. 把 `accuracy` 改为 `faithfulness`，并写清“无 gold answer 时只测文档忠实性”；
3. 增加 rubric、judge 温度、样本数与 bootstrap CI；
4. 输出人工抽检表与 LaTeX 表，表注可追溯。

旧 CSV 不可复用；E6 必须重新跑。
