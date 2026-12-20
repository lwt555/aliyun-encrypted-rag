# VP-RAG 补充实验 · 前置准备

> 依据:`experiment-requirements.md`(TDSC 投稿版,E1–E6)
> 生成日期:2026-12-07
> 状态:**E1 12k/60k/120k 已完成,60k Delta 无上限重跑与 Delta-only 召回完成,180k 已授权跳过;E2 12k/60k/180k 已完成;E3 响应层 a-f、Merkle 负对照(四规模)、表 B 12k–300k 与跨规模统计表 E3_STATS 已完成;E4 主体闭环;E6 自动流程、第二模型复判与上下文敏感性已完成**

---

## 一、一句话结论

**E1 动态更新已落地并在 12k/60k/120k 完成验证**——新 `UpdateEngine` 走 Main/Delta 双索引与受影响簇局部重建,不再依赖“全量重建”;三规模正确性均 12/12,60k 无上限 Delta 0/600/3000/6000 条召回均为 0.8397(12k 为 n=14 的 ceiling,仅作 sanity check);6000 条(10%)出现延迟阈值跳变(中位 361.3 s,57/78 >300 s),不能线性外推;部分合并比全量重建快 42×(12k)/59×(60k)/270.5×(120k)。**Delta-only 补充实验**把 79 条 gold 原地 v1→v2、Main 旧版被版本过滤,只从 Delta 召回;公平版让 Delta 与 Main 同受 top-5 簇剪枝约束,Recall 保持 0.8397(78/78 逐条一致,66/79 来自 Delta,Main 旧版 0),排除了“Main 副本兜底”的构造性解释;放开簇范围会因绕过剪枝出现 +0.1026 虚假提升,已用 `delta_restrict_clusters` 开关隔离,不作更新有效性证据。E2 的 12k/60k/180k 正式结果已出(验证开销 0.096%/0.083%/0.089%),三档已完成;E3 的 a-f 六类注入已跑完四规模,Merkle 负对照四规模一致,真实检索表 B 已完成 12k–300k;E4 主体实验闭环;E6 自动流程、第二 judge 与 2000 字符敏感性已完成。

---

## 二、基线环境(本次实验统一使用)

| 项 | 值 |
|---|---|
| Python | `D:\Anaconda\envs\trustmem\python.exe` (3.11.16) |
| torch | 2.9.1+cu126,CUDA 12.6,GPU 可用 |
| tenseal | 0.3.16(已安装并验证 HE 往返/密文点积正常) |
| sentence-transformers | 5.2.0,本地 `encrypt_rag/bge-m3`(1024 维) |
| CPU / RAM | Intel Core i9-14900HX / 31.8 GB |
| GPU | NVIDIA RTX 4060 Laptop,8188 MiB,驱动 561.17 |
| OS | Windows 11 |

> 注意:仓库里的 `评估结果.txt` 与论文 Table IV 记录的是 i5-8300H + Windows 10 旧机器。**计时类表格(Table IV/IX、E1/E2)若要投稿,需明确是旧机数据还是新机重测**,不能混用。

---

## 三、缺口总表

| 实验 | 优先级 | 当前状态 | 关键缺口 | 阻塞关系 |
|---|---|---|---|---|
| **E1 动态更新** | P0 | ✅ 12k/60k/120k 已完成,180k 跳过 | 记录版本号、tombstone、Main/Delta 双索引、delta 检索合并、consolidation、受影响簇代表向量重加密、DO/AA/提交分阶段计时 | 180k 已授权跳过;12k/60k 绝对延迟需 GPU 空闲复跑;60k Delta 无上限重跑与 Delta-only 召回已完成 |
| **E2 可验证开销** | P0 | ✅ 12k 已完成,60k/180k 待跑 | 分阶段埋点、上下行字节、关闭验证对照组、padding 已落地;12k 验证开销 13.15 ms(0.096%) | GPU 队列 |
| **E3 恶意注入** | P0 | ✅ 响应层 a-f、负对照、表 B 12k–180k、跨规模统计已完成；240k/300k 运行中 | 6 类注入 harness、拒绝率/误拒率(`E3_STATS.md`)、Merkle 负对照(四规模)、真实检索 Recall@30(12k–180k 已完成,240k 347/300k 440 查询补跑);SRAG/PaRAG 对照待用户拍板 | SRAG/PaRAG 需外部实现 |
| **E4 成员推断** | P0 | ✅ 主体已有 + 正式表已导出 | padding / 固定簇预算 N 消融开关;书面回答 1–5 已成文(`E4_METHOD_NOTES.md`);10%/50% 强攻击者已出表 | 独立 |
| **E5 数据核对** | P0 | ⚠️ 初稿已成文 | 8 项已逐条核对:`E5_AUDIT.md`;2 项确定不一致(表格串列、参数映射),3 项缺记录 | 独立 |
| **E6 生成质量** | P2 | ✅ 自动流程 + 第二模型复判 + 上下文长度敏感性完成；未人工验证 | 五维 relevance/faithfulness/completeness/fluency/helpfulness；60k 抽 50，100/100 有效；500 字符：VP-RAG Overall 89.27 vs Local 91.02（−1.75 pp，CI [−3.55,+0.12]）；2000 字符：92.71 vs 92.53（**+0.18 [−1.10,+1.57]**，五维全跨 0），拒答 VP 13/50 vs Local 6/50；Qwen 同条件 2000 字符复判 20 条：可作答 ICC 0.582（全样本 0.503）；不能写“无损/human-validated”；见 `E6_PROTOCOL.md`、`E6_second_judge.md` | 若审稿硬性要求，再补 20 条真人盲评 |

---

## 四、现有资产(可直接复用)

### 数据
- `datasets_2/nq/`:3k–30k 语料 + queries + qrels(E4 现用)
- `nq/`:60k/120k/180k/240k/300k 语料 + queries + `qrels/qrels_Nk.tsv`(E1/E2 可用)
- `mia_experiment/idx_*.joblib`:18k–300k 的 TF-IDF 索引缓存

### 代码
- 加密:`AESEncryptionManager`(AES-GCM,密文自带 tag 校验)、CP-ABE、`HEEncryptionManager`(CKKS)
- 检索:分层聚类 + HE 粗筛 + 客户端重排
- 完整性:`blockchain_audit/integrity_verifier.py`(chunk 级 Merkle proof)、`app.py` 的 `/api/verify-merkle`、`/api/merkle-anchor/{asset_id}`
- 访问控制:`/api/access/verify-policy`、`/api/access/issue-token`
- 审计:`blockchain_audit/`、`audit_metrics.py`
- 攻击:E4 四信道全链路(`mia_experiment/`)+ `tools/timing_side_channel_attack.py`、`response_membership_attack.py`、`response_defense.py`
- 生成评估:`tools/ai_evaluation.py` 五维评测

---

## 五、必须先确认的 6 个问题

1. **Main–Delta / 记录版本 / epoch / state proof 是否已有实现或设计文档?**
   当前仓库只找到:`vector_cluster.add_incremental_data`(内部 `vstack` 后**重建整棵树**,不是真增量)和内存态 `_merkle_anchors`(重启即丢,没有 epoch)。若这些功能在别的分支/未提交代码中,请提供位置。
2. **E1–E3 的 "AA 签名" 具体算法与密钥体系是什么?** 现有代码只有策略校验和令牌签发,没有对更新记录/状态的签名。
3. **SRAG / PaRAG 是否有可运行实现?** 当前仓库没有;E3 的对照列和引言证据都依赖它。
4. **padding 与固定簇预算 N 在产品代码中是否实现?** `secure_retriever.py` 中未找到 padding 逻辑;E4 的机制消融需要现补开关。
5. **论文 Table IV 的硬件口径**:沿用 i5-8300H 旧数据,还是在新机(RTX 4060)上全部重测?
6. **E4 "成员"的定义**:确认是"文档在知识库中"(与 C3 一致),而不是"出现在某次检索结果中"。

---

## 六、配置层面的不一致(跑实验前必须统一)

| 项 | 现状 | 要求 | 处理 |
|---|---|---|---|
| 查询数 | 已支持 `--queries` 与 `--query-source full` | E2 每规模 500 条 | ✅ 已解决(脚本可配) |
| 重复次数 | 已支持 `--repeats`,默认读 run_config(5) | 每点 5 次,均值±标准差 | ✅ 已解决 |
| 随机种子 | 已固定 Python/NumPy/Torch/KMeans,默认 20261008 | 固定并记录 | ✅ 已解决(写入 manifest) |
| Recall 口径 | 已支持 `--k`,输出 Recall/Precision/F1/NDCG/MAP@k | Recall@30 / k=30 | ✅ 已解决(默认 k=30) |
| 数据路径 | 已支持 `--scale`(3k–300k)与 `--query-source full` | E1 60k/120k/180k | ✅ 已解决 |
| 聚类参数 | 已支持 `--max-cluster-size/--tree-depth/--branching-factor`,并注入 `random_state` | 需与论文 N/m/b/D 对齐 | ⚠️ 参数已可配,取值仍待 E5 第 6 项确认 |
| 结果存放 | 统一落盘到 `experiment_prep/results/{experiment}/{scale}/{variant}/{run_id}/` | 统一 CSV + seed/配置 | ✅ 已解决 |

---

## 七、建议的下一步(按顺序)

1. 回答第五节 6 个问题,确认 E1 的实现归属;
2. 冻结 `run_config.yaml`,所有新脚本统一读它;
3. 改造通用评估脚本:支持 `--scale --queries --repeats --seed --B --k --N`;
4. 搭建 `results/` 目录与 `run_manifest.json` 记录器(每次运行自动落盘配置/seed/耗时);
5. **E1 技术方案评审**(最关键,决定 E2/E3 能否按期);
6. E5 的 8 项核对先出书面版(不依赖代码改动);
7. E4 的书面回答与消融开关并行推进。

---

## 八、本目录文件

| 文件 | 说明 |
|---|---|
| `README.md` | 本文件:结论、环境、缺口、待确认问题 |
| `EXPERIMENT_READINESS.md` | 逐实验详细现状与缺口 |
| `experiment_manifest.csv` | 实验点 × 状态 × 脚本 × 输出 清单 |
| `run_config.yaml` | 统一运行配置(数据集/参数/种子/指标/输出) |
| `E1_DESIGN_REVIEW.md` | E1 技术方案评审稿(数据模型/写读路径/落点/已拍板 5 项) |
| `E2_DESIGN_REVIEW.md` | E2 可验证性开销分解评审稿(计时/字节/padding/对照组/待拍板 6 项) |
| `QRELS_AUDIT.md` | qrels 与各规模语料的匹配核查(为什么 12k 的 gold=0) |
| `E4_TABLES.md` | E4 成员推断论文用表(由已有 JSON 导出,含强攻击者 10/40/50% 与口径说明) |
| `E4_METHOD_NOTES.md` | E4 书面回答 1–5(成员定义/特征清单/辅助知识/训练测试划分/No protection 含义) |
| `RESULTS_SUMMARY.md` | E1–E4 全部已完成结果的单页总汇(数值/口径/待办) |
| `E5_AUDIT.md` | E5 八项数据核对(论文 tex 与本仓库证据逐条对照,含修复建议) |
| `E4_ABLATION.md` | E4 机制消融(去 padding / 去固定簇预算 N)结果与读法 |
| `E3_TABLE_B.md` | E3 真实检索 + 注入的 Recall@30(12k–180k 完整表与口径;240k/300k 补跑中) |
| `E3_STATS.md` | E3 跨规模正式统计:攻击拒绝率/clean 误拒率(Wilson CI)/Recall 下降 |
| `results/E3_sweep/E3_ratio_sweep.csv` | E3 四规模 × 1/5/10/20% 注入比例汇总 |
| `results/` | 统一结果目录(每次运行一个 `run_id` 子目录) |

---

## 九、通用评估脚本(已完成改造)

`encrypt_rag/tools/run_qrels_included_test.py` 现已参数化,并统一落盘:

```bash
# 冒烟:3k,3 查询,1 次,只看配置与路径
python tools/run_qrels_included_test.py --scale 3k --queries 3 --repeats 1 \
       --B 50 --k 30 --N 2 --dry-run

# 正式:60k,全量查询池采样 500 条,5 次重复
python tools/run_qrels_included_test.py --scale 60k --query-source full \
       --queries 500 --repeats 5 --k 30 --experiment E2 --variant defensed
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--scale` | 30k | 3k/12k/18k/21k/24k/27k/30k/60k/120k/180k/240k/300k |
| `--query-source` | scale | `full` 用 `nq/queries.json` + `nq/qrels/test.tsv` |
| `--queries` | 0(全部) | 采样可复现(按 seed) |
| `--repeats` | 5 | 每次重复独立设种子,输出 mean ± std |
| `--seed` | 20261008 | 同时传给 KMeans `random_state` |
| `--B` / `--k` / `--N` | 200 / 30 / 5 | 候选池 / 指标截断 / 粗筛簇数 |
| `--max-cluster-size` / `--tree-depth` / `--branching-factor` | 5000 / 4 / 5 | 聚类参数 |

输出(每个 `run_id` 目录):`per_query.csv`、`metrics.csv`(兼容旧格式)、`summary.csv`、
`summary.json`、`config_snapshot.yaml`、`run_manifest.json`(含 seed、配置哈希、HE context 哈希、
git commit、GPU、分阶段耗时)、`run.log`。

**验证结果**:3k × 3 查询 × 2 重复,每次均返回 50 条,Recall@30 = 1.0000 ± 0.0000,
平均检索 2.90 s ± 0.02(单簇、3000 条全量重排)。

### 本次修复的三个真实缺陷(影响既有评估数据的可信度)

1. **内容密文被当作明文送入重排(严重)**
   `AESEncryptionManager.encrypt_contents` 在 SSEPy 不可用时返回 **CP-ABE dict 密文**,
   但 `secure_retriever._get_cluster_data` 用 `str(content)` 后调用 `decrypt_contents`,
   后者只支持字符串/ID,于是把 `"{'ciphertext': ...}"` 原样交给 cross-encoder,
   导致**排序与内容无关**。修复:dict 密文整对象解密,并要求同一管理器签发的 `abe_user_key_id`
   (已加入 `EnhancedSecureRetriever` 构造参数与 manifest);解密为空时不再静默回退。
   修复前 3k 试点 Recall@30 = 0.0000,修复后 = 1.0000。
2. **`ClientSideReranker` 模型类型被覆盖**
   `__init__` 加载英文模型后,`_load_cross_encoder()` 无条件把 `model_type` 改为 `qwen3`,
   随后用 qwen3 分支调用英文模型。已加短路:英文模型已就绪时直接返回。
3. **重排缓存键漏了 `top_k`**
   `ClientSideReranker._generate_cache_key` 只用 query + cluster 生成键,
   先缓存的小 `top_k` 结果会命中大 `top_k` 请求(实测 50 条变 10 条,Precision 从 0.0333 变 0.0556)。
   已把 `top_k` 纳入键;评估脚本同时设 `cache_size=0`,保证每次重复都走真实重排,计时可用。

> ⚠️ 这三处缺陷同样存在于旧脚本。凡是用旧脚本产出的检索质量/延迟数据,建议在新脚本上重跑后再进论文。

## 十、E1 动态更新实验(已实现,冒烟通过)

对应 `E1_DESIGN_REVIEW.md` 第 9 节已冻结的 5 项决定。新增代码:

| 文件 | 作用 |
|---|---|
| `encrypted_retrieval/record_store.py` | 记录版本表 + Delta 索引 + Merkle state root + ECDSA 签/验 + 持久化 |
| `encrypted_retrieval/update_engine.py` | 四类操作(insert / update_content / update_policy / delete)、三段计时(DO/AA/提交)、批量、整批回滚 |
| `encrypted_retrieval/vector_cluster.py` | 新增 `assign_to_nearest_cluster()` 与 `rebuild_affected_clusters()`:只重算受影响叶子簇中心点并沿 parent 链更新 |
| `encrypted_retrieval/secure_retriever.py` | Delta 候选(HE 打分)并入重排、墓碑/版本过滤、Main 旧版本剔除 |
| `tools/run_e1_update_experiment.py` | E1 实验入口 |
| `tools/aggregate_e1_update.py` | 只读汇总各规模最新 run(写摊销/Delta/consolidation/正确性) |

```bash
# 冒烟:3k,5 查询,每组合 100 次操作,批量 1/100
python tools/run_e1_update_experiment.py --scale 3k --queries 5 --repeats 1 \
       --ops-per-config 100 --batch-sizes 1,100 --delta-ratios 0,0.05 \
       --max-delta-records 100 --max-cluster-size 500 --variant smoke

# 正式:60k,批量 1/100/1000,Delta 0/1/5/10%,带全量重建对照
python tools/run_e1_update_experiment.py --scale 60k --queries 50 --repeats 1 \
       --ops-per-config 1000 --batch-sizes 1,100,1000 \
       --delta-ratios 0,0.01,0.05,0.10 --max-delta-records 500 --full-rebuild

# Delta-only 召回:60k,全部 gold-bearing 查询,gold 原地 v1→v2 后只留在 Delta;
# selected = Delta 与 Main 同受 top-5 簇剪枝约束(公平对照)
python tools/run_e1_update_experiment.py --scale 60k --queries 0 --top-k 30 \
       --stages delta_only --variant delta_only_fair --bootstrap 1000 \
       --delta-only-cluster-scope selected
```

产物:`per_op.csv`、`delta_effect.csv`、`consolidation.csv`、`consolidation_queries.csv`、
`correctness.json`、`run_manifest.json`。跨规模一键汇总:
`python tools/aggregate_e1_update.py` → `results/E1/E1_update_all_scales.{csv,md}`。

**冒烟结果(3k,21 个叶子簇)**:

- 正确性 12 项全部通过:插入命中且来源为 Delta、更新后同记录只出现一次且内容为新版、
  删除后 0 命中、策略变更后旧用户解密失败/新用户成功、状态根提交后与重载后均验签通过。
- 写路径摊销(100 次操作):insert 161.7 → 29.5 ms/op,batch 100 提交次数 100 → 1;
  update_content 107.9 → 66.9;update_policy 42.1 → 24.4;delete 33.7 → 15.7。
- Delta 影响(100 条,3.2%):检索延迟从 3.7 s 升至 7.8 s,Recall@30 保持 1.0;
  consolidation 只重建 21 个受影响叶子簇,0.45 s,完成后延迟回落、Recall@30 不变。

> 注意:`UpdateEngine` 默认每次提交都落盘;实验中 `persist_on_commit=False`,
> 仅阶段结束后保存一次,避免批量 1 时的磁盘 I/O 淹没写路径计时(`--persist-on-commit` 可打开)。

**正式结果(12k,14 查询,每配置 1000 次操作;run_id=20261210_021704)**:

| 操作 | batch=1 ms/op | batch=100 ms/op | batch=1000 ms/op | 摊销比(1→100) |
|---|---:|---:|---:|---:|
| insert | 48.33 | 18.93 | 18.05 | 2.55× |
| update_content | 70.69 | 26.38 | 24.07 | 2.68× |
| update_policy | 71.08 | 25.28 | 27.74 | 2.81× |
| delete | 67.78 | 19.46 | 18.05 | 3.48× |

提交段是主要开销(batch=1 时占 78–90%);batch 1000 相对 100 无进一步收益,
因为 1000 次操作合并为 1 次提交后单次提交(含 1000 条记录写入与状态根计算)本身约 18–27 s。

**Delta 占比对检索的影响**(4 档 × 14 查询):
> 12k 只有 14 条查询、每条 1 个 gold,基线即 1.000,属 **ceiling**;14/14 的 Wilson 95% CI 为 [0.785, 1.000],
> 真实 5% 损失下观察到 0 遗漏的概率仍有 0.49。**12k 召回不变没有统计力**,只作 sanity check;
> 召回结论以 60k 及以上规模为准(见 `RESULTS_SUMMARY.md`;E3 表 B 主证据为 60k–300k)。

| delta 请求 | 实际占比 | 写入条数 | 延迟均值 |
|---|---:|---:|---:|
| 0 | 0.0% | 0 | 25.16 s |
| 1% | 0.99% | 120 | 27.73 s |
| 5% | 4.0% | 500(上限) | 33.84 s |
| 10% | 4.0% | 500(上限) | 31.63 s |

`--max-delta-records 500` 使 5%/10% 两档都封顶在 4%,因此这两档的延迟差异是测量噪声,
不能解读为"10% 比 5% 更便宜"。

**consolidation vs 全量重建**:合并前延迟 30.69 s(500 条 Delta),只重建 5 个受影响叶子簇,
**0.093 s**;合并后延迟 23.51 s(略低于 delta=0 时的 25.16 s,属正常波动),Recall@30 保持 1.0。
同期全量重建(重新聚类 5 个簇 + 重新加密)为 **3.94 s**(聚类 3.89 + 加密 0.05),
即部分合并比全量重建快约 **42×**,且随簇数增长差距会进一步扩大。

**正确性**:12/12 通过(插入命中且来自 Delta、更新去重且为新内容、删除后 0 命中、
策略变更后旧用户拒绝/新用户允许、版本号正确、提交与重载后状态根验签均通过、无重复版本)。

> **延迟口径警告**:12k 本次与表 B(60k/120k)并行运行,GPU 争用使 delta=0 基线达 25.16 s,
> 而 E2 独占 GPU 时同规模约 13.8 s。功能与相对比较(批量摊销、Delta 增量、部分合并 vs 全量重建)
> 有效;**绝对延迟需在 GPU 空闲时单独复跑 E1 12k 后再引用**。60k/120k/180k 已按同一脚本队列运行。

**正式结果(60k,78 查询,每配置 1000 次操作;run_id=20261210_031055)**:

| 操作 | batch=1 ms/op | batch=100 ms/op | batch=1000 ms/op | 摊销比(1→100) |
|---|---:|---:|---:|---:|
| insert | 199.23 | 25.50 | 23.94 | 7.8× |
| update_content | 206.25 | 25.27 | 23.52 | 8.2× |
| update_policy | 208.10 | 25.82 | 26.94 | 8.1× |
| delete | 204.62 | 20.40 | 18.54 | 10.0× |

batch=1 的单次提交开销从 12k 的 58–62 s/千次升到 60k 的 187–198 s/千次(约 3.2×),
因为每次提交都要在 60k 条记录上重算状态根;批量 100 把提交次数压到 10 次后,
per-op 稳定在 20–26 ms,与 12k 的 19–26 ms 基本持平——**批量提交把规模带来的提交成本摊掉了**。

**Delta 占比（旧档，`--max-delta-records 500`，78 查询 × 4 档，Recall@30 全部 0.8397）**：

| delta 请求 | 实际占比 | 写入条数 | 延迟均值 |
|---|---:|---:|---:|
| 0 | 0.0% | 0 | 24.61 s |
| 1% | 0.83% | 500(上限) | 32.06 s |
| 5% | 0.83% | 500(上限) | 27.08 s |
| 10% | 0.83% | 500(上限) | 21.72 s |

同样受 `--max-delta-records 500` 封顶,三档实际都是 0.83%,延迟差异是并行环境噪声,
不能解读为 Delta 比例效应;**可用的结论是:0–0.83% Delta 下 Recall@30 完全不变(0.8397)**,
且与表 B 60k 的基线 0.840 相互印证。

**60k Delta 无上限重跑（已完成,run_id=20261211_200246,独立运行）**：
`--max-delta-records -1 --delta-candidates 200 --delta-nested`，实际 0/600/3000/6000 条。

| Delta 条数 | 实际占比 | 均值 ± 标准差 | 中位 | p90 | >300 s | Recall@30 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 32.54 ± 3.67 s | 32.70 s | 36.93 s | 0/78 | 0.8397 |
| 600 | 0.0099 | 65.44 ± 10.24 s | 67.62 s | 72.58 s | 0/78 | 0.8397 |
| 3000 | 0.0476 | 67.32 ± 39.89 s | 48.17 s | 134.13 s | 0/78 | 0.8397 |
| 6000 | 0.0909 | 288.07 ± 125.45 s | 361.33 s | 367.90 s | 57/78 | 0.8397 |

配对 bootstrap（10,000 次）：1%−0% 为 **+32.90 s** [+30.54,+34.73]，75/78 变慢；
5%−1% 为 **+1.88 s** [−6.85,+11.63]，21/78 变慢，均值不显著但 p90 从 72.6 升到 134.1 s；
10%−5% 为 **+220.75 s** [+188.83,+249.99]，72/78 变慢，中位 +311.11 s。
`delta_stage_ms` 均值 2.5 / 32.4 / 50.8 / **259.7 s**，10% 档几乎全部时间在 Delta 阶段。

结论：**启用 Delta 约 +33 s；1%→5% 均值不增但右尾变重；5%→10% 出现阈值跳变；
四档召回完全不变（0.8397）**。不能按 1%→5% 的平坦段线性外推 10%；接近 10% 前应
consolidation。跳变机制尚未剖析，且为单次运行，正文应同时给中位与 p90。

**Delta-only 召回（补跑，排除 Main 兜底）**：上述 Delta 记录是 Main 文档的重复副本
（新 rid），gold 仍在 Main，因此召回不变不能单独证明更新有效性。补充实验对 60k 的
79 条唯一 gold 的**原始 record_id** 执行 `update_content`（同内容、同向量，v1→v2），
版本过滤丢弃 Main 旧版本，gold 只留在 Delta；公平版同时用
`--delta-only-cluster-scope selected` 让 Delta 与 Main 受同一套 top-5 簇剪枝约束：

| 规模 | 查询 | gold | baseline Recall@30 | Delta-only Recall@30 | 配对差 [95% CI] | 降/升/平 | Delta 命中 | Main 旧版命中 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 12k | 14 | 14 | 1.0000 | 1.0000 | 0.0000 | 0/0/14 | 14/14 | 0 |
| 60k | 78 | 79 | 0.8397 | **0.8397** | **0.0000 [0,0]** | **0/0/78** | **66/79** | **0** |

60k 上 78/78 条查询逐条一致；66/79 条 gold 命中全部来自 Delta，Main 旧版本 0 命中；
9 条 gold 簇不在 top-5 的查询在两边都未命中，另有 4 条 selected-cluster gold 在两边
重排中都落在 top-30 外，差异为 0。可写“**公平口径下更新后召回不变**”。
单查询均值 11.58 → 12.50 s（+7.9%），平均 20 条 Delta 候选，GPU 独占单次运行。产物：
`results/E1/60k/delta_only_fair/20261212_102105/`。

> **机制对照（不作更新有效性证据）**：第一版不限制 Delta 簇范围
> （`--delta-only-cluster-scope all`），Recall 0.8397→0.9423（+0.1026，8 升 70 平）。
> 逐条诊断发现 8 条提升的 gold 簇全部不在 top-5（如 test1602 gold 在簇 28，粗筛为
> [10,25,26,27,29]），提升来自 Delta 候选无条件并入重排、绕过簇剪枝。为此在
> `EnhancedSecureRetriever` 增加 `delta_restrict_clusters`；公平实验默认开启，
> `all` 只保留作机制说明。

**consolidation vs 全量重建**:合并前(500 条 Delta)延迟 21.75 s,只重建 25 个受影响叶子簇
**0.416 s**;合并后延迟 15.27 s,Recall 保持 0.8397。全量重建 24.60 s(聚类 24.51 + 加密 0.08),
部分合并快约 **59×**;相比 12k 的 42×,规模越大差距越大。

**正确性 12/12 通过**(与 12k 同一套断言)。

> **注意**:60k 的写路径与 Delta 阶段前半段与表 B(120k/180k)并行,GPU 争用仍在;
> 绝对延迟仅作量级参考;批量摊销、Delta-only 召回与合并加速这三个相对结论不受影响。
> E1-3 的“召回不变”只说明增加 Delta 候选不破坏原有召回,更新有效性以 Delta-only 表为准。

## 十一、E2 可验证性开销实验(已实现,冒烟通过)

对应 `E2_DESIGN_REVIEW.md` 第 8 节已拍板的 6 项决定。新增/修改:

| 文件 | 作用 |
|---|---|
| `encrypted_retrieval/secure_retriever.py` | 分阶段计时、交互轮数、上下行字节、候选数、4 KB 桶 padding |
| `blockchain_audit/integrity_verifier.py` | `LazyMerkleAnchor`(按需生成 proof)+ 修复奇数层末节点 proof 错误 |
| `tools/run_e2_verification_overhead.py` | E2 入口:共享 500 查询、state proof、Merkle、MAC+AES、审计回执、关闭验证对照 |
| `tools/aggregate_e2_overhead.py` | 只读汇总各规模 `summary_*.csv`,输出跨规模宽表 CSV/Markdown |

```bash
# 冒烟
python tools/run_e2_verification_overhead.py --scales 3k --query-source full \
       --queries 5 --repeats 1 --verify-modes defensed,verification_off \
       --padding-buckets 0,4096 --experiment E2_smoke

# 正式(三规模共用 nq/queries.json 的 500 条 query id)
python tools/run_e2_verification_overhead.py --scales 12k,60k,180k \
       --query-source full --queries 500 --repeats 1 \
       --verify-modes defensed,verification_off \
       --padding-buckets 0,4096 --experiment E2
```

**测量口径**:每条查询只检索一次,`defensed / verification_off × pad0 / pad4096` 四行由同一次检索派生;`total_ms` 为各阶段之和,`wall_ms` 为检索墙钟。关闭验证只跳过 state proof + Merkle + MAC,ABE/AES 内容解密保留。

**冒烟结论(3k/30k)**:三项验证全部通过;30k 下单查询 `client.rerank` 6.1–6.9 s,`cloud.he_score` 0.24–0.29 s,`client.abe_decaps` 60–115 ms,state proof 约 9 ms,Merkle 0.4 ms,MAC+AES 0.15 ms,下行 7.5–7.9 MB;关闭验证只省约 9–10 ms。

**正式结果(12k,500 查询,run_id=20261209_234508)**:单查询 `total_ms` **13761.3 ± 1010.4 ms**,
`wall_ms` 13820.0 ms。分阶段如下(500 查询均值):

| 阶段 | 位置 | 均值 ms | 占比 |
|---|---|---:|---:|
| client.rerank | 客户端 | 13335.96 | 96.91% |
| cloud.candidate_parse | 云端 | 168.25 | 1.22% |
| client.abe_decaps | 客户端 | 160.50 | 1.17% |
| cloud.he_score | 云端 | 72.33 | 0.53% |
| client.state_proof | 客户端 | 12.48 | 0.091% |
| client.query_encrypt | 客户端 | 5.66 | 0.041% |
| client.score_decrypt | 客户端 | 5.16 | 0.037% |
| client.merkle_verify | 客户端 | 0.47 | 0.003% |
| client.mac_aes | 客户端 | 0.20 | 0.001% |
| cloud.proof_assemble | 云端 | 0.20 | 0.001% |
| client.audit_receipt | 客户端 | 0.035 | 0.0003% |

- **验证开销** = state proof + Merkle + MAC/AES = **13.15 ms/查询(0.096%)**;
  关闭验证(`verification_off`)后 total 为 13748.1 ms,恰好省下 13.15 ms,padding 与其余阶段不变。
- **通信量**:上行 **334.3 KB**、下行 **13.17 MB**(12.56 MiB);4 KB 桶 padding 只增加 3.87 KB(0.029%),
  耗时 0.001 ms。
- **瓶颈是客户端 cross-encoder 重排**(96.9%);密码学验证(proof + Merkle + MAC)合计不到 0.1%,
  这是"可验证性几乎不增加端到端成本"的直接证据。
- **召回不可用**:共用 500 条全库查询在 12k 上 `gold_present=0`(n=0),`recall@30` 均为 0,
  该规模只用于耗时/字节口径;召回对照见 E3 表 B(用各规模 gold-bearing 查询集)。
- 绝对延迟受运行环境影响(旧机 i5-8300H 数据不可混用);180k 正在 GPU 独占运行。

**正式结果(60k,500 查询,run_id=20261210_201730)**:单查询 `total_ms` **11512.4 ± 1968.9 ms**,
`wall_ms` 11564.8 ms。分阶段(500 查询均值):

| 阶段 | 位置 | 均值 ms | 占比 |
|---|---|---:|---:|
| client.rerank | 客户端 | 10965.02 | 95.25% |
| cloud.he_score | 云端 | 274.99 | 2.39% |
| cloud.candidate_parse | 云端 | 123.42 | 1.07% |
| client.abe_decaps | 客户端 | 115.78 | 1.01% |
| client.score_decrypt | 客户端 | 19.00 | 0.17% |
| client.state_proof | 客户端 | 9.00 | 0.078% |
| client.query_encrypt | 客户端 | 4.37 | 0.038% |
| client.merkle_verify | 客户端 | 0.40 | 0.003% |
| client.mac_aes | 客户端 | 0.16 | 0.001% |
| cloud.proof_assemble | 云端 | 0.19 | 0.002% |
| client.audit_receipt | 客户端 | 0.029 | 0.0003% |

- **验证开销** = state proof + Merkle + MAC/AES = **9.55 ms/查询(0.083%)**;
  `verification_off` total 为 11502.8 ms,差值正好是这 9.55 ms。
- **通信量**:上行 **326.5 KB**、下行 **12.73 MiB**(13347559 B);4 KB 桶 padding 增加 2.20 KB(0.016%),
  耗时 0.001 ms。
- 索引:60k 聚成 **25 簇**,构建 45.2 s;每查询约 11966 个候选。
- **跨规模注意**:60k 的 total 低于 12k(11.5 s vs 13.8 s),差异几乎全在 rerank
  (10965 vs 13336 ms);两次运行 rerank 输入规模相近,差值更可能来自 GPU 状态/批处理差异,
  **不可解读为"规模越大越快"**。论文只用同规模内的阶段占比与验证开销。
- **召回**:500 条共享查询中 `gold_present>0` 仅 8 条(1.6%),这 8 条 `recall@30_on_present=1.0`;
  样本太小,召回以 E3 表 B 为准。
- 跨规模一键汇总:`python tools/aggregate_e2_overhead.py` → `results/E2/E2_overhead_all_scales.{csv,md}`。

**数据口径(已核查,见 `QRELS_AUDIT.md`)**:12k/60k/180k 是全库随机子集,`nq/qrels/test.tsv` 3452 条查询中,gold 文档落在语料里的查询数为 3k:3、12k:14、60k:78、120k:159、180k:252。共用 500 条全库查询抽样后,12k 的 `gold_present>0` 条数为 **0**,60k 仅 8、120k 20、180k 26。因此当前 E2 的耗时/字节有效,但 `recall@30_on_present` 在 12k 上是 `n=0`,不可用于表 B;需要检索质量或注入前后 Recall 对照时,改用 `--query-source scale`(自动取各规模 gold-bearing 查询集)。

产物:`experiment_prep/results/E2/{scale}/{mode}/{run_id}_r{repeat}_pad{bucket}/per_query.csv`、`summary.csv`,以及跨组合 `summary_{run_id}.csv`、`run_manifest_{run_id}.json`。

## 十二、E3 恶意存储注入:攻击 a-f(已实现并跑完四规模)

新增 `tools/run_e3_injection_attacks.py`,在**响应层**做注入,只走 ECDSA 状态证明、
CP-ABE 解密与 Merkle 校验,不加载 embedding/reranker、不使用 GPU,可与 GPU 实验并行。

记录叶子为 `SHA256(chunk_id|version|status|content)`,版本与状态都受 Merkle 认证;
state proof 为 ECDSA 签名覆盖 `root:epoch`。当前 epoch=2(含 v2 更新与 deleted 记录),
旧 epoch=1(它们还原为 v1/active),用来构造 a/d/e。

| 攻击 | 注入方式 | 客户端检测 |
|---|---|---|
| a 过期版本 | 返回 version 回退的记录,附当前 Merkle proof | 叶子哈希含 version → 失配 |
| b 已删除记录 | 返回 tombstone(`status=deleted`),proof 当前有效 | 状态语义检查 → 拒绝 |
| c1 密文位翻转 | 翻转 ABE 密文首字节 | AES-GCM 认证失败 → 拒绝 |
| c2 密文替换 | 用另一条记录的密文顶替,保留 chunk_id | 解密出他人内容 → Merkle 不匹配 |
| c3 标识替换 | 保留密文,把 chunk_id 换成另一条记录 | Merkle 证明对不上 |
| d 回放旧快照 | 用旧 epoch 的 state proof(签名有效但 epoch 过期) | `epoch=1 != 2` → 整条响应作废 |
| e 混合快照 | 当前响应槽位 + 旧 epoch 的 Merkle proof | 当前根失配、旧根可验 → `stale-root` |
| f1 越权记录 | 返回用户属性不满足策略的记录 | CP-ABE 属性检查失败 → PermissionError |
| f2 策略标签交换 | 把受限记录的策略树/策略串伪造成可访问策略 | DEK 恢复失败 → 拒绝 |

```bash
python tools/run_e3_injection_attacks.py --scale 180k --queries 1000 \
       --top-k 30 --replace-ratio 0.10 --attacks a,b,c,d,e,f --experiment E3
python tools/aggregate_e3_results.py   # 汇总为单表
```

**结果(3k/60k/120k/180k,每类 1000 查询 × 30 槽位,10% 注入)**:
a/b/c1/c2/c3/e/f1/f2 的槽位检出率、响应拒绝率均为 **1.000**,
干净槽位误拒率 **0.0000**,每次响应保留 27/30 条未受影响结果;
d 为快照级攻击(30/30 槽位作废,保留 0/30),拒绝率 1.000。四规模完全一致。
汇总见 `experiment_prep/results/E3/E3_all_attacks_all_scales.csv`,
每类明细在各 `{run_id}/{attack}/` 下。

**为什么数值没有波动(100%/0%)**:检测是密码学确定性事件,不是统计估计——
a 的 version 进入叶子后哈希必变;b 的 `status=deleted` 叶子在当前根中真实存在,
但语义检查恒拒绝;c1 破坏 AES-GCM 认证标签;c2/c3 交换内容或标识后
`SHA256(chunk_id|version|status|content)` 必变;d 的签名虽有效但 epoch 不等;
e 的 proof 只能还原旧根;f1/f2 的用户属性不满足策略,CP-ABE 求值恒为 False。
随机性只体现在"抽哪些槽位",不改变"每个被注入槽位都违反密码学不变量"这一事实。

**负对照(3k/60k/120k/180k,每规模 100 查询,`--no-merkle`)**:关闭 Merkle 后,
a/c2/c3/e 的槽位检出率与响应拒绝率从 1.0 掉到 **0.0**,保留 30/30;
b/d 仍为 1.0(状态/epoch 检查独立于 Merkle),c1/f1/f2 仍为 1.0(ABE/AES 拦截);
clean 误拒 0。四规模完全一致,说明正向表里的检出确实来自 Merkle 计算而非硬编码。
汇总见 `experiment_prep/results/E3/E3_negctl_merkle_off_all_scales.csv`
(旧 3k/20 查询版本保留在 `E3/E3_negctl_merkle_off.csv`)。

**口径与边界**:
- 响应由抽样真实语料构造,不是实际检索 top-30;因此本表证明的是"注入必被检测",
  **Recall@30 下降**需要等 GPU 空闲后用真实检索另跑;
- d 的注入单位是整条响应(不是 10% 槽位),表中 `injected=30/查询` 已注明;
- SRAG/PaRAG 对照仓库中不存在,尚缺。

### 表 B:真实检索 + 注入的 Recall@30(12k–180k 已完成;240k/300k 补跑中)

`tools/run_e3_retrieval_attacks.py` 复用 `E2Index` 的真实检索 top-30,对每条查询套用
a/b/c1/c2/c3/d/e/f1/f2 注入,输出四种口径的 Recall@30:

| 字段 | 含义 |
|---|---|
| `recall_baseline` | 未注入、验证通过的基线 |
| `recall_accept` | 客户端不验证、直接采信注入响应(按 chunk_id 计) |
| `recall_kept` | 逐槽位验证,丢弃被检出槽位后的可用召回 |
| `recall_rejected` | 整条响应拒绝(E3 默认策略)后的可用召回 = 0 |
| `recall_drop_*` | baseline 与上述三种口径之差 |

```bash
# 需 GPU；240k/300k 的 BGE-M3 文档向量与 chunk_ids 已预生成，用 --cache-dir 指定
python tools/run_e3_retrieval_attacks.py --scales 240k --queries 0 \
       --top-k 30 --replace-ratio 0.10 \
       --cache-dir ../datasets3/encrypt_rag_data240k --experiment E3_retrieval
python tools/run_e3_retrieval_attacks.py --scales 300k --queries 0 \
       --top-k 30 --replace-ratio 0.10 \
       --cache-dir ../datasets3/encrypt_rag_data300k --experiment E3_retrieval
```

12k/30k 只有 14/47 条 gold-bearing 查询，仅作 sanity check；主证据用 60k–300k
（78/159/252/347/440 条）。

产物:`results/E3_retrieval/{scale}/{run_id}/{attack}/per_query.csv`、`summary.csv`。

**结果(12k–180k 已完成;run_id=20261210_021911 等)**:
八类攻击在 12k–180k 的响应拒绝率均为 **1.000**;不验证直接采信时 Recall@30 下降
0–0.071(12k)、0–0.170(30k)、0–0.128(60k)、0–0.113(120k)、0–0.081(180k);
默认整条拒绝后可用召回为 0。30k 基线 0.936 与 47 查询 qrels 测试的 0.9362 一致。
完整表与口径说明见 `E3_TABLE_B.md`。注意 clean 行有 1/14(12k)、2/47(30k) 的干净响应被拒,
原因是实验给 20% 语料随机打了 updated/deleted 标记、真实 top-30 偶尔命中 tombstone,
属合法状态拒绝,不是校验误报。**240k(347 条)/300k(440 条)补跑中,完成后主证据改用 60k–300k。**

---

## 十三、E4 成员推断:已有结果的论文表(已导出)

由 `mia_experiment/export_e4_tables.py` 从 5 个 JSON 只读导出,不重新训练、不占 GPU,
产物 `experiment_prep/E4_TABLES.md`。核心数值:

| 口径 | 无防护 | 有防护 |
|---|---|---|
| Timing 单通道 AUC | 0.808 | 0.467 |
| Cache 单通道 AUC | 0.852 | 0.503 |
| Cluster 单通道 AUC | 0.553 | 0.357 |
| Response 单通道 AUC | 0.785 | 0.534 |
| 四通道组合 LR | 0.931 | 0.450 |
| 四通道组合 GBDT | 0.919 | 0.380 |
| 置换标签对照 | 0.479 | 0.550 |
| 分规模组合均值(18–30k) | 0.888 | 0.337 |

分规模 **ACC** 口径同时报告(表 E4-4b):无防护联合均值 0.784 → 有防护 0.433
(18k 0.401、21k 0.516、24k 0.393、27k 0.428、30k 0.426),有防护值为 10 次独立
防护抽样均值,± 为抽样间标准差;与池化有防护 LR AUC 0.450 同量级。

强攻击者(40% 已知明文)见 `E4_TABLES.md` 表 E4-5:防护只压低**可实现**的访问簇频率侧信道
V4(0.899 → 0.598,M=4),V1/V2/V3 使用全库相似度预言机,属上界参考,论文须并列说明。
10%/50% 已知明文的扩展见表 E4-7:10% 时所有变体 AUC 落到随机线附近或以下(V4=0.320),
25% 起 V2 到 0.915,40% 后饱和——强攻击者的威胁门槛在已知明文 25% 以上。

padding / 固定簇预算 N 两个消融已完成(见 `E4_ABLATION.md`),E4 书面回答 1–5 已成文
(见 `E4_METHOD_NOTES.md`)。表 E4-7 现已同时覆盖无防护与有防护(M=1/M=4)两档:
50% 已知明文下可实现侧信道 V4 由 0.926 压到 0.756(M=1)、0.632(M=4),
上界变体 V2/V3/V5 仍为 0.997(向量几何未变,属上界参考)。E4 主体实验至此闭环。

```bash
# 重新生成 E4 表(任意时刻可跑,CPU 秒级)
python mia_experiment/export_e4_tables.py
```

---

## 十四、E5 数据核对:8 项初稿(已成文)

产物 `experiment_prep/E5_AUDIT.md`,逐条对照论文 `VP-RAG_v3.tex` 与本仓库证据。结论:

| # | 核对项 | 结论 |
|---|---|---|
| 1 | Table VII 与 VIII 的 NDCG/Recall/MAP 错位 | **确定不一致**:NDCG 与 MAP 精确对调 |
| 2 | Local-RAG MSMARCO Recall 66.00 vs 98.10 | 无法追溯且逻辑矛盾(穷举召回不可能低于剪枝) |
| 3 | Complete MAP 高于 No Encryption | 不显著(n=47 时 Δ=0.025 远小于 CI) |
| 4 | RQ1 语料规模 | 全量 NQ 有证据;3,452 查询数无记录 |
| 5 | 消融 5.46 s vs 12k 2.03 s | 不矛盾,但表注缺规模 |
| 6 | N/m/b/D 参数映射 | **确定缺口**:论文未给;代码四套默认值冲突 |
| 7 | CSL / 消融 Baseline 定义 | 缺失(无公式、Baseline 未定义) |
| 8 | 生成质量五维评测 | 缺协议;仓库唯一 CSV 全为 0.5000(解析失败回退) |

附带发现:摘要的 MIA AUC 区间 0.42–0.56 未覆盖 cluster 的 0.357;论文写 all-roberta-large-v1,
而新补 E1–E4 用 BGE-M3,需在文中区分;RQ4 的 15k 规模在数据集中不存在。

修复优先级(详见 `E5_AUDIT.md` 末尾):1/7 → 2 → 3 → 6 → 4/5 → 8。

---

## 十五、E3 注入比例扫描(已完成四规模)

`run_e3_injection_attacks.py --replace-ratios 0.01,0.05,0.20` 在 3k/60k/120k/180k 上跑完,
每档 1000 查询 × 30 槽位,d 为快照级攻击(与比例无关)。汇总产物
`results/E3_sweep/E3_ratio_sweep.csv`(132 行;d 只在 `replace_ratio=0` 记一行)。

| 注入比例 | 注入槽位 | 保留槽位 | 槽位检出率 | 响应拒绝率 | 误拒率 |
|---|---|---|---|---|---|
| 1% | 1 | 29/30 | 1.000 | 1.000 | 0.0000 |
| 5% | 2 | 28/30 | 1.000 | 1.000 | 0.0000 |
| 10% | 3 | 27/30 | 1.000 | 1.000 | 0.0000 |
| 20% | 6 | 24/30 | 1.000 | 1.000 | 0.0000 |

四个规模数值逐位相同:保留槽位严格等于 `30 - round(30 × ratio)`,
说明检出只依赖注入槽位本身,与语料规模无关。各档拒绝原因与正式表一致
(a/c2/c3→`merkle:mismatch`,b→`status:deleted`,c1/f→`decrypt:PermissionError`,
e→`merkle:stale-root`)。

```bash
python tools/aggregate_e3_sweep.py   # 重跑汇总
```
