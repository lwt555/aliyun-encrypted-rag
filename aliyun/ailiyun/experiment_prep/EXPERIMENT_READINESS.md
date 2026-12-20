# 实验就绪度评估(E1–E6)

> 对照 `experiment-requirements.md` 逐项盘点当前仓库实现。
> 图例:✅ 已有 / ⚠️ 部分有 / ❌ 缺失

---

## E1 动态更新代价(P0)—— ❌ 未就绪

### 要求
4 类操作(插入/内容修改/策略变更/删除)× 批量(1/100/1000)× 规模(60k/120k/180k);分阶段计时(DO 准备 / AA 签名 / 原子提交);Delta 占比 0/1/5/10% 对检索延迟与 Recall@30 的影响;consolidation vs 全量重建;更新后正确性抽查。

### 已有
| 能力 | 位置 | 说明 |
|---|---|---|
| 增量添加 | `encrypt_rag/encrypted_retrieval/vector_cluster.py:554` `add_incremental_data` | **`vstack` 后重建整棵树**,O(N) 全量重建,不是论文所说的增量合并 |
| 块加密 | `encrypted_retrieval/encryption.py` | AES-GCM 向量/内容加密,返回 (ciphertext, tag) |
| 访问策略封装 | `encrypted_retrieval/encryption.py` `encrypt_contents(access_policy=...)` | CP-ABE |
| 向量库插入 | `encrypted_retrieval/vector_db_milvus_lite.py` | 单条/批量 insert |
| 区块链交易 | `blockchain_audit/consortium_blockchain.py` | 有 tx version 字段,但不是记录版本 |

### 缺失(全部为 P0 阻塞)
- [ ] 记录级版本号(`version+1`)、更新/删除(tombstone)语义
- [ ] Main 索引 + Delta 索引双结构,以及检索时的合并与版本过滤
- [ ] 策略变更时"新记录密钥重加密 + ABE 重新封装"
- [ ] 受影响簇代表向量(centroid)重加密
- [ ] consolidation(Delta 合并)流程与耗时统计
- [ ] AA 校验 + 签名(当前只有 `verify-policy`,无更新记录签名)
- [ ] 批量 1/100/1000 的更新驱动脚本
- [ ] DO / AA / 提交 三段计时埋点
- [ ] 更新后正确性抽查脚本(命中新版本、删除不出现)

### 风险
论文主张"更新增量完成、无需全量重建、更新记录合并前可检索"——当前实现**反证**了这一点。E1 必须先做设计评审与实现,否则 E3 的 a/b/d/f 无法构造。

---

## E2 可验证性开销分解(P0)—— ⚠️ 组件有,测量链路缺

### 要求
12k/60k/180k × 500 查询;客户端各阶段 ms(能力获取、簇分数解密与选择 + 交互轮数、state proof 验证、ABE 解封装、MAC 验证、AES 解密、重排、审计回执);云端(HE 评分、候选解析、proof 组装、padding);上下行 KB;关闭验证的对照组。

### 已有
| 能力 | 位置 |
|---|---|
| HE 评分 | `secure_retriever._coarse_search_he` |
| MAC 校验 | `AESEncryptionManager.decrypt_vector`(AES-GCM 自带 tag 认证) |
| ABE 解封装 | `encryption.py` `decrypt_contents` |
| Merkle 完整性验证 | `blockchain_audit/integrity_verifier.py` `verify_retrieval_results`;`app.py:1963` 每次检索调用 |
| 访问策略校验/令牌 | `app.py` `/api/access/verify-policy`、`/issue-token` |
| 审计指标 | `blockchain_audit/audit_metrics.py` |

### 缺失
- [ ] 分阶段计时埋点(目前只有 `RetrievalMetrics.total_time` 与粗筛/重排两段)
- [ ] 交互轮数统计
- [ ] 上行/下行字节统计
- [ ] "关闭验证"开关(跳过 proof + MAC)与对照组
- [ ] 候选解析中的 Main/Delta + 版本过滤(依赖 E1)
- [ ] padding 机制(响应定长化)
- [ ] 500 查询 × 3 规模 × 5 次的批量运行与聚合脚本

### 风险
`integrity_verifier._merkle_anchors` 是**进程内字典**,重启丢失,也没有 epoch 概念;E2 的可重复性依赖先把它持久化/版本化。

---

## E3 恶意存储注入(P0)—— ✅ a-f 已就绪(响应层)

### 要求
6 类攻击(a 过期版本 / b 已删记录 / c 篡改密文 / d 回放旧快照 / e 混合快照 / f 越权记录),每类 1000 查询、每响应随机替换 10% 槽位;拒绝率(期望 100%)、误拒率(期望 0%)、Recall@30 下降;SRAG/PaRAG 同类注入接受率对照。

### 已有
- `verifyMerkle` / `LazyMerkleAnchor`(可选 `leaf_fn`)可识别 c/e 与版本篡改:`integrity_verifier.py`
- 记录叶子 = `SHA256(chunk_id|version|status|content)`,版本/状态受 Merkle 认证
- ECDSA state proof(签名覆盖 `root:epoch`):`consortium_blockchain.py`
- 策略校验可拦截 f(越权):`app.py` `/api/access/verify-policy`
- 审计/存证:区块链模块

### 缺失
- [x] VDB 响应注入 harness(`tools/run_e3_injection_attacks.py`,覆盖 a-f)
- [x] a/b 的版本回退与 tombstone 场景(记录叶子纳入 version/status)
- [x] d/e 的 epoch 隔离(旧 epoch state proof / 旧 epoch Merkle proof)
- [x] 拒绝率 / 误拒率统计(4 规模 × 1000 查询)
- [x] Merkle 负对照(`--no-merkle`)
- [ ] Recall@30 下降(需 E2 真实检索,GPU)
- [ ] SRAG / PaRAG 对照实现(**仓库中没有**)

**已出结果**:3k/60k/120k/180k × 1000 查询 × 30 槽位,
a/b/c1/c2/c3/e/f1/f2 槽位检出率与响应拒绝率均 1.000,误拒率 0.0000;
d 为快照级攻击(30/30 槽位作废,`kept=0`),拒绝率 1.000。
汇总:`results/E3/E3_all_attacks_all_scales.csv`。
负对照(`--no-merkle`,3k × 20 查询):a/c2/c3/e 检出率降为 0,b/d/c1/f 保持 1.0,
证明数值来自实际 Merkle/ABE 计算;见 `results/E3/E3_negctl_merkle_off.csv`。
响应为响应层构造,非真实检索 top-30。

---

## E4 成员推断(RQ5,P0)—— ✅ 主体已有,需补消融与成文

### 要求
书面回答 5 项;有效性对照(No protection AUC 明显 >0.5);机制消融(去 padding、去固定 N);强攻击者(簇 ID + 记录 ID,10%/50% 已知明文);同时报告 Accuracy 与 AUC。

### 已有
| 资产 | 位置 | 说明 |
|---|---|---|
| 四信道 MIA 全链路 | `mia_experiment/mia_side_channel_auc.py`、`mia_5scale_pipeline.py` | 18k–300k,受控配对,no-protection vs defended,打乱标签对照 |
| 索引缓存 | `mia_experiment/idx_{18,21,24,27,30,60,120,180,240,300}k.joblib` | 可复用 |
| ACC + AUC | `mia_5scale_acc.py`、`mia_final_eval.py` | 5 折 × 25 重复,seed=20261008 |
| 聚类探针/强攻击者 | `mia_cluster_probe.py` | PROBE_FRAC 0.1/0.25/0.4/1.0(部分满足 10%/50%) |
| 时间/响应攻击 | `encrypt_rag/tools/timing_side_channel_attack.py`、`response_membership_attack.py`、`enhanced_response_attack.py` | 含 `enable_timing_defense=False` 基线 |
| 防御 | `encrypt_rag/tools/response_defense.py` | 固定响应大小、邻近簇注入、温度平滑、副本轮换 |

### 缺失
- [ ] padding 开关(E4 消融"去掉 padding")——padding 在产品检索里尚未发现
- [ ] 固定簇预算 N 开关
- [ ] 10%/50% 已知明文的正式结果表(现为 0.1/0.25/0.4/1.0)
- [ ] 书面回答 1–5(成员定义、特征清单、辅助知识、训练/测试划分、No protection 含义)
- [ ] 与论文 Fig.6 的配置对齐说明

---

## E5 现有数据核对(P0)—— ⚠️ 待成文

| 编号 | 核对项 | 线索位置 | 状态 |
|---|---|---|---|
| 1 | Table VIII 与 VII 的 NDCG/Recall/MAP 错位 | 论文表格 / 原始日志 | 待核对 |
| 2 | VP-RAG 优于 Local-RAG(MSMARCO 98.10 vs 66.00)的原因与配置 | 需 Local-RAG 配置记录 | 缺记录 |
| 3 | Complete MAP 高于 No Encryption 是否在标准差内 | 需消融原始多次运行 | 缺 std |
| 4 | RQ1 语料规模(全量 vs 子集) | 需 RQ1 运行日志 | 待核对 |
| 5 | 消融 5.46s vs Table IX 12k 2.03s 的规模 | 需消融配置 | 待核对 |
| 6 | N/m/b/D 与 top k coarse/max cluster size/branching/depth 的映射;Fig.4 注记 | 代码默认值不一致(见下) | 待核对 |
| 7 | CSL 指标定义、消融 Baseline 定义 | 文档 | 待补 |
| 8 | 生成质量五维评测方法 | `tools/ai_evaluation.py` | 待补说明 |

### 代码默认值不一致(第 6 项的实证)
- `VectorClusterManager.__init__`:`max_cluster_size=100, tree_depth=3, branching_factor=5`
- `run_qrels_included_test.py`:`max_cluster_size=5000, tree_depth=4, branching_factor=5`
- `run_hyperparam_experiment.py`:参数网格中另有多组
→ 必须明确论文 Table/Fig 使用的是哪一组。

---

## E6 生成质量对照(P2)—— ⚠️ 工具已有,对照缺

### 已有
- `encrypt_rag/tools/ai_evaluation.py`:OpenAI / Qwen / GLM / ERNIE / Ollama / Mock 五维评测
- `app.py` `/api/rag/generate`

### 缺失
- [ ] Local-RAG 与最强基线在同一生成模型、同一评测协议下的五维结果
- [ ] 样本数、评分标准(人工/LLM 评审)、置信区间
- [ ] 若不做的备选:从摘要中删除 "without sacrificing generation quality" 的比较性表述

---

## 跨实验的工程缺口

1. **统一配置**:目前参数散落在各脚本顶部常量,无中央配置;建议全部改读 `run_config.yaml`。
2. **统一产物**:`test_reports/`、`mia_experiment/` 命名与目录不统一,缺 `run_manifest.json`(记录 seed、配置、代码版本、耗时、硬件)。
3. **可重复性**:检索脚本无 seed、单次运行;TenSEAL 密钥生成带随机性(需记录,但不影响正确性)。
4. **指标口径**:现有评估是 Recall@200 / NDCG@50,要求是 k=30;需同时输出 Recall@30/Precision@30/NDCG@30/MAP@30。
5. **规模适配**:E1/E2 需 60k/120k/180k,而现有评估脚本固定 `datasets_2/nq`(≤30k);需加 `--scale/--data-root`。
