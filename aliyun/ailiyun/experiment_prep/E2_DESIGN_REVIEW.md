# E2 可验证性开销分解 · 技术方案评审稿

> 对应 `experiment-requirements.md` E2(P0)
> 状态:第 8 节 6 项已拍板,实验脚本已实现并冒烟通过;正式运行中
> 依赖:E1 的 record_store / state proof(已实现并于 3k 冒烟通过)

---

## 1. 结论先行

E2 不需要新协议,需要**把已有密码学调用拆成可计时的阶段**,并补三样测量设施:

1. 分阶段计时:`RetrievalMetrics` 目前只有 total / coarse / rerank;
2. 上下行字节与交互轮数:网络层当前没有埋点;
3. "关闭验证"对照组:跳过 state proof + Merkle + MAC 后重跑同一条路径。

E1 的 `RecordStore.sign_state / verify_state` 已提供 epoch + ECDSA 状态根,
可直接作为 E2 的 state proof 对象;`integrity_verifier.verifyMerkle` 提供结果级证明。
padding 目前不存在,建议做成**按桶补齐**而不是"补到全数据集最大值",否则 180k 的响应会失真。

---

## 2. 要求 → 测量点映射

| 要求 | 现有调用点 | 需要新增的计时 |
|---|---|---|
| 能力获取 | `he.get_public_context()`、ABE 用户密钥 | `capability_fetch_ms` |
| 簇分数解密与选择 | `_coarse_search_he`(HE 打分 + 批量解密 + top-N) | `he_score_ms`(云)/`score_decrypt_ms`/`cluster_select_ms`(端) |
| 交互轮数 | 单次 `retrieve` 同步返回 | `interaction_rounds`(默认 1) |
| state proof 验证 | `RecordStore.verify_state`(E1) | `state_proof_verify_ms` |
| 结果级 Merkle | `verify_retrieval_results` | `merkle_verify_ms` |
| ABE 解封装 | `decrypt_contents` | `abe_decaps_ms` |
| MAC 验证 + AES 解密 | `AESEncryptionManager.decrypt_vector`(GCM 一体) | `mac_aes_ms`(合并) |
| 客户端重排 | `ClientSideReranker` | `rerank_ms` |
| 审计回执 | `blockchain_audit/audit_metrics.py` | `audit_receipt_ms` |
| 云端候选解析 | `_get_cluster_data` | `candidate_parse_ms` |
| 云端 proof 组装 | 无(锚点由 E1 state root 生成) | `proof_assemble_ms` |
| padding | 无 | `padding_ms` + `padding_bytes` |
| 上下行 KB | 无 | `uplink_bytes` / `downlink_bytes` |

> MAC 与 AES 合并报告的原因:`cryptography` 的 `AESGCM.decrypt()` 是解密+认证一体,
> 拆开需要改成 GCM 底层 `Cipher` 并在 `finalize()` 前计时,风险大于收益。
> 论文表中写 "AES-GCM 解密(含 MAC 校验)" 即可。

---

## 3. 计时实现方式

### 3.1 扩展现有 dataclass(不破坏旧字段)

```python
@dataclass
class RetrievalMetrics:
    # 旧字段保留
    coarse_search_time: float = 0.0
    client_rerank_time: float = 0.0
    total_time: float = 0.0
    ...
    # E2 新增
    client_phases_ms: Dict[str, float] = field(default_factory=dict)
    cloud_phases_ms: Dict[str, float] = field(default_factory=dict)
    interaction_rounds: int = 1
    uplink_bytes: int = 0
    downlink_bytes: int = 0
    padding_bytes: int = 0
```

计时统一用 `time.perf_counter()`,每个阶段只包住**该阶段的那几行**,
避免把日志、缓存查找算进去。实验脚本关闭检索缓存(`cache_size=0`)。

### 3.2 埋点位置(代码落点)

| 文件 | 改动 |
|---|---|
| `secure_retriever.py` | `retrieve` 内按阶段记录;粗筛内部拆 HE 打分与分数解密;候选解析拆 ABE/重排;新增开关 `verify_state/proof/merkle/mac` |
| `record_store.py` | 已提供 `verify_state`;新增 `state_proof_bytes()` 返回 (root, epoch, signature) 的序列化长度 |
| `integrity_verifier.py` | `_merkle_anchors` 持久化到 JSON(按 asset_id + epoch),重载可验 |
| `AESEncryptionManager` | 无需改;计时包在调用外 |
| 新增 `tools/run_e2_verification_overhead.py` | 三规模 × 500 查询 × 开关对照,输出 CSV/manifest |

---

## 4. 字节统计与 padding

### 4.1 上下行定义

- **上行**:查询向量 HE 密文 + 检索参数(`top_k`, `coarse_n`, flags)。
- **下行**:粗筛候选的簇内容密文 + Delta 候选密文 + state proof + 每条结果的 Merkle proof + 审计回执。
- 统计的是**序列化后字节**(实验内用 `len(bytes)`),不含 TCP/TLS 头。

### 4.2 padding 方案(建议)

- 响应按 `--padding-bucket`(默认 4 KB)向上取整;桶大小可配 `0/4096/8192/16384`。
- 只对**下行响应体**补齐,填充用随机字节,长度写在固定头部。
- 同时输出 `padding_bytes` 与 `downlink_bytes_raw`,论文给"原始/补齐"两列。
- 不采用"补到全数据集最大值":180k 下行会达到 MB 级,失去可比性。

---

## 5. 关闭验证对照组

| 开关 | 默认 | 关闭后跳过 |
|---|---|---|
| `verify_state` | True | state root + ECDSA 验签(E1) |
| `verify_merkle` | True | 每条结果 Merkle proof 校验 |
| `verify_mac` | True | AES-GCM MAC(与解密一起跳过) |
| `verify_abe` | True | 不跳过解封装;越权记录改为返回空串继续(用于隔离 ABE 成本) |

对照跑两组:`defensed`(全开)与 `verification_off`(前三项关闭,ABE/AES 解密保留)。
报告差值:总延迟、各阶段、上下行 KB;并同时给出 Recall@30 确认关闭验证不影响召回。

---

## 6. 实验矩阵与产物

```bash
python tools/run_e2_verification_overhead.py \
       --scales 12k,60k,180k --queries 500 --repeats 5 \
       --padding-buckets 0,4096 --verify-modes defensed,verification_off \
       --output-root ../experiment_prep/results/E2
```

产物(`E2/{scale}/{mode}/{run_id}/`):
- `phases.csv`:query_id × 阶段 ms(端/云分行)
- `bytes.csv`:uplink/downlink/padding bytes
- `summary.csv`:每个规模 × 模式 × padding 桶的 mean ± std
- `recall.csv`:同批查询的 Recall@30(证明对照组质量不受影响)
- `run_manifest.json`:seed、配置哈希、git commit、GPU、HE context 哈希

---

## 7. 现状风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 180k × 500 × 5 次运行量大 | 单轮数小时 | 先 12k 定口径,再 60k,180k 放最后;向量缓存复用 |
| 审计回执没有真实链上写 | `audit_receipt_ms` 可能近似 0 | 明确报告为"本地回执组装";真实链写另列 |
| Merkle 锚点进程内丢失 | 重启后无法复现 | 先做锚点持久化,再跑正式数据 |
| padding 改变延迟 | 与不补齐对照组不可直接比 | 两列都报,结论只对比同桶 |
| Delta 打分成本随记录数线性增长 | 60k/180k 延迟被 Delta 主导 | Delta 占比固定(0/1/5%),与 E1 口径一致 |

---

## 8. 待拍板(建议值)

| # | 问题 | 建议 |
|---|---|---|
| 1 | MAC 与 AES 解密是否合并报告 | **合并**,表中写 "AES-GCM 解密(含 MAC)" |
| 2 | 审计回执是否要求真实链上写 | **否**,报告本地回执组装耗时,链写另表 |
| 3 | padding 策略 | **4 KB 桶补齐**,另报原始字节 |
| 4 | 交互轮数定义 | **默认 1 轮**;若启用分批候选再按批计数 |
| 5 | 关闭验证的范围 | **state proof + Merkle + MAC** 三项;ABE/AES 解密保留 |
| 6 | 500 查询来源 | `nq/queries.json` 按 seed 采样,三规模共用同一批 query id |

---

## 9. 已落地实现(第 8 节 6 项决定)

### 9.1 代码与命令

| 文件 | 作用 |
|---|---|
| `encrypt_rag/encrypted_retrieval/secure_retriever.py` | `RetrievalMetrics` 新增 `phases_ms / interaction_rounds / uplink_bytes / downlink_bytes_raw / padding_bytes / num_candidates`;线性与层次粗筛、候选解析、Delta 打分、ABE 解封装、重排、padding 全部按阶段计时 |
| `encrypt_rag/blockchain_audit/integrity_verifier.py` | 新增 `LazyMerkleAnchor`:只保留各层哈希,按需生成 proof(180k 条不预生成全部证明);另修复奇数层"末节点自配对"导致部分证明永远验证失败的问题 |
| `encrypt_rag/tools/run_e2_verification_overhead.py` | E2 实验入口:共享查询、state proof、Merkle、MAC+AES、审计回执、按桶 padding、关闭验证对照 |

```bash
# 冒烟(3k,5 查询,两种模式 × 两种桶)
python tools/run_e2_verification_overhead.py --scales 3k --query-source full \
       --queries 5 --repeats 1 --verify-modes defensed,verification_off \
       --padding-buckets 0,4096 --experiment E2_smoke

# 正式(三规模共用 500 条 query id)
python tools/run_e2_verification_overhead.py --scales 12k,60k,180k \
       --query-source full --queries 500 --repeats 1 \
       --verify-modes defensed,verification_off \
       --padding-buckets 0,4096 --experiment E2
```

### 9.2 6 项决定对应的测量口径

| # | 决定 | 实现 |
|---|---|---|
| 1 | MAC 与 AES 解密合并 | `client.mac_aes`:对返回的每条结果做一次 AES-GCM 解密(自带 tag 校验),表中作为一个字段 |
| 2 | 审计回执只测本地组装 | `client.audit_receipt`:构造 `{query_hash,result_ids,state_root,epoch,proof_bytes}` 并 `json.dumps`,不做链上写 |
| 3 | 4 KB 桶补齐 | `padding_bytes = (-(结果密文+证明)) mod 4096`;`downlink_bytes_raw` 与 `downlink_bytes` 同时落盘;脚本对补齐本身计时 `cloud.padding` |
| 4 | 交互轮数 | `interaction_rounds` 固定 1(当前协议无分批候选) |
| 5 | 关闭验证范围 | `verification_off` 跳过 `client.state_proof / client.merkle_verify / client.mac_aes`;ABE 解封装与检索完全保留,证明仍随响应下发 |
| 6 | 共享查询 | `--query-source full`:从 `nq/queries.json` 按 seed 采样;三个规模使用同一批 query id |

**单次检索、多视角记账**:正式运行中每条查询只检索一次,`defensed / verification_off × pad0 / pad4096` 四行由同一次检索结果派生(脚本侧验证耗时单独测),避免重复跑 4 遍检索。`total_ms` 为所有阶段之和,`wall_ms` 为检索调用本身的墙钟。

### 9.3 冒烟结果(3k / 30k)

- 3k × 5 查询:state proof / Merkle / MAC 全部通过;下行 3.30 MB/查询(单簇 3000 条),4 KB 桶补齐 55 B;`client.rerank` 3.0–3.2 s,state proof 约 10 ms,Merkle 0.3–0.4 ms,MAC+AES 0.2 ms。
- 30k × 5 查询(scale 自带 qrels):Recall@30 = 0.80;Merkle 全通过;`client.rerank` 6.1–6.9 s,`cloud.he_score` 0.24–0.29 s,`client.score_decrypt` 15.7 ms,`client.abe_decaps` 60–115 ms,`cloud.candidate_parse` 64–122 ms,state proof 约 9 ms,Merkle 0.4 ms,MAC+AES 0.15 ms,下行 7.5–7.9 MB/查询。关闭验证只省下约 9–10 ms,相对重排可忽略。

### 9.4 数据口径提醒(重要)

`corpus_12k / 60k / 180k` 是全库的**随机子集**,不是前缀。按 `nq/qrels/test.tsv`(3452 条查询)统计,在子集语料中至少有一个 gold 文档的查询数分别为:

| 规模 | 有 gold 的查询数 / 3452 |
|---|---|
| 3k | 3 |
| 12k | 14 |
| 60k | 78 |
| 180k | 252 |

因此按第 6 项决定共用 500 条全库查询时,**12k 的绝对 Recall 基本为 0,不代表检索质量**。脚本已把 `gold_total / gold_present / has_gold` 落盘,并额外输出 `recall@30_on_present`(只在有 gold 的查询上平均)。E2 的可比结论应看:

1. 分阶段耗时与上下行字节随规模的变化;
2. 同一查询在 `defensed` 与 `verification_off` 下的结果完全一致(Recall 相同);
3. 关闭验证只影响 state proof / Merkle / MAC 三项耗时。

若论文需要"各规模可比的检索质量",应另跑 `--query-source scale`(每规模用自带 qrels,查询 id 不同),不能与本表的 Recall 混用。

### 9.5 产物

```
experiment_prep/results/E2/{scale}/{mode}/{run_id}_r{repeat}_pad{bucket}/
  per_query.csv    # 每查询分阶段 ms、上下行字节、gold 覆盖、三项验证结果
  summary.csv      # 该组合 mean ± std
experiment_prep/results/E2/{scale}/summary_{run_id}.csv
experiment_prep/results/E2/run_manifest_{run_id}.json
```
