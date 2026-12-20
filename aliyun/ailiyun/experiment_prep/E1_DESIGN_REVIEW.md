# E1 动态更新代价 · 技术方案评审稿

> 对应 `experiment-requirements.md` E1(P0)
> 状态:待拍板(第 9 节 5 项决定后即可开工)
> 依据:现有代码实地核对,不含未提交分支内容

---

## 1. 结论先行

E1 不能靠改参数完成,必须新增一层**记录级版本/操作日志**。现有 `add_incremental_data`
是 `vstack` 后**重建整棵树**,若直接拿它跑实验,会得到与论文主张相反的数据
(更新开销随 N 线性增长,不存在"无需全量重建")。

建议做成 **Main 索引 + Delta 索引 + 记录版本表** 的三件套:
写入只改 Delta 与版本表(小),检索时把 Delta 候选并入并按版本过滤,
consolidation 时只重建受影响簇的中心点。这样 E1 的"更新增量完成"才成立,
E2 的版本过滤、E3 的 a/b/d/e 攻击也有可注入的语义。

---

## 2. 需求 → 设计要素映射

| 要求 | 设计要素 |
|---|---|
| 4 类操作:插入 / 内容修改 / 策略变更 / 删除 | 统一为一条 `record_op` 日志(insert/update_content/update_policy/delete),每条带 `version` |
| 批量 1/100/1000 | 同一提交内批量写入,计时按批 |
| 分阶段计时:DO 准备 / AA 签名 / 原子提交 | 三个显式计时点,写入 `run_manifest.json` |
| Delta 占比 0/1/5/10% | Delta 索引条目数 / Main 条目数,实验参数 `--delta-ratio` |
| consolidation vs 全量重建 | 两个入口:增量合并(只重建受影响簇)与 `rebuild_all()`(现有路径) |
| 更新后正确性抽查 | 断言:新版本命中、旧版本不出现、删除项 0 命中、越权策略拒绝 |

---

## 3. 现状证据(为什么不能直接用)

| 能力 | 位置 | 问题 |
|---|---|---|
| 增量添加 | `encrypted_retrieval/vector_cluster.py:558` `add_incremental_data` | `np.vstack` 后 `build_tree` 全量重建,O(N) |
| 向量库 | `encrypted_retrieval/vector_db_milvus_lite.py` | 只有 `insert_data` / `insert_data_return_ids`,**无 update/delete** |
| 记录版本 | 无 | 区块链 `Transaction.version` 是交易版本,不是记录版本 |
| epoch / 状态根 | 无 | `integrity_verifier._merkle_anchors` 是**进程内 dict**,重启即丢,没有 epoch |
| 签名 | `blockchain_audit/consortium_blockchain.py:48` `ECDSA`(secp256k1) | 可直接复用为 AA 签名,但当前没签更新记录 |
| 策略 | `encryption.py` CP-ABE `encrypt_contents(access_policy=...)` | 策略变更时没有"重加密 + 重新封装"流程 |

---

## 4. 数据模型(最小可用)

### 4.1 记录表 `record_state`(内存 + 可序列化)

```python
{
  "record_id": "doc123#chunk0",   # 稳定 ID,更新不变
  "version": 7,                    # 每次内容/策略变更 +1
  "epoch": 3,                      # consolidation 轮次
  "status": "active" | "deleted",  # tombstone
  "content_ref": "...",            # ABE 密文引用
  "vector_ref": "...",             # AES-GCM 向量密文引用
  "policy_id": "policy_A",         # 当前访问策略
  "content_hash": "sha256:...",    # 进入状态根
  "updated_at": 1765...,
  "signature": ("r","s"),          # AA 对 (record_id,version,content_hash,epoch) 的签名
}
```

### 4.2 索引分层

- **Main 索引**:现有分层聚类树,只由 consolidation 修改。
- **Delta 索引**:平铺列表(暴力点积即可),存 `record_id → 密文向量`;每次写入追加。
- **版本表**:`record_id → version/status/epoch`,检索后过滤用。

检索流程:`HE 粗筛 Main 簇` → `Main 候选 ∪ Delta 全部候选` → 按版本表去重
(同 record_id 取最大 version)并剔除 `deleted` → 客户端重排。

### 4.3 一致性对象

- `state_root = Merkle( sorted(record_id, version, content_hash, status) )`
- 每次提交产生 `epoch` 递增 + `state_root`,并用 AA 私钥签名。
- 锚点持久化到 `blockchain_audit/chain_persistence.py`(现有持久化路径),不再只放内存。

---

## 5. 写路径与计时点

一次操作(单条或批量):

1. **DO 准备**(计时 `do_prepare_s`)
   - 内容:ABE 重新加密(策略变更时)或复用
   - 向量:AES-GCM 加密;更新时重新 embedding
   - 生成 `record_op` 草稿
2. **AA 校验 + 签名**(计时 `aa_sign_s`)
   - 校验 DO 是否有权写该 asset / policy
   - ECDSA 签 `(record_id, version, content_hash, epoch)`
3. **原子提交**(计时 `commit_s`)
   - 追加 Delta、更新版本表、写交易到联盟链
   - 计算新 `state_root`、`epoch+1`、持久化锚点
   - 任一步失败则整批回滚(先写 journal 再提交)

删除 = 写入 `status=deleted, version+1` 的 tombstone,不物理删除;
检索过滤、consolidation 时物理清理。

策略变更 = `version+1` + 新 `policy_id` + 内容用新策略重新 ABE 封装;
若该记录所在簇的中心点受影响,进入"待重加密中心点"队列。

---

## 6. 读路径的代价与 Recall 影响

- Delta 占比 r 时,粗筛后的候选数变为 `|Main_candidates| + r·N`。
- 客户端重排量增加 `r·N`,这是 E1"Delta 占比对检索延迟/Recall@30 的影响"的直接来源。
- 过滤规则:同 `record_id` 只保留最大 `version`;`deleted` 不返回。
- consolidation:把 Delta 并入 Main,重建受影响簇(只对包含变更记录的簇做 KMeans),
  记录 `consolidation_s` 与重建簇数。

---

## 7. 代码落点(建议改动清单)

| 文件 | 改动 |
|---|---|
| 新增 `encrypted_retrieval/record_store.py` | `record_state`、版本表、Delta 索引、state root |
| 新增 `encrypted_retrieval/update_engine.py` | 四类操作的写路径 + 三段计时 + journal 回滚 |
| `vector_cluster.py` | `add_incremental_data` 保留为"全量重建"对照;新增 `merge_delta()` / `rebuild_affected_clusters()` |
| `vector_db_milvus_lite.py` | 增加 `update_record` / `delete_record`(逻辑删除) |
| `secure_retriever.py` | 检索合并 Delta、版本过滤、tombstone 过滤(注入开关,便于 E2 对照组) |
| `blockchain_audit/integrity_verifier.py` | 锚点持久化 + epoch;`verify_retrieval_results` 增加版本/epoch 校验 |
| `blockchain_audit/consortium_blockchain.py` | 复用 `ECDSA` 签更新记录与 state root |
| 新增 `tools/run_e1_update_experiment.py` | 批量 1/100/1000、delta 0/1/5/10%、consolidation 对照、正确性抽查 |
| `run_config.yaml` | 补 E1 的 `scales/operations/batch_sizes/delta_ratios` 实际值 |

工作量粗估:核心(record_store + update_engine + 读路径过滤)约 3–4 个工作日,
实验脚本与校验 1–2 天,consolidation 与中心点重加密再 2 天。

---

## 8. 实验产物(与 run_config 对齐)

`experiment_prep/results/E1/{scale}/{variant}/{run_id}/`

- `per_op.csv`:每条操作 op/record_id/批量/version/do_prepare_s/aa_sign_s/commit_s/total_s
- `delta_effect.csv`:delta_ratio × 查询 × retrieval_latency_ms / recall@30
- `consolidation.csv`:重建簇数、耗时、重建前后 Recall@30
- `correctness.json`:新版本命中、旧版本 0 命中、删除 0 命中、越权拒绝率
- `run_manifest.json`:seed、配置哈希、git commit、GPU、epoch 起始值

---

## 9. 已拍板的 5 项(2026-12-07 确认,冻结)

| # | 决定 | 状态 |
|---|---|---|
| 1 | 记录粒度:**chunk 级**(`record_id` 沿用 chunk_id) | ✅ 确认 |
| 2 | AA 签名:**复用现有 ECDSA**(secp256k1) | ✅ 确认 |
| 3 | state proof:**客户端验 + 链上存 root** | ✅ 确认 |
| 4 | consolidation:**手动 + 阈值**(默认 Delta 占比 >10%) | ✅ 确认 |
| 5 | 策略变更:**仅该记录 + 簇中心点**重加密 | ✅ 确认 |

> 另外两项属于论文口径,不阻塞开发但会影响表格:
> 论文 Table IV 硬件是旧机(i5-8300H)还是新机(RTX 4060);
> E4 的"成员"是否定义为"文档在知识库中"。

---

## 10. 验收标准

- 插入/更新/删除后,正确性抽查 100% 通过(第 8 节 `correctness.json`)。
- 批量从 1 → 1000,单条摊销成本下降(体现批量提交收益)。
- Delta 占比 0 → 10%,检索延迟单调上升、Recall@30 下降在可解释范围内。
- consolidation 后,检索延迟回落,Recall@30 恢复到增量前水平(±1%)。
- `add_incremental_data`(全量重建)作为对照曲线,在图上明确对比。

---

## 11. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| Delta 过大导致候选爆炸 | 延迟曲线失真 | consolidation 阈值 + 实验显式控制 |
| 中心点重加密遗漏 | Recall 下降 | 变更记录→簇映射 + 抽查断言 |
| 进程内锚点丢失 | 不可复现 | 先做持久化,再跑 E2/E3 |
| 签名/哈希字段变更破坏旧数据 | 兼容性 | 新字段可空,旧数据按 version=1 处理 |
