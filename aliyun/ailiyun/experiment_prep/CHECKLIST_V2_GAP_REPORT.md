# 实验执行清单 v2 · 缺口核对报告（截至 2026-12-18）

> 依据：`实验执行清单.md`（v2，2026-12-15）与 `experiment_prep/` 现有产物、`encrypt_rag/` 代码。
> 本报告只做核对与已有数据的整理，不包含新跑实验。
> 明细追踪表：`CHECKLIST_V2_TODO.csv`。

---

## 一、开跑前 6 项（P1–P6）的答案与现状

### P1 代码版本【必测】

- git HEAD：`2b1dca8`（"初始化项目：阿里云加密RAG知识库系统"），仓库只有这一个提交；工作区存在大量未提交的修改/删除。
- 现有 E1/E2/E3/E6 脚本的默认参数（来自代码与 run_manifest）：
  `seed=20261008, top_k=30, coarse_n=5, max_cluster_size=5000, tree_depth=4, branching_factor=5, batch=16`。
- 与清单 Table 5 对照：分支因子 5、N=5、top-k=30 对得上；**未找到 m=20 / 2Nm ≤ B 的"修树"实现**
  （全仓库 grep `leaf_size / min_leaf / max_leaf` 无结果，`max_cluster_size` 仍是 5000）。
- 结论：需要先固定代码基线，并确认论文表中哪些数据来自修树前版本。

### P2 子集与随机种子【必测】

- 数据集：NQ。
- 规模目录分两段：
  - `datasets_2/nq/`：3k–30k（严格嵌套：3k ⊂ 6k ⊂ … ⊂ 30k，已逐对验证）
  - `nq/`：60k–300k（严格嵌套：60k ⊂ 120k ⊂ … ⊂ 300k，已逐对验证）
  - **30k 不是 60k 的子集**：两段来自不同抽样。
- 随机种子：E1/E2/E3/E6 默认 `seed=20261008`；E4 的 meta 中也是 `seed=20261008`。
- 抽样子集脚本在仓库中未找到（只有数据文件）。

### P3 每个基准的查询数与 E[1/R]【必测】

由本地 qrels 直接计算：

| 基准 | qrels 文件 | n | E[1/R] | 判据①上限 100·(1−E[1/R]) | 清单参考值 |
|---|---|---:|---:|---:|---:|
| NQ | `nq/qrels/test.tsv` | 3,452 | 0.8996 | **10.04 点** | 17.8 点（**差 7.76 点**） |
| MS MARCO | `datasets/msmarco/qrels/dev.tsv` | 6,980 | 0.9706 | **2.94 点** | 2.94 点（一致） |
| HotpotQA | `datasets/hotpotqa/qrels/test.tsv` | 7,405 | 0.5000 | **50.00 点** | 50 点（一致） |

NQ 与清单差 7.76 点，按清单要求需反馈论文侧核对 qrels 口径。

### P4 评测工具【必测】

- 仓库内自写实现：`encrypt_rag/tools/run_qrels_included_test.py::compute_metrics`（L195 起）。
- MAP 分母 = `len(relevant)`，即**全部相关段落数**（不是 min(R,k)），符合清单要求。
- 同函数计算 top-k 截断的 Recall / Precision / F1 / NDCG / MAP。

### P5 延迟测量规程【必测】

现有实验的查询数与重复：

| 实验 | 查询数 | 重复/取样 |
|---|---:|---|
| E1 12k / 60k / 120k | 14 / 78 / 159 | 单次 |
| E2（500 查询/规模） | 500 | repeats=1 |
| E3 响应层 | 1000/攻击/规模 | 10% 注入 |
| E3 表 B | 14 / 47 / 78 / 159 / 252 / 347 / 440 | 按规模 |
| E4 | 5 折 × 25 重复 | — |
| E6 | 50 | — |

- 脚本与 manifest 中**未见预热（warmup）参数或记录**；多数表格未报 std。
- 已从各实验的 per-query CSV 恢复部分 mean/std，见 `latency_mean_std_recovered.csv`（20 行：E1 delta_effect、E1 consolidation_queries、E3 clean wall_ms）。其中存在离群值（如 120k delta=500 的 std≈389 s、300k clean 的 std≈536 s），使用前需剔除/单列。

### P6 数值格式

百分比 2 位小数；秒 2–3 位有效；毫秒 1 位小数；KB/MB 注明换算。导出时统一即可。

---

## 二、现有实测与清单"预期"的冲突（需论文侧确认以哪套为准）

| 项 | 清单预期 | 我们实测 | 来源 |
|---|---|---|---|
| F1 Total 12k / 60k / 180k | 2030 / 3100 / 4010 ms | E2 13761 / 11512 / 11127 ms | E2 summary |
| F1 CKKS 簇打分 12k / 60k / 180k | 1926 / 2982 / 3886 ms | E2 he_score 72.3 / 275 / 2501 ms | E2 summary |
| F1 CE 重排 | 42 ms | E2 client.rerank 13336 / 10965 / 8190 ms | E2 summary |
| H3 60k Delta 0 / 600 / 6000 | 3.10 / 4.1–4.4 / 5.2–5.6 s | 32.54 / 65.44 / 288.07 s | E1-2 无上限重跑 |
| H4 Full Build 120k | 84.7 s | 249.91 s | E1-4 |
| H1 写路径 12k/60k/120k b=1 | 45–75 / 195–210 / 285–300 ms | 48.33–71.08 / 199.23–208.10 / 288.85–296.61 ms | 与预期一致 |
| H4 Merge 12k/60k/120k | 0.09–0.10 / 0.4–0.45 / 0.9–1.0 s | 0.093 / 0.416 / 0.924 s | 与预期一致 |
| H5 合并前后召回差 | 0–0.5 点 | 0 | 与预期一致 |
| J1 w/o Merkle (b) 已删除记录 | 预期检出 0 | E3 实测 1.000 | E3_negctl 60k |
| J1 w/o Merkle (c) 篡改类 | 预期检出 1 | c1=1，c2=0，c3=0 | E3_negctl 60k |
| K4 50% 已知明文 | 0.926 / 0.756 / 0.632 | 0.926 / 0.756 / 0.632 | 与预期一致 |
| K1 VP-RAG 单通道逐规模 AUC | 预期 ∈ [0.42, 0.58] | 实测 timing 0.316–0.545、cache 0.430–0.522、cluster 0.182–0.316、response 0.336–0.537、combined 0.239–0.537 | E4 per_scale |

### 实现差异补充

- **CP-ABE**：`access_policy/attribute_based_encryption.py` 是自实现的 AES-256-GCM + HKDF-SHA256 + XOR 秘密共享，不是配对密码学 CP-ABE。
  清单 G1 的预期值（ABE.Enc 1.2–14.2 ms、ABE.Dec 1.5–18.1 ms、Batch 8 线程 19–240 ms）可能来自另一套实现；
  在确认之前直接用本仓库代码跑 G1 会和预期差很多。
- **HE 上下文**：`he_manager.py` 默认 `poly_modulus_degree=8192`、`coeff_mod_bit_sizes=[60,40,40,60]`，与 Table 5 一致。
- **reranker / 阶段命名**：E2 的 7 个阶段（`client.rerank` 等）与 F1 的 8 阶段不是同一套埋点，数值也不在一个量级，需要先确认论文 Table 9/10 对应哪份实现。

### 新增发现：E4 逐规模 AUC_eff / Adv（已重算）

已生成 `experiment_prep/E4_per_scale_auc_eff.csv`（150 行，含完整防护 / 去 padding / 去固定 N 三种配置）。
完整防护（full）下：

| 通道 | 无防护 AUC 范围 | 有防护 AUC 范围 | 有防护 AUC_eff 最大值 |
|---|---|---|---|
| Timing | 0.710–0.830 | 0.316–0.545 | 0.684 |
| Cache | 0.746–0.841 | 0.430–0.522 | 0.570 |
| Cluster | 0.233–0.571 | 0.182–0.316 | 0.818 |
| Response | 0.644–0.802 | 0.336–0.537 | 0.664 |
| Combined | 0.834–0.931 | 0.239–0.537 | 0.761 |

说明：池化后的 defended AUC 是 0.450，但逐规模看有多个点低于 0.5 或越出清单预期的 [0.42,0.58]；AUC_eff 最大到 0.818。
另外原 JSON 只有每规模聚合 AUC，**没有逐折原始 AUC 矩阵**，K1 要求的逐折记录需要补日志重跑。

---

## 三、已有产物汇总（本次新增）

| 文件 | 内容 |
|---|---|
| `experiment_prep/CHECKLIST_V2_GAP_REPORT.md` | 本报告 |
| `experiment_prep/CHECKLIST_V2_TODO.csv` | 清单逐项状态/缺口/下一步/阻塞（P、A–K、N） |
| `experiment_prep/E4_per_scale_auc_eff.csv` | E4 逐规模 × 通道 × 变体 AUC / AUC_eff / Adv |
| `experiment_prep/latency_mean_std_recovered.csv` | 从 per-query 恢复的 mean/std（E1 delta、E1 consolidation、E3 clean） |

---

## 四、缺口分类（对应 CHECKLIST_V2_TODO.csv）

### A. 已有数据可直接复用（只需整理/对齐）
- **H1 / H4 / H5**：E1 已覆盖 12k/60k/120k 的主体数据；缺 180k、3 次重复、三方分解、Tree re-clustering 计时、H2 100 查询、H3 的 200/1000 两档。
- **K1 / K3 / K4**：E4 已有四通道×五规模、消融（部分）、强攻击者数据；缺逐折原始 AUC、K2 置换分布、K3 全通道四变体、K4 10% 排查与 CI。
- **J1 / J3**：E3 已有 a–f、Merkle 负对照、比例扫描、表 B；需与清单 (b)/(c) 分歧核对，补 200 槽口径。

### B. 查代码即可回答（不需要跑）
- C4（CSL 密文表示）、C5（CKKS 打分内核参数）、E4（CRHM 失败记录）、P1（修树/基线）、P2（子集生成脚本）。

### C. 需要新跑、成本从低到高
1. **G1** ABE 属性数扫描（量小）
2. **I1–I3** 存储统计（统计脚本）
3. **H2/H3/H4 补齐**、**K2/K3/K4 补齐**、**J3 200 槽**
4. **F1–F5 / E1–E4** 按清单口径重测（先解决冲突）
5. **C1–C3、D1–D3、B1–B3**（B2/B3 可在 E6 基础上扩样本）
6. **A1–A3**（需 SecureRAG / PaRAG / CRHM / Local-RAG 基线实现）

### D. 阻塞
- **A1/A2/A3、J2、K5**：仓库中无 SecureRAG / PaRAG / CRHM / Local-RAG 的实现。
- **180k 相关（H1/H4/H5）**：此前用户授权跳过。
- **N1–N12**：作者信息、PDF 原文、模型版本、Mermaid/图等外部材料。
