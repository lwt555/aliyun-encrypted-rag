# 清单 v2 · 查代码类与低成本补齐结果（2026-12-18）

> 对应 `CHECKLIST_V2_TODO.csv` 中"查代码即可回答"与"低成本补齐"部分。
> 所有数值来自本仓库实测或已有产物；不包含 GPU 重跑。

---

## 1. 查代码类

### C4 CSL 密文表示

- 全仓库（`encrypt_rag/`、`mia_experiment/`）检索 `CSL` / `csl`：**代码里没有实现**，无法给出"由 CKKS 密文系数向量还是解密得分"的定义。
- 论文中 C4 要求的定义需要由论文侧提供；本仓库目前无法重算四个变体的 CSL。
- 已有文档 `E5_AUDIT.md` 第 7 项也记录了"CSL 定义缺失"。

### C5 CKKS 打分内核参数

| 项 | 值 | 来源 |
|---|---|---|
| CKKS poly_modulus_degree | 8192 | `he_manager.py` L20 |
| 模数链 | [60, 40, 40, 60] | `he_manager.py` L33 |
| 每密文 slot 数 | 4096（poly/2）；1024 维向量占 1024 slot | CKKS 规格 + `encrypt_vector` |
| 每向量密文数 | 1（1024 维 ≤ 4096 slot） | `he_manager.py` |
| 一次内积涉及密文 | 1 个查询密文 × 1 个中心点密文 | `secure_retriever.py` L266–286 |
| 是否批量打包 | 否：标准路径对每个中心点单独 `dot`；`BATCH_SIZE=16` 只是循环变量；`n_centroids ≥ 32` 走层次 Beam Search（beam_width=8） | `secure_retriever.py` L256–297 |
| 单次内积 ms | 12k 约 14.5 ms、60k 约 11.0 ms（E2 he_score ÷ 叶簇数；未单独插桩）；180k 走层次搜索，未拆单次 | 由 E2 均值推算 |
| 每查询内积次数 | 12k 5；60k 25（= 叶簇数）；180k 需按 Beam Search 实际次数统计（未插桩） | 同左 |
| E2 实测 he_score | 72.33 / 274.99 / 2500.90 ms（12k/60k/180k） | `E2_overhead_all_scales.csv` |
| 清单预期 | 24–30 ms/次 | 与本地实测量级不同，需对齐 |

### E4 CRHM 失败记录

- 仓库中**没有 CRHM 实现**（grep `crhm` 仅命中本报告与 DOC），无法给出其峰值内存/失败阶段/报错原文。
- 该项阻塞于基线代码，与 A1/A3/J2/K5 同因。

---

## 2. G1 属性数扫描（已跑，但实现不同）

脚本：`encrypt_rag/tools/run_g1_abe_attribute_scan.py`
结果：`experiment_prep/results/G_G1_abe_attr_scan.csv`

> 注意：本仓库的 CP-ABE 是 AES-256-GCM + HKDF-SHA256 + XOR 秘密共享，不是配对密码学 CP-ABE。
> 下列数值是**本仓库实现的实测值**，与清单预期值不在同一实现上，不能直接替换论文 Table 10(b)。

| 属性数 | ABE.Enc ms（mean±std） | ABE.Dec 1 线程 ms | 8 线程批量 100 条 ms | encrypted_dek 字节 | 整个密文包字节 |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.057 ± 0.079 | 0.028 | 4.38 ± 1.26 | 415 | 1158 |
| 4 | 0.096 ± 0.020 | 0.052 | 6.50 ± 0.85 | 871 | 1908 |
| 8 | 0.182 ± 0.035 | 0.098 | 11.42 ± 0.97 | 1783 | 3408 |
| 16 | 0.369 ± 0.068 | 0.192 | 21.08 ± 1.34 | 3613 | 6432 |
| 32 | 0.793 ± 0.210 | 0.377 | 40.28 ± 1.51 | 7277 | 12496 |

测量口径：Enc 每档 100 次；Dec 每档 100 次（单线程）；批量 8 线程 × 100 条 × 3 次重复；
明文 256 字符；策略为 N 个属性的 AND 链。

与清单预期的差距：清单 ABE.Enc 1.2–14.2 ms、ABE.Dec 1.5–18.1 ms、8 线程批量 19–240 ms、κ_i 0.60–5.02 KB；
本地实现总体快 10–20 倍，κ_i 序列化方式也不同。**是否以此实现重出 Table 10(b) 需论文侧确认。**

---

## 3. I 存储开销（可测部分）

### I1 受保护记录集合（E1 store 快照实测）

| 规模 | 记录数 | store_write.json | 每记录 JSON 字节 | content_cipher 原始字节均值 |
|---|---:|---:|---:|---:|
| 12k | 16,000 | 20.1 MB | 1,318 B | 488 B |
| 60k | 64,000 | 83.8 MB | 1,345 B | 469 B |
| 120k | 124,000 | 163.2 MB | 1,351 B | 469 B |

说明：本仓库的 `store_write.json` 存的是记录元数据 + 文本 `content_cipher`（`he_vector` 字段为 null），
不是清单 I1 假设的 "1024 维向量密文 ≥0.74 GB" 口径；180k 未跑。所以 I1 只能给出 12k/60k/120k 的实际快照大小。

### I2 代表向量
- 单个 CKKS 密文序列化（1024 维，poly 8192，链 [60,40,40,60]）：**334,283 字节 ≈ 326.4 KB**（符合清单 0.30–0.35 MB 预期）。
- 叶簇数（由 E1 store 的 cluster_id 统计）：12k **5**、60k **25**、120k **77**；180k 先前 E2 记录为 109。
- 代表向量总数（叶 + 内部节点）未落盘，需从树结构统计或重跑索引时记录。

### I3 认证状态
- 未测；需 Merkle 树/π_i 的存储统计脚本。

---

## 4. K 批次（已用现有 E4 数据补齐/重算）

### K2 标签置换基线（已跑 1000 次）

脚本：`mia_experiment/e4_k2_permutation.py`
结果：`experiment_prep/results/E4/k2_permutation.csv`、`k2_permutation_summary.json`

| 项 | 值 |
|---|---:|
| 置换次数 | 1000 |
| 观测 RAW 联合 AUC | 0.93062 |
| 置换均值 ± 标准差 | 0.49096 ± 0.04127 |
| 95% 区间（2.5–97.5%） | [0.40844, 0.56724] |
| 最小 / 最大 | 0.37081 / 0.59686 |

口径：`mia_dataset_5scale_bn.csv` 的 RAW 四维特征（按规模 z-score），5 折，LR。
清单预期 [0.47, 0.53]；实测 95% 区间更宽（n=358 的有限样本波动），均值 0.491 在预期内。
注意：仅做了 RAW 特征分布；DEF 特征未保存，未做置换分布（现有 JSON 中 defended 置换单值为 0.550）。

### K3 消融（池化后 AUC，已导出全四通道）

结果：`experiment_prep/results/E4/k3_ablation_pooled.csv`

| 配置 | Timing | Cache | Cluster | Response | Combined LR | Combined GBDT |
|---|---:|---:|---:|---:|---:|---:|
| 完整防护 | 0.4674 | 0.5028 | 0.3570 | 0.5335 | 0.4502 | 0.3801 |
| 去 padding | 0.4674 | 0.5028 | 0.3579 | **0.7852** | **0.7795** | **0.7504** |
| 去固定 N | 0.4674 | 0.5028 | **0.5532** | 0.5335 | **0.5549** | 0.3577 |
| 无防护（参考） | 0.8079 | 0.8520 | 0.5526 | 0.7852 | 0.9306 | 0.9193 |

- Timing/Cache 在两种单项消融下与完整防护相同（符合清单"基本不变"）。
- 缺口：JSON 中单通道只有 LR；GBDT 只有 combined。清单 K3 若要求每通道 GBDT，需要重跑管线补日志。

### K4 已知明文 V4（逐规模，已导出）

结果：`experiment_prep/results/E4/k4_known_plaintext_v4.csv`（30 行，0.10/0.50 × unprot/M=1/M=4 × 5 规模）

- 50%：unprot AUC 0.913–0.945，M=1 0.714–0.808，M=4 0.598–0.660（逐规模）；与 5 规模均值 0.926/0.756/0.632 一致。
- 10%：unprot 逐规模 AUC 0.209–0.425（均值约 0.32，低于 0.5），AUC_eff 0.575–0.791；M=1 0.272–0.528；M=4 0.344–0.487。
- 10% 行低于随机线的解释：每规模仅 54–94 对样本（270 行 / 5 规模），方向在小样本下反转；`E4_TABLES.md` 已记录 n=54–94 的伪影说明。
- 缺口：清单要求的 95% CI 需要逐折/多次抽样原始分数（当前 JSON 只有 mean/std，无 CI）。

### K1 逐规模 AUC_eff / Adv

已在 `experiment_prep/E4_per_scale_auc_eff.csv`（见 GAP_REPORT）；**逐折原始 AUC 矩阵仍未落盘**，需重跑时记录。

---

## 5. 本次新增的文件

| 文件 | 用途 |
|---|---|
| `experiment_prep/CHECKLIST_V2_LOWCOST_RESULTS.md` | 本结果文档 |
| `encrypt_rag/tools/run_g1_abe_attribute_scan.py` | G1 复现脚本 |
| `experiment_prep/results/G_G1_abe_attr_scan.csv` | G1 结果 |
| `mia_experiment/e4_k2_permutation.py` | K2 复现脚本 |
| `experiment_prep/results/E4/k2_permutation.csv` / `_summary.json` / `.log` | K2 结果 |
| `experiment_prep/results/E4/k3_ablation_pooled.csv` | K3 池化消融表 |
| `experiment_prep/results/E4/k4_known_plaintext_v4.csv` | K4 逐规模已知明文表 |
