# 论文原始实现恢复说明（2026-12-18）

## 来源

- 主来源：`D:\downloads\代码.zip`（md5 `fdeece1a5b1cac0b62375880df9386be`，与 `代码 (1).zip` 完全相同）
  - 文件时间戳集中在 2026-06-18，共 140 个文件 / 7,037,399 字节。
  - 这是最初交付/导出的原始实现快照（扁平目录），与当前工作区 `encrypt_rag/`（12 月为 E1–E6 补实验改写过）不是同一版。
- 辅助来源：
  - `git HEAD`（`2b1dca8`）的 `aliyun/ailiyun/encrypt_rag/`：同一代原始代码，扁平结构。
  - `D:\wechat\file\2026-01\`：2026-01-02 更早原型，`config.py` 使用 `sentence-transformers/all-roberta-large-v1`，但只有 `weak_encryption.py` 弱加密、无 CKKS/HE。
  - 本目录 `encrypted_retrieval/` 等子目录路径是按原始脚本的导入路径（`from encrypted_retrieval...`、`from tests.integration_tests...`）重建的；其余文件与 zip 内容逐一对应。

## 恢复位置

- 原始扁平解压：`D:\test-aliyun\aliyun\ailiyun\original_impl\`（140 个文件原样保留）
- 可运行重建树：`D:\test-aliyun\aliyun\ailiyun\encrypt_rag_original\`
  - `encrypted_retrieval/`：`secure_retriever.py`、`he_manager.py`、`vector_cluster.py`、`hierarchical_cluster.py`、`client_reranker.py`、`english_reranker.py`、`sentence_transformers_embedding.py` 等 32 个原始文件
  - `tools/`：原始 `run_qrels_included_test.py`、`run_parameter_tuning_test.py`、`run_hyperparam_experiment.py` 及攻击/防御脚本
  - `tests/`：`integration_tests.py` 等
  - `bge-m3/`、`english_embedding_model/`、`english_rerank_model/`、`models/`：目录联接（junction）到现有 `encrypt_rag/` 下的模型目录，未复制权重
- 冒烟验证（`D:/Anaconda/envs/trustmem/python.exe`，Python 3.11.16 / torch 2.9.1+cu126 / tenseal 0.3.16）：
  - 恢复目录 93 个 `.py` 可解析（仅 `demos/access_policy_demo.py` 在 3.11 下有 f-string 反斜杠语法错误，属原文件问题）
  - `HEEncryptionManager` 可初始化并完成 1024 维向量 CKKS 加密/解密
  - `EnhancedSecureRetriever.retrieve(..., top_k_coarse=20)` 默认参数与原始代码一致

## 原始实现的关键特征（与论文/清单对照）

1. **CKKS**：`he_manager.py` 使用 TenSEAL CKKS，`poly_modulus_degree=8192`、`coeff_mod_bit_sizes=[60,40,40,60]`、`global_scale=2**40`，与论文 Table 5 / 清单一致。
2. **实验脚本口径（重要）**：
   - `tools/run_qrels_included_test.py`：`DATASET_NAME='30k'`、`queries[:47]`（只评前 47 条）、`TOPK=200`、`TOPK_COARSE=5`、`NUM_RUNS=1`。
   - `tools/run_hyperparam_experiment.py`：同样 `queries[:47]`、`TOPK=200`，配置网格即 Fig. 4 的来源。
   - `tools/run_parameter_tuning_test.py`：同样 47 条查询。
   - 当前工作区 `test_reports/test_logs/accuracy_qrels_included.csv` 正好 47 行（test102…test3364），均值：Recall 0.9362、NDCG@50 0.8468、MAP 0.8333、平均检索 6.99 s；可对上论文 Table V Complete 的 Recall 0.9362 与 Fig. 4 默认点 0.8468。
3. **模型口径确认（2026-12-18：用户确认直接用 BGE-M3）**：
   - 决策：后续实验统一使用 `encrypt_rag/bge-m3`（原始 `config.py` 默认即 BGE-M3），论文 Implementation Details 中的 `all-roberta-large-v1` 需在论文侧修正为 BGE-M3。
   - 原始描述（保留备查）：
   - 论文 Implementation Details 写 `all-roberta-large-v1 (d=1024)` + `ms-marco-MiniLM-L-6-v2`。
   - 本原始代码快照的 `config.py` / `sentence_transformers_embedding.py` 实际指向 **BGE-M3**（`encrypt_rag/bge-m3`）；`english_reranker.py` 指向本地 `english_rerank_model`（MiniLM-L-6-v2）。
   - 本地 `english_embedding_model/` 确实是 roberta-large 权重（1.42 GB），但 `temp_experiment_data/*.npy`（12 月 E 系列缓存）与 BGE-M3 编码结果余弦 0.95–0.99、与 roberta 只有 ~0.02，说明 12 月实验用的是 BGE-M3。
   - 2026-01 的旧原型才用 all-roberta，但那一版没有 CKKS。
4. **原实现缺失/未包含**：
   - 没有 `record_store.py` / `update_engine.py`（Main–Delta 动态状态是 12 月新加的）；
   - 没有真正的 CP-ABE（zip 里无 `attribute_based_encryption.py`；当前工作区的实现是 AES-256-GCM + HKDF + XOR 模拟，不是配对 CP-ABE）；
   - 没有 CSL 实现；
   - 没有任何基线（SecureRAG/PaRAG/CRHM/Local-RAG）实现；
   - 没有论文 Table IV 中其他方法的数据生成脚本。

## 已知限制

- 硬件：原论文写 52 核 Xeon Platinum 8470Q / 90 GB RAM / RTX 6000 Ada；当前机器是 i9-14900HX / 31.8 GB / RTX 4060 Laptop 8G（`experiment_prep/run_config.yaml`），绝对延迟不可直接复现，只能对同一机器上的相对结论重测。
- 原始 `run_qrels_included_test.py` 依赖 `encrypt_rag_original/test_reports/test_logs/` 目录存在；运行前需创建或挂接，且 `temp_experiment_data` 目前未挂接（可复用 `encrypt_rag/temp_experiment_data` 的 BGE-M3 缓存）。
