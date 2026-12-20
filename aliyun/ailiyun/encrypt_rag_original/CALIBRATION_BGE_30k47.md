# 原始实现校准结果（BGE-M3，30k 语料 + 47 查询）

运行时间：2026-12-18  
命令：`d:/Anaconda/envs/trustmem/python.exe -X utf8 tools/run_qrels_included_test.py`  
环境：Python 3.11.16 / torch 2.9.1+cu126 / tenseal 0.3.16 / RTX 4060 Laptop 8GB  
配置：`DATASET_NAME='30k'`、`queries[:47]`、`TOPK=200`、`TOPK_COARSE=5`、`NUM_RUNS=1`、`max_cluster_size=5000`、`tree_depth=4`、`branching_factor=5`；embedding=BGE-M3（本地），reranker=本地 `ms-marco-MiniLM-L-6-v2`。

原始脚本输出：`test_reports/test_logs/accuracy_qrels_included.csv`（47 行）  
完整日志：`calibration_bge_30k47.log`

## 结果

| 指标 | 原始代码本次 BGE-M3 运行 | 仓库旧 CSV（47 条，原始 `accuracy_qrels_included.csv`） | 论文 PDF Table IV NQ–VP-RAG | 论文 PDF Table V Complete |
|---|---:|---:|---:|---:|
| Hit@30（按 top30 重算） | **93.62** | 89.36 | 97.87 | — |
| Recall@30（按 top30 重算） | **93.62** | 89.36 | 91.50 | 93.62 |
| 脚本内 “Recall”（实际 top-200） | **93.62** | 93.62 | — | — |
| NDCG@50 | **88.13** | 84.68 | 87.88 | 86.12（疑与 MAP 对调） |
| MAP（全 200 候选） | **86.59** | 83.33 | 86.12 | 87.88（疑与 NDCG 对调） |
| 平均检索时间 | **6.60 s**（std 0.27） | 6.99 s | — | 5.46 s（全量 NQ 旧表） |
| 密钥生成 | 0.79 s | — | — | — |
| 索引构建 | 10.93 s（聚类 10.70 + 索引 0.13 + 中心点 HE 0.089） | — | — | — |

说明：
- 本次运行与仓库旧 CSV 的 top-200 候选集合 47 条**完全不同**（top-30 平均重合度 0.757），说明旧 CSV 不是当前 BGE-M3 + 本地 MiniLM 这套实现直接产出的；BGE-M3 新版结果比旧 CSV 更接近论文 Table IV NQ–VP-RAG（NDCG 88.13 vs 87.88，MAP 86.59 vs 86.12，差 <0.5 点）。
- 脚本把 Recall 定义在 `TOPK=200` 上，而论文写 Recall@30；NDCG 才截断 @50，MAP 使用全部 200 候选、分母为 `len(relevant)`。
- 运行日志显示：`SSEPy` 缺失使用模拟加密、`access_policy` 缺失使用模拟 ABE，属于原始代码的降级路径，不影响本轮指标统计。
- 文档数为 30k、查询数为 47（`queries[:47]`），不是论文所述的 3,452 条全量测试集。
- 机器不同（RTX 4060 Laptop vs 论文 RTX 6000 Ada），延迟绝对值不可直接对比。
