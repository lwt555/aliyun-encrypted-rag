# MS MARCO / HotpotQA 数据就绪情况（2026-12-19）

脚本：`encrypt_rag_original/tools/prepare_msmarco_hotpotqa_queries.py`（已运行）  
构建脚本：`encrypt_rag_original/tools/build_other_bench_30k.py`（已写好，**未运行**，需要 GPU 且会扫描全量语料，等 3,452 条任务结束后再跑）

## 已完成的轻量准备（CPU）

| 基准 | 官方查询数与 qrels | 500 条抽样（seed=20261008） | 金标文档数 | E[1/R] | 判据①上限 |
|---|---:|---:|---:|---:|---:|
| MS MARCO | dev 6,980 条查询 / 7,433 金标 | `datasets_fixed/msmarco_prep/queries_500q.json` | **526**（每查询 1 个） | 0.9747 | **2.53 点** |
| HotpotQA | test 7,405 条查询 / 13,783 金标 | `datasets_fixed/hotpotqa_prep/queries_500q.json` | **995**（每查询 2 个） | 0.5000 | **50.0 点** |

产物：
- `datasets_fixed/msmarco_prep/{queries_500q.json, qrels/test_500q.tsv, prep_info.json}`
- `datasets_fixed/hotpotqa_prep/{queries_500q.json, qrels/test_500q.tsv, prep_info.json}`

## 本地全量数据（可用，只读）

| 基准 | corpus.jsonl | queries.jsonl | 说明 |
|---|---:|---:|---|
| MS MARCO | 3.4 GB（8.8M 篇） | 39 MB（509,962 行） | 现有 `datasets/msmarco/corpus_30k.json` 只覆盖 **32 条** dev 查询金标，不能直接用于 500 条样本 |
| HotpotQA | 2.1 GB（5.23M 篇） | 27 MB（97,852 行） | 现有 `datasets3/datasets-1` 的 1204 query IDs 只有 74 条命中 test qrels，且其向量**不是 BGE-M3**，不能复用 |

## 等 GPU 空闲后的构建步骤（每基准约 25–30 分钟）

1. 运行 `python tools/build_other_bench_30k.py --dataset msmarco`（或 `hotpotqa`）：
   - 扫描全量 corpus.jsonl 一次，收集 500 条查询的全部金标 + 确定性 reservoir 填充到 30,000 篇；
   - 用 BGE-M3 编码 30k 语料（约 23 min @ 22 篇/s）+ 500 查询（约 1 s）；
   - 输出 `datasets_fixed/{msmarco,hotpotqa}/` 与 `temp_experiment_data_{msmarco,hotpotqa}/`。
2. 用 `tools/run_fixed_eval.py` 跑 VP-RAG Complete 500 条（约 1.8 h/基准，视 GPU 状态）。
3. 用 `tools/run_fixed_ablation.py --variant baseline` 跑 Baseline 500 条（约 1.6 min/基准）。

## 注意

- 扫描 3.4 GB / 2.1 GB 全量语料会占用磁盘/CPU，不要在当前 3,452 条评测运行期间执行。
- 建好的 30k 语料与 NQ 一样是“含被评查询全部金标”的受控子集，需要写入表注。
- 抽样脚本只保存查询与 qrels；`build_other_bench_30k.py` 尚未实际验证，首次运行建议先用小 `--batch-size` 或检查输出日志。
