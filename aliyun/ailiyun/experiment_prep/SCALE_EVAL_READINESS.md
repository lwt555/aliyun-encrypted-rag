# 多规模 NQ 评测就绪情况（12k/60k/120k/180k，2026-12-19）

脚本：`encrypt_rag_original/tools/queue_scale_eval.py`（已写好、语法检查通过，**未运行**）

## 数据与缓存核对（只读，已确认）

| 规模 | 语料文件 | 篇数 | 查询数 | qrels 查询数 | 向量缓存 / chunk_ids | 向量 ID 与语料首尾一致 | 查询向量 |
|---|---:|---:|---:|---:|---|---|---|
| 12k | `datasets_2/nq/corpus_12k.json` | 12,000 | 14 | 14 | ✅ `corpus_vectors_12k.npy` / `chunk_ids_12k.npy` | ✅ | ❌ 需编码（约 14 条，GPU 秒级） |
| 60k | `nq/corpus_60k.json` | 60,000 | 78 | 78（79 行） | ✅ `corpus_vectors_60k.npy` / `chunk_ids_60k.npy` | ✅ | ❌ 需编码（约 78 条） |
| 120k | `nq/corpus_120k.json` | 120,000 | 159 | 159（161 行） | ✅ `corpus_vectors_120k.npy` / `chunk_ids_120k.npy` | ✅ | ❌ 需编码（约 159 条） |
| 180k | `nq/corpus_180k.json` | 180,000 | 252 | 252（258 行） | ✅ `corpus_vectors_180k.npy` / `chunk_ids_180k.npy` | ✅ | ❌ 需编码（约 252 条） |

- 全部向量文件位于 `encrypt_rag/temp_experiment_data/`，均为当前工作区 BGE-M3 缓存（与 `corpus_*.json` 顺序一致）。
- 查询向量只缺 12k/60k/120k/180k（现有 temp 目录只有 3k/30k 的 query_vectors）；`queue_scale_eval.py` 会在 GPU 空闲时用本地 BGE-M3 自动补编码（共 503 条，约数秒到十几秒）。
- 12k/60k 查询数少（14/78），按清单 E3/F1 要求 n≥500 不足，只能作为快速对照或需另构造更多 gold-bearing 查询（需要扩语料）。

## 预计运行时间（原实现，粗筛 top-5 簇 + 整簇重排）

| 规模 | 估计每查询重排文档 | 单查询耗时 | 查询数 | 预计总耗时 |
|---|---:|---:|---:|---:|
| 12k | 12,000（5 簇覆盖全部） | ~10–20 s | 14 | ~2–5 min |
| 60k | ~12,000（25 簇取 5） | ~10–20 s | 78 | ~15–25 min |
| 120k | ~24,000（25 簇取 5） | ~20–40 s | 159 | ~50–100 min |
| 180k | ~36,000 | ~30–60 s | 252 | ~2–4 h |

> 以上为按 30k 实测重排速度外推；实际聚簇数会随 `max_cluster_size=5000` 的树结构变化，跑前可用 `run_fixed_eval.py --limit 1` 实测一个点校准。

## 运行命令（等 3452 条任务结束后）

```bash
cd encrypt_rag_original
# 先 dry-run 看命令
python tools/queue_scale_eval.py --scales 12k,60k,120k,180k --dry-run
# 正式跑（会先编码缺失查询向量，再顺序跑各规模）
python tools/queue_scale_eval.py --scales 12k,60k,120k,180k
```
