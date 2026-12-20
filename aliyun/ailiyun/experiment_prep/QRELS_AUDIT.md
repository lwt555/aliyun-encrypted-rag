# Qrels 匹配核查（2026-12-10）

## 结论

E2 使用 `--query-source full`（`nq/queries.json` + `nq/qrels/test.tsv`）在 12k 规模上
**不存在任何 gold 文档**，因此 `gold=0`、`recall=0.00` 不是检索失败，而是评测口径问题：
`corpus_{scale}.json` 是全量 NQ 的随机子集，而 `test.tsv` 的 gold 文档绝大多数不在子集里。

## 证据

### 1. 全量 qrels 与语料子集的重叠

`nq/qrels/test.tsv`：3452 条查询、589 个 (query, gold-doc) 对。

| 规模 | 语料条数 | 落在语料中的 gold 对 | 至少有一个 gold 的查询 |
|---|---:|---:|---:|
| 3k | 3,000 | 3 | 3 / 3452 |
| 12k | 12,000 | 14 | 14 / 3452 |
| 60k | 60,000 | 79 | 78 / 3452 |
| 120k | 120,000 | 161 | 159 / 3452 |
| 180k | 180,000 | 258 | 252 / 3452 |

E2 的 500 条共享查询按种子抽样后，与各语料的交集：

| 规模 | 500 条共享查询中 `gold_present>0` 的条数 |
|---|---:|
| 3k | 0 |
| 12k | 0 |
| 60k | 8 |
| 120k | 20 |
| 180k | 26 |

所以 12k 的 `recall=0.00` 是"分母为空"，不是检索质量差；60k 及以上也只剩个位数样本，
不足以支撑 Recall@30 的统计结论。

### 2. 每个规模其实有配套的 qrels-aware 查询集

| 规模 | 查询文件 | qrels 文件 | 查询数（全部含 gold） |
|---|---|---|---:|
| 3k–30k | `datasets_2/nq/queries_{scale}.json` | `datasets_2/nq/qrels/test_{scale}.tsv` | 3k:3, 12k:14, 18k:27, 30k:47 |
| 60k–300k | `nq/queries_{scale}.json` | `nq/qrels/qrels_{scale}.tsv` | 60k:78, 120k:159, 180k:252 |

这些文件是按"gold 文档确实出现在该规模语料中"筛过的，`queries_{scale}.json` 与
`qrels_{scale}.tsv` 的 query-id 完全对齐（交集=全部）。E2 的 `--query-source scale`
正是走这条路径（`load_data` → `resolve_dataset`）。

## 对实验的影响

| 指标 | 是否受影响 | 说明 |
|---|---|---|
| E2 分阶段耗时 / 通信量 / 验证开销 | 否 | 与 gold 无关，当前 12k × 500 查询结果有效 |
| E2 的 `recall@30_on_present` | **是** | 12k 的 `n=0`，60k 的 `n=8`；汇总里的 0.0 不可用 |
| E3 表 B（注入导致 Recall@30 下降） | **是** | 需要 gold-bearing 查询，12k 只有 14 条 |

## 修正方案

### 第 1 层：报告口径（已改，`tools/run_e2_verification_overhead.py`）

当 `scored` 为空时，`recall@30_on_present` 的 `mean/std` 写空、`n=0`，并打印
`[WARN] ... n/a`，不再输出误导性的 `0.0`。已在运行的进程不受影响（模块已加载）。

### 第 2 层：召回数据源（用 `--query-source scale`）

```bash
# 12k：14 条（全部含 gold），仅作趋势参考
python tools/run_e2_verification_overhead.py --scales 12k --query-source scale \
       --queries 500 --repeats 1 --verify-modes defensed,verification_off \
       --padding-buckets 0,4096 --experiment E2_recall

# 30k：47 条（向量缓存已就绪，可作为补充规模）
python tools/run_e2_verification_overhead.py --scales 30k --query-source scale \
       --queries 500 --repeats 1 --verify-modes defensed,verification_off \
       --padding-buckets 0,4096 --experiment E2_recall

# 60k/120k/180k：78/159/252 条
python tools/run_e2_verification_overhead.py --scales 60k --query-source scale \
       --queries 500 --repeats 1 --verify-modes defensed,verification_off \
       --padding-buckets 0,4096 --experiment E2_recall
```

`--queries 500` 只是上限；该规模可用的 gold-bearing 查询不足 500 时会全部使用。

### 第 3 层：表 B（真实检索 + 注入）

在 `E2_recall` 的每规模检索结果上，对 top-30 套用 E3 的 10% 注入，比较：

- `Recall@30(baseline)`：未注入；
- `Recall@30(attack, no verification)`：注入槽位若被采信，gold 被挤出的比例；
- `Recall@30(attack, verified)`：响应被拒绝 → 0，或客户端重试/回退后的恢复值。

### 向量缓存约束（决定排期）

| 规模 | 文档向量 | 备注 |
|---|---|---|
| 3k / 12k / 30k | 全量就绪 | 可立即跑 |
| 60k | 28,160 / 60,000 | 需补约 3.2 万条 embedding |
| 120k / 180k | 无 | 需全量 embedding |

embedding 占用 GPU，必须等当前 E2 跑完后再排。

### 不建议

为 12k 重建"qrels-enriched 语料"：不会增加 gold-bearing 查询数（仍只有 14 条），
却会改变已缓存向量与 MIA 口径，还需要重新 embedding。

## 复现命令（只读核查）

```bash
python - <<'PY'
import json, os
root = os.path.abspath('..')
def load_qrels(path):
    q = {}
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) >= 3: q.setdefault(p[0], []).append(p[1])
    return q
qrels = load_qrels(os.path.join(root, 'nq', 'qrels', 'test.tsv'))
for scale in ['3k','12k','60k','120k','180k']:
    p = os.path.join(root, 'nq', f'corpus_{scale}.json')
    if not os.path.exists(p):
        p = os.path.join(root, 'datasets_2', 'nq', f'corpus_{scale}.json')
    ids = {d['_id'] for d in json.load(open(p, encoding='utf-8'))}
    pairs = sum(1 for gl in qrels.values() for g in gl if g in ids)
    qs = sum(1 for gl in qrels.values() if any(g in ids for g in gl))
    print(scale, pairs, qs)
PY
```
