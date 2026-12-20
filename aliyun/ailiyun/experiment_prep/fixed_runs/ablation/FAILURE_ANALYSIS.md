# NQ 500 查询失败原因与配对对比分析

数据来源：`experiment_prep/fixed_runs/nq_30k_500q/per_query.csv`（Complete）、`experiment_prep/fixed_runs/ablation/baseline/per_query.csv`（Baseline）、`cluster_selection_agreement.csv`（明文/CKKS 粗筛簇选择）。
分析脚本：`encrypt_rag_original/tools/analyze_nq500_failures.py`
明细：`failure_analysis_500q.csv` / `failure_analysis_500q.json`

## 聚类结构

- 叶子簇数：21
- 簇大小：min 871 / mean 1,428.6 / max 3,177（方差很大；`max_cluster_size=5000` 导致树在深度 2 就停止分裂）
- 明文与 CKKS 粗筛 500/500 条查询 top-5 簇完全一致（max displacement=0）

## Complete 失败分类（55/500 条 Hit@30=0）

| 类别 | 查询数 | 占比 |
|---|---:|---:|
| 粗筛 top-5 簇未覆盖金标所在簇（`coarse_cluster_miss`） | **38** | 69.1% |
| 金标簇已选中，但金标未进 top-200（`in_selected_cluster_but_not_top200`） | 7 | 12.7% |
| 金标进了 top-200，但重排后未进 top-30（`retrieved_in_top200_but_not_top30`） | 10 | 18.2% |
| 金标不在语料（`gold_missing_in_corpus`） | 0 | 0% |

结论：主要损失来自**粗筛只取 5/21 个簇**；被选中簇内的重排损失（top-200→top-30）只占 10 条。

## Complete vs Baseline 配对差（n=500，bootstrap 95% CI）

| 指标 | Complete | Baseline | 差值（Complete − Baseline） | 95% CI |
|---|---:|---:|---:|---|
| Hit@30 | 0.8900 | 0.9580 | **−6.80 点** | [−9.20, −4.60] |
| Recall@30 | 0.8740 | 0.9493 | **−7.53 点** | [−9.97, −5.30] |
| Recall@200 | 0.8967 | 0.9790 | **−8.23 点** | [−10.93, −5.67] |
| NDCG@50 | 0.8167 | 0.8849 | **−6.82 点** | [−9.08, −4.70] |
| MAP@200 | 0.7903 | 0.8560 | **−6.57 点** | [−8.83, −4.45] |

Hit@30 交叉表：两者都命中 443 条；仅 Complete 命中 2 条；仅 Baseline 命中 36 条；两者都未命中 19 条。
