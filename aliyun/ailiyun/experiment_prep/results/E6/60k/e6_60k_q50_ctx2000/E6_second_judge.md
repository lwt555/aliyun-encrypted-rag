# E6 第二模型复判（cross-model agreement）

> 样本: `../experiment_prep/results/E6/60k/e6_60k_q50_ctx2000\human_sample.csv`（20 条）
> 主 judge: DeepSeek-Flash；第二 judge: `qwen/qwen3.8-omni-flash`；温度 0；同一五维 rubric。
> 未重新生成答案，只复用同一 query / answer / contexts。
> **这是跨模型一致性检查，不是人工验证；论文不能写 human-validated。**

## 1. 逐条一致性（全部 20 条）

| 维度 | n | Pearson | Spearman | ICC(2,1) | 平均绝对差（0–100） | 相差 ≤1 分比例 |
|---|---:|---:|---:|---:|---:|---:|
| relevance | 20 | 0.669 | 0.629 | 0.640 | 2.50 | 95.0% |
| faithfulness | 20 | 0.337 | 0.551 | 0.105 | 6.50 | 85.0% |
| completeness | 20 | 0.430 | 0.613 | 0.411 | 6.50 | 90.0% |
| fluency | 20 | 0.308 | 0.308 | 0.181 | 5.00 | 100.0% |
| helpfulness | 20 | 0.700 | 0.849 | 0.637 | 5.50 | 90.0% |
| overall | 20 | 0.577 | 0.645 | 0.503 | 4.50 | 85.0% |

## 2. 系统层面方向（同一 20 条子样本）

| 系统 | n | DeepSeek Overall | Qwen Overall | Qwen − DeepSeek |
|---|---:|---:|---:|---:|
| Local-RAG | 10 | 97.60 | 97.85 | +0.25 |
| VP-RAG | 10 | 93.80 | 90.85 | -2.95 |

- 两个 judge 的 VP−Local 方向：DeepSeek **-3.80**，Qwen **-7.00**。
- 这是 20 条抽样子样本，不是主表的 50 条配对估计；不能把这里的数值当作主表结果。

## 3. 拒答敏感性（解释 ICC 偏低）

- 启发式判定（答案前 150 字含“无法/無法”）：**2/20** 条拒答，其余 **18** 条可作答。
- 全部 20 条 Overall：Spearman 0.645、ICC 0.503、MAD 4.50。
- 排除拒答后 18 条 Overall：Spearman 0.507、ICC 0.582、MAD 2.28。

| 维度（排除拒答） | n | Spearman | ICC(2,1) | 平均绝对差（0–100） |
|---|---:|---:|---:|---:|
| relevance | 18 | 0.316 | 0.320 | 1.67 |
| faithfulness | 18 | 0.612 | 0.353 | 3.33 |
| completeness | 18 | 0.498 | 0.611 | 3.33 |
| fluency | 18 | 0.282 | 0.155 | 5.00 |
| helpfulness | 18 | 0.769 | 0.682 | 2.22 |
| overall | 18 | 0.507 | 0.582 | 2.28 |

**解释**：低 ICC 主要集中在明确拒答的样本。主 judge 把“忠实地说文档里没有”当作高 faithfulness / 较高 completeness；第二 judge 同时按 relevance 与 helpfulness 重罚。单条 Overall 最大相差 35 分。对可作答样本，两者 Overall 的 ICC 为 0.582，说明分歧主要是**拒答口径**，不是普遍乱打分。

> 注意：Fluency 的 ICC 接近 0 还受**天花板/组间方差过小**影响——两个 judge 在可作答样本上都给 90–100 分，这种区间内的 ICC 会被压低；此时应看 MAD 而不是只读 ICC。

## 4. 论文写法边界

- 可写：`A second judge (qwen3.8-omni-flash) re-scored 20 sampled answers (20 valid); overall rank correlation was 0.645. After excluding 2 abstention answers (18 remaining), ICC(2,1)=0.582 and mean absolute difference was 2.28 points. Both judges ranked VP-RAG below Local-RAG on this subsample (VP−Local: DeepSeek -3.80, Qwen -7.00 points).`
- 必须同时写：绝对分数依赖 judge，尤其对拒答样本；主表仍用 DeepSeek-Flash。
- 不可写：`human-validated` / `human agreement` / `second model confirms the absolute scores`。
- 两个模型可能共享同类偏差；一致性高只说明分数稳定，不说明符合人类判断。
