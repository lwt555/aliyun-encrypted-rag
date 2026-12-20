# E6 第二模型复判（cross-model agreement）

> 样本: `../experiment_prep/results/E6/60k/e6_60k_q50_gpu\human_sample.csv`（20 条）
> 主 judge: DeepSeek-Flash；第二 judge: `qwen/qwen3.8-omni-flash`；温度 0；同一五维 rubric。
> 未重新生成答案，只复用同一 query / answer / contexts。
> **这是跨模型一致性检查，不是人工验证；论文不能写 human-validated。**

## 1. 逐条一致性（全部 20 条）

| 维度 | n | Pearson | Spearman | ICC(2,1) | 平均绝对差（0–100） | 相差 ≤1 分比例 |
|---|---:|---:|---:|---:|---:|---:|
| relevance | 20 | 0.739 | 0.836 | 0.432 | 11.50 | 75.0% |
| faithfulness | 20 | -0.116 | 0.270 | -0.027 | 18.50 | 75.0% |
| completeness | 20 | 0.076 | 0.385 | 0.043 | 19.50 | 75.0% |
| fluency | 20 | 0.245 | 0.245 | 0.118 | 5.50 | 100.0% |
| helpfulness | 20 | 0.727 | 0.899 | 0.442 | 16.00 | 75.0% |
| overall | 20 | 0.523 | 0.778 | 0.230 | 13.83 | 75.0% |

## 2. 系统层面方向（同一 20 条子样本）

| 系统 | n | DeepSeek Overall | Qwen Overall | Qwen − DeepSeek |
|---|---:|---:|---:|---:|
| Local-RAG | 10 | 93.30 | 81.45 | -11.85 |
| VP-RAG | 10 | 90.15 | 80.95 | -9.20 |

- 两个 judge 的 VP−Local 方向：DeepSeek **-3.15**，Qwen **-0.50**。
- 这是 20 条抽样子样本，不是主表的 50 条配对估计；不能把这里的数值当作主表结果。

## 3. 拒答敏感性（解释 ICC 偏低）

- 启发式判定（答案前 150 字含“无法/無法”）：**5/20** 条拒答，其余 **15** 条可作答。
- 全部 20 条 Overall：Spearman 0.778、ICC 0.230、MAD 13.83。
- 排除拒答后 15 条 Overall：Spearman 0.731、ICC 0.624、MAD 3.10。

| 维度（排除拒答） | n | Spearman | ICC(2,1) | 平均绝对差（0–100） |
|---|---:|---:|---:|---:|
| relevance | 15 | 0.577 | 0.588 | 2.00 |
| faithfulness | 15 | 0.843 | 0.741 | 2.00 |
| completeness | 15 | 0.506 | 0.289 | 7.33 |
| fluency | 15 | 0.154 | 0.049 | 7.33 |
| helpfulness | 15 | 0.844 | 0.603 | 4.00 |
| overall | 15 | 0.731 | 0.624 | 3.10 |

**解释**：低 ICC 主要集中在明确拒答的样本。主 judge 把“忠实地说文档里没有”当作高 faithfulness / 较高 completeness；第二 judge 同时按 relevance 与 helpfulness 重罚，导致同一答案相差 60–90 分。对可作答样本，两者 Overall 的 ICC 为 0.624，说明分歧主要是**拒答口径**，不是普遍乱打分。

> 注意：Fluency 的 ICC 接近 0 还受**天花板/组间方差过小**影响——两个 judge 在可作答样本上都给 90–100 分，这种区间内的 ICC 会被压低；此时应看 MAD 而不是只读 ICC。

## 4. 论文写法边界

- 可写：`A second judge (Qwen3.8-Omni-Flash) re-scored 20 samples; overall rank correlation was 0.78. After excluding 5 abstention answers, ICC(2,1)=0.62 and mean absolute difference was 3.1 points. Both judges ranked VP-RAG slightly below Local-RAG on this subsample.`
- 必须同时写：绝对分数依赖 judge，尤其对拒答样本；主表仍用 DeepSeek-Flash。
- 不可写：`human-validated` / `human agreement` / `second model confirms the absolute scores`。
- 两个模型可能共享同类偏差；一致性高只说明分数稳定，不说明符合人类判断。
