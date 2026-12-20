# E6 生成质量五维汇总

> 数据: `../experiment_prep/results/E6/60k/e6_60k_q50_ctx2000\per_query.csv`
> 对照参考: `vp_rag`；bootstrap 10000 次。
> 评分为项目自定义五维，**不是** RAGAS/ARES 官方指标。

## 描述统计（0–100，mean ± std，括号为 95% bootstrap CI）

| 系统 | Ans. Rel. | Faith. | Comp. | Fluency | Useful. | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Local-RAG | 92.80 ± 12.62 (89.00, 95.60) | 97.00 ± 7.07 (94.80, 98.80) | 89.00 ± 12.98 (85.20, 92.20) | 93.20 ± 4.71 (92.00, 94.60) | 88.80 ± 13.65 (84.80, 92.20) | 92.53 ± 9.28 (89.78, 94.78) |
| VP-RAG | 92.20 ± 12.82 (88.40, 95.20) | 98.20 ± 3.88 (97.00, 99.20) | 90.60 ± 12.36 (87.00, 93.60) | 92.40 ± 4.31 (91.20, 93.60) | 87.60 ± 13.93 (83.40, 91.00) | 92.71 ± 8.74 (90.16, 94.83) |

- `Local-RAG` 有效样本: Ans. Rel.=50, Faith.=50, Comp.=50, Fluency=50, Useful.=50, Overall=50
- `VP-RAG` 有效样本: Ans. Rel.=50, Faith.=50, Comp.=50, Fluency=50, Useful.=50, Overall=50

## 配对比较（vp_rag − 对照；正数表示 vp_rag 更高）

| 对照 | Ans. Rel. | Faith. | Comp. | Fluency | Useful. | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Local-RAG | -0.60 [-2.20, +1.00], p=0.457 | +1.20 [-0.60, +3.60], p=0.259 | +1.60 [-0.60, +4.00], p=0.129 | -0.80 [-2.00, +0.20], p=0.200 | -1.20 [-3.40, +0.80], p=0.265 | +0.18 [-1.10, +1.57], p=0.796 |

> p 为配对 bootstrap 双侧值；未做多重比较校正，正文不要把它当作强显著性证据。

## LaTeX 表

```latex
\begin{table}[t]
\centering
\caption{End-to-end generation quality (0--100, mean$\pm$std). Five dimensions are project-defined; judge model and prompt are reported in the text.}
\label{tab:e6_generation_quality}
\begin{tabular}{lcccccc}
\toprule
System & Ans. Rel. & Faith. & Comp. & Fluency & Useful. & Overall \\
\midrule
Local-RAG & 92.80$\pm$12.62 & 97.00$\pm$7.07 & 89.00$\pm$12.98 & 93.20$\pm$4.71 & 88.80$\pm$13.65 & 92.53$\pm$9.28 \\
VP-RAG & 92.20$\pm$12.82 & 98.20$\pm$3.88 & 90.60$\pm$12.36 & 92.40$\pm$4.31 & 87.60$\pm$13.93 & 92.71$\pm$8.74 \\
\bottomrule
\end{tabular}
\end{table}
```

