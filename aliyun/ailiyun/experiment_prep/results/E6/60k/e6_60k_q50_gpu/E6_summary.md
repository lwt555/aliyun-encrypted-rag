# E6 生成质量五维汇总

> 数据: `../experiment_prep/results/E6/60k/e6_60k_q50_gpu\per_query.csv`
> 对照参考: `vp_rag`；bootstrap 10000 次。
> 评分为项目自定义五维，**不是** RAGAS/ARES 官方指标。

## 描述统计（0–100，mean ± std，括号为 95% bootstrap CI）

| 系统 | Ans. Rel. | Faith. | Comp. | Fluency | Useful. | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Local-RAG | 91.00 ± 12.33 (87.40, 94.00) | 96.40 ± 8.75 (93.80, 98.60) | 87.80 ± 12.34 (84.40, 91.00) | 91.00 ± 4.16 (89.80, 92.20) | 86.40 ± 13.21 (82.60, 89.80) | 91.02 ± 8.96 (88.44, 93.32) |
| VP-RAG | 88.60 ± 13.25 (84.60, 91.80) | 95.80 ± 9.71 (92.80, 98.20) | 86.60 ± 14.23 (82.40, 90.20) | 90.60 ± 5.50 (89.00, 92.00) | 82.40 ± 15.19 (78.00, 86.40) | 89.27 ± 10.26 (86.27, 91.90) |

- `Local-RAG` 有效样本: Ans. Rel.=50, Faith.=50, Comp.=50, Fluency=50, Useful.=50, Overall=50
- `VP-RAG` 有效样本: Ans. Rel.=50, Faith.=50, Comp.=50, Fluency=50, Useful.=50, Overall=50

## 配对比较（vp_rag − 对照；正数表示 vp_rag 更高）

| 对照 | Ans. Rel. | Faith. | Comp. | Fluency | Useful. | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Local-RAG | -2.40 [-4.40, -0.40], p=0.017 | -0.60 [-3.20, +2.00], p=0.698 | -1.20 [-3.80, +1.60], p=0.405 | -0.40 [-1.80, +1.00], p=0.706 | -4.00 [-6.60, -1.60], p=0.001 | -1.75 [-3.55, +0.12], p=0.065 |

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
Local-RAG & 91.00$\pm$12.33 & 96.40$\pm$8.75 & 87.80$\pm$12.34 & 91.00$\pm$4.16 & 86.40$\pm$13.21 & 91.02$\pm$8.96 \\
VP-RAG & 88.60$\pm$13.25 & 95.80$\pm$9.71 & 86.60$\pm$14.23 & 90.60$\pm$5.50 & 82.40$\pm$15.19 & 89.27$\pm$10.26 \\
\bottomrule
\end{tabular}
\end{table}
```

