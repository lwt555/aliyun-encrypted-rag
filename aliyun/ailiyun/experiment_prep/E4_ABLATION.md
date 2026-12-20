# E4 机制消融：去 padding / 去固定簇预算 N

> 运行方式：`MIA_BLOCK_MODE=normalized MIA_ABLATION=<none|no_padding|no_fixed_n> python mia_5scale_pipeline.py`
> 数据：`mia_dataset_5scale_bn.csv` 同批 358 行 / 179 对，18k–30k，seed=20261008，池化 5 折。
> 消融实现：正常生成四维防护（保持随机序列不变），再把目标信道的防护替换为未防护特征。
> 产物：`mia_experiment/mia_auc_results_5scale_bn_abl_{nopad,non}.json`

## 表 E4-A1 防护后 AUC：完整防护 vs 两个消融

| 信道 | 完整防护 | 去 padding | 去固定簇预算 N |
|---|---|---|---|
| Timing | 0.4674 | 0.4674 | 0.4674 |
| Cache | 0.5028 | 0.5028 | 0.5028 |
| Cluster | 0.3570 | 0.3579 | **0.5532** |
| Response | 0.5335 | **0.7852** | 0.5335 |
| 联合 LR | **0.4502** | **0.7795** | **0.5549** |
| 联合 GBDT | 0.3801 | 0.7504 | 0.3577 |
| 置换标签对照（联合 LR） | 0.5498 | 0.5228 | 0.5609 |

粗体表示该消融使对应信道/联合攻击恢复判别力。

## 读法

1. **去 padding 是影响最大的消融**：响应信道 AUC 从 0.534 直接回到未防护的 0.785，
   联合攻击从 0.450 升到 0.780（GBDT 0.750）。说明当前四维防护中，
   **响应定长/归一化承担了主要抗成员推断作用**；只看联合数字会高估时间/缓存混淆的贡献。
2. **去固定簇预算 N 主要抬高聚类信道**：0.357 → 0.553（等于未防护），
   联合 LR 从 0.450 升到 0.555。但 GBDT 仍为 0.358，说明树模型没有从恢复的簇特征里
   找到额外非线性信号，聚类信道的可恢复量有限。
3. 两个消融都不改变 Timing / Cache 的防护后 AUC，符合"开关只作用于单一信道"的设计，
   也说明实现没有串扰。
4. 置换标签对照在 0.52–0.56，仍是随机水平附近；没有出现"消融后对照也升高"的泄漏迹象。

## 需要在论文里写明的边界

- 这里的"防护"是**设计语义的可执行模拟**（定长响应、N_PROBE 噪声簇访问、
  统一时延），不是线上产品里实测的混淆模块；消融证明的是"该设计分量在模型中承担多少
  抗推断作用"，不是"删掉产品代码某行后的实测值"。
- Response 去 padding 后与"No protection"完全相同（0.7852），是构造使然
  （response 的防护只有 padding 一项），解读时不要写成"padding 之外还有残余防护"。

## 复现

```bash
cd mia_experiment
MIA_BLOCK_MODE=normalized MIA_ABLATION=no_padding  python mia_5scale_pipeline.py
MIA_BLOCK_MODE=normalized MIA_ABLATION=no_fixed_n  python mia_5scale_pipeline.py
```

每次约 2–3 分钟（CPU，复用 `idx_*.joblib`，不占 GPU）。
