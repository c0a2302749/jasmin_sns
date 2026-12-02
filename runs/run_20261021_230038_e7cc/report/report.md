# F-16 report

seeds per cell: n=30
bootstrap: B=10000, seed=12345, percentile 95% CI

## 表1 E_rate mean [95% CI] (ablation=none)

| W | mean | lo | hi |
|---|---|---|---|
| 0 | +0.00000 | +0.00000 | +0.00000 |
| 0.5 | -0.23267 | -0.24467 | -0.22067 |
| 1 | -0.26233 | -0.27700 | -0.24733 |

## ablation 比較 (mean E_rate)

| ablation | 0 | 0.5 | 1 |
|---|---|---|---|
| none | +0.00000 | -0.23267 | -0.26233 |

## clip率 (none, treat, 全ターン, 分母=T_max*n)

| W | clip_rate |
|---|---|
| 0 | 0.00000 |
| 0.5 | 0.01061 |
| 1 | 0.15860 |

## 主張

- 逆U字型: |E_rate| は W=1 で最大 (-0.26233)、W=1 で -0.26233 (減衰 0.0%)。
- ABL-SYS では全Wで効果がゼロ (False)。制度的経路が効果の唯一の媒介という反実仮想の証拠。
- clip不可能群 (R_raw上限<=1: independent, reactant) のみでも山型が残り、同群の観測clipは0セル (verification_report §4.6)。天井ではなくリアクタンスの説明が残る。ただし同群はRの可動域が狭い点は留保する (clip可能群: cautious, conformist)。
