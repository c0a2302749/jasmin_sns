# F-16 report

seeds per cell: n=30
bootstrap: B=10000, seed=12345, percentile 95% CI

## 表1 E_rate mean [95% CI] (ablation=none)

| W | mean | lo | hi |
|---|---|---|---|
| 0 | +0.00000 | +0.00000 | +0.00000 |
| 0.5 | -0.20733 | -0.21867 | -0.19567 |
| 1 | -0.11533 | -0.12567 | -0.10533 |

## ablation 比較 (mean E_rate)

| ablation | 0 | 0.5 | 1 |
|---|---|---|---|
| none | +0.00000 | -0.20733 | -0.11533 |

## clip率 (none, treat, 全ターン, 分母=T_max*n)

| W | clip_rate |
|---|---|
| 0 | 0.00000 |
| 0.5 | 0.00896 |
| 1 | 0.01296 |

## 主張

- 逆U字型: |E_rate| は W=0.5 で最大 (-0.20733)、W=1 で -0.11533 (減衰 44.4%)。
- ABL-SYS では全Wで効果がゼロ (False)。制度的経路が効果の唯一の媒介という反実仮想の証拠。
- clip不可能群 (R_raw上限<=1: independent, reactant) のみでも山型が残り、同群の観測clipは0セル (verification_report §4.6)。天井ではなくリアクタンスの説明が残る。ただし同群はRの可動域が狭い点は留保する (clip可能群: cautious, conformist)。
