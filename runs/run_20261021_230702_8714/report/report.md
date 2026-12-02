# F-16 report

seeds per cell: n=30
bootstrap: B=10000, seed=12345, percentile 95% CI

## 表1 E_rate mean [95% CI] (ablation=none)

| W | mean | lo | hi |
|---|---|---|---|
| 0 | +0.00000 | +0.00000 | +0.00000 |
| 0.5 | -0.19867 | -0.21100 | -0.18700 |
| 1 | -0.11033 | -0.12200 | -0.09867 |

## ablation 比較 (mean E_rate)

| ablation | 0 | 0.5 | 1 |
|---|---|---|---|
| none | +0.00000 | -0.19867 | -0.11033 |

## clip率 (none, treat, 全ターン, 分母=T_max*n)

| W | clip_rate |
|---|---|
| 0 | 0.00000 |
| 0.5 | 0.00928 |
| 1 | 0.01096 |

## 主張

- 逆U字型: |E_rate| は W=0.5 で最大 (-0.19867)、W=1 で -0.11033 (減衰 44.5%)。
- ABL-SYS では全Wで効果がゼロ (False)。制度的経路が効果の唯一の媒介という反実仮想の証拠。
- clip不可能群 (R_raw上限<=1: independent, reactant) のみでも山型が残り、同群の観測clipは0セル (verification_report §4.6)。天井ではなくリアクタンスの説明が残る。ただし同群はRの可動域が狭い点は留保する (clip可能群: cautious, conformist)。
