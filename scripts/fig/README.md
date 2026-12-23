# scripts/fig — 論文図の再作図スクリプト

`latex/img/` の図を再生成する。図中の数値は手転記せず、付録の表とログから
読む。描画の前に `data.check()` が表⇔ログの整合を検算する。

## ファイル構成

| ファイル | 役割 |
| --- | --- |
| `common.py` | 日本語フォントの登録、配色、`save()`、概念図ヘルパ（box/arrow/label/canvas） |
| `data.py` | `latex/5a_appendix_eval.tex` の表と `logs/21_decomp_main.log` のパーサ、`check()` |
| `fig_concept.py` | 図1.1, 3.1, 4.1, 4.2（座標直書きの概念図、データなし） |
| `fig_math.py` | 図3.2, 3.3, 5.1（式と設定値から計算） |
| `fig_results.py` | 図5.3, 5.7, 5.8（表/ログの数値をプロット） |

## 実行方法

このリポジトリは `uv` 管理だが、この環境には `uv` が無いので `.venv` で実行する。

```bash
# 1本ずつ（出力先の既定は latex/img/）
FIG_OUT=/tmp/figs_new .venv/bin/python scripts/fig/fig_results.py

# 3本まとめて
for f in fig_concept fig_math fig_results; do
  FIG_OUT=/tmp/figs_new .venv/bin/python scripts/fig/$f.py
done
```

- `FIG_OUT` で出力先を差し替える（検証用）。省略時は `latex/img/`。
- `FIG_PDF=1` を付けると PDF も書き出す。
- 1本で全図を描画できる（`python scripts/fig/data.py` で検算だけでも実行可）。
- 図5.2 は `scripts/fig_sim.py` が別扱い（著者の実装 `world/build.py` +
  `run/arm.py` を使い、出力は `out/`）。

## 図 → スクリプト → 数値の出どころ

| 図 | スクリプト | 出典 |
| --- | --- | --- |
| fig1_1_problem | fig_concept.py | 座標直書き |
| fig3_1_modules | fig_concept.py | 座標直書き（α 経路の注記は本文の ablation 条件に合わせ ABL-ALPHA） |
| fig4_1_flow | fig_concept.py | 座標直書き |
| fig4_2_rng | fig_concept.py | 座標直書き |
| fig3_2_weff | fig_math.py | 3.4.4項の式と `configs/` の θ 設定 |
| fig3_3_tanh | fig_math.py | 3.4.6項の式（写像 f、κ） |
| fig5_1_persona_network | fig_math.py | 式と `configs/persona_A*.yaml`、`network.kind` |
| fig5_3_scenario1_Erate | fig_results.py | 表 `tab:s1_sweep`（CI の上下帯も表から） |
| fig5_7_scenario2 | fig_results.py | 表 `tab:s2_points` の探索列（シード0〜29） |
| fig5_8_decomposition | fig_results.py | `logs/21_decomp_main.log`（追加寄与割合は式 `1 − E_iso/E_total` で計算） |
| fig5_2_opinion_dynamics | `scripts/fig_sim.py`（別ディレクトリ） | 著者の実装の実行結果 |

`data.py` の `check()` は、表の `E_rate`⇔ログの `E_total`、`s_soc`⇔ログの
増幅割合列（丸め値）を突き合わせる。不一致なら描画前に例外を出す。

## 2026-11-02 に差し替えた4図

| 図 | 修正内容 |
| --- | --- |
| fig3_1_modules | α 経路の「Ablation 対象外（係数 α）」→「ABL-ALPHA / α = 0」（本文の ablation 条件と整合。ABL-SYS / ABL-SNS / ABL-REACT の注記はそのまま） |
| fig5_3_scenario1_Erate | (a) に95%信頼区間の帯と凡例を追加（本文5.4.5項が「帯はブートストラップ法による95%信頼区間」と約束していたが旧版になかった） |
| fig5_7_scenario2 | (b) の棒を20点の正しい W 位置に（旧版は探索の値が +0.40 ずれ、W≥0.45 にしか描かれていなかった）／`5a_appendix_eval.tex` のキャプションも3点→20点走査に更新 |
| fig5_8_decomposition | 凡例 `E_direct` → `E_iso`、(b) 縦軸「増幅割合」→「追加寄与割合」、題名・帯ラベルも「孤立効果」「追加寄与」に揃え（本文「$E_{iso}$ は直接効果ではない」との矛盾を解消） |

据え置き（版面が旧版と一致することをピクセル差分で確認済み。差分は文字の
アンチエイリアスのみ）: fig1_1, fig3_2, fig3_3, fig4_1, fig4_2, fig5_1。

スクリプトが無いので既存の画像をそのまま使う: fig5_2（`scripts/fig_sim.py` の
出力と数値が一致することを確認済み）, fig5_4, fig5_5, fig5_6, fig5_9。

## 注意

- **日本語フォント**: `~/.fonts/NotoSansCJKjp-Regular.otf` と
  `NotoSansCJKjp-Bold.otf` を登録する（`fc-list :lang=ja` からも拾う）。
  Bold が無いと `weight="bold"` が通常ウェイトに退化し、既存PNGと字形が
  揃わなくなる。その場合は `common.py` が警告を出す。
- **LaTeX 側のパス**: `latex/*.tex` の `\includegraphics` は
  `utf8-win/fig/` を指す。本リポジトリの画像は `latex/img/` にあるので、
  コンパイルする側のツリーと内容を同期すること。
- 版面（軸範囲・目盛・注記位置・図寸法）は `latex/img/` の既存PNGから逆算した
  実測値を `fig_results.py` の定数に持たせており、旧版と揃えている。
