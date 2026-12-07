# artifacts/ — 論文に出している数値と、その出典

`latex/` の本文・付録に出している数値を、CSV にしてここ1か所に置いている。
論文の表・図の数字は、**すべてこのディレクトリのファイル（またはすぐ下に書いた run/ログ）から辿れる**。
ここに無い CSV は論文に出していないので置かない。データの置き場はここだけ（以前の写し `paper_data/` は廃止して統合した）。

各 CSV は `runs/<run_id>/summary/part.parquet` の集計で、`run` 列（または下の「出典」）が元の run を指す。
run の中身と索引は `runs/README.md`。再生成のコマンドは各表の「作り方」。

## 使い方

| やりたいこと | 見るもの |
|---|---|
| 論文の表の数字を確かめたい | 下の一覧でファイルを探す → 「掲載箇所」で表・図のラベルを確認 → 「出典」の run を開く |
| 数字の元データ（1行=1 (seed, W, 条件)）が欲しい | `runs/<run_id>/summary/part.parquet`（22列）。CSV はその集計 |
| その数字をどの設定・シードで出したか知りたい | `runs/<run_id>/manifest.json`（解決済みの全設定）と `runs/README.md` |
| 数字を作り直したい | 表の「作り方」。同じ config・同じシードなら `kind="ws"` は bit-for-bit で一致する |
| どの run が論文の「正」か | 主実験は `run_20261021_214837_bbf0`（探索 0-29）/ `..._2a85`（確認 60-89） |

`_confirm` が付くファイルは確認シード（60-89）の版。探索（0-29）と対で読み、同じ傾向かを見る。

## 主実験の全行データ

主実験: `configs/main_o0_080_grid.yaml`（mu=0.80、21点 W × 5条件
`[none, ABL-SYS, ABL-SNS, ABL-ALPHA, ABL-SNS+ALPHA]`、`log_every=5`）。

| ファイル | 何のデータか | 掲載箇所 | 出典 |
|---|---|---|---|
| `schema_summary_seeds0-29_bbf0.csv` | 1行=1 (seed, W, 条件) の22列・3150行。シード別の全指標 | `4_implement.tex`（CSV の説明）、`tab:observed_share`、`tab:decomposition`、`tab:mechanism`（基準版）、`fig:scenario1_erate`、`tab:s1_sweep`、`tab:flip_by_clip`、`tab:flip_by_type`、`fig:flip_and_opinion_decline` | `run_20261021_214837_bbf0` |
| `schema_summary_seeds60-89_2a85.csv` | 同上（確認シード） | 上と同じ箇所の確認列、`tab:path_ablation` | `run_20261021_214837_2a85` |

22列目以降（`rate_init`, `rate_ctrl`, `rate_treat`, `mean_w_eff_treat`）は18列版への追記。
`hashes_bbf0_seeds0-29.json` / `hashes_2a85_seeds60-89.json` に run_id・config ハッシュ・
CSV の sha256・git commit・行数を記録している（CSV が差し替わっていないことの確認用）。

作り方: `uv run python scripts/export_schema_csv.py --run runs/run_20261021_214837_bbf0`

## 分析 CSV（本文・付録の各表）

| ファイル | 何のデータか | 掲載箇所 | 出典 | 作り方 |
|---|---|---|---|---|
| `e1_bias.csv` / `e1_bias_confirm.csv` | 事前事後比較の偏り（`D`, `Δ_obs`, 偏り率, 過大評価倍率）。16セル（`sb` × `O0`） | 5.4.2、`tab:bias_sweep`（W=0.60）、`tab:bias_sweep_w10`（W=1.00） | 16 run（`run` 列。1 run が W=0.60 と 1.00 の2行） | `scripts/e1_bias.py --run runs/<id> --csv` |
| `e2_decompose_d_ext.csv` / `e2_decompose_d_ext_confirm.csv` | 介入なしの変化 `D` の内訳（4条件、`b_scale × alpha × w_sns` の 2x2x2 飽和分解と b 効果の内訳） | 5.5.3、`tab:d_internal`、`tab:d_factorial`、`tab:d_factorial3`、`tab:d_b_decompose` | 4 run（`run` 列） | `scripts/e2_decompose_d.py --run runs/<id> --csv` |
| `e3_threshold.csv` / `e3_threshold_confirm.csv` | 二値化閾値 `θ` の走査（増幅割合 `(E_total-E_direct)/E_total`） | 5.6.1、`tab:theta_sweep` | `run_20261022_122436_a70c` / `run_20261022_123025_9d27` | `scripts/e3_threshold.py --run runs/<id> --csv` |
| `e3_near_threshold.csv` / `e3_near_threshold_confirm.csv` | 閾値近傍の参加者割合、初期→T* の閾値またぎ人数、ctrl と treat が反対側にいる割合 | 5.6.2、`tab:theta_share_near`、`app:threshold_near` | 上と同じ2 run（`trajectory/` から再集計） | `scripts/near_threshold.py --run runs/<id> --csv` |
| `e3b_sigma.csv` / `e3b_sigma_confirm.csv` | 分解の頑健性: `σ` 走査 | 付録C `tab:sigma_sweep`、`fig:decomp_robustness`(a) | 4 run（`run` 列） | `scripts/decomp_sweep.py --run label=runs/<id> --csv` |
| `e4_network.csv` / `e4_network_confirm.csv` | 分解の頑健性: `k`×`p` 走査 | 付録C `tab:network_sweep`、`fig:decomp_robustness`(b)(c) | 9 run（`run` 列） | 同上 |
| `peak_sweep.csv` / `peak_sweep_confirm.csv` | 系列ごとの `E_rate(W)`（7系列 × 20点） | 5.7.2、付録C `app:theta_sweep` | 7 run（`run` 列。nu=10 は主実験、全員0.5 は B2 の run を流用） | `scripts/peak_sweep.py --run label=runs/<id> --csv` |
| `peak_sweep_summary.csv` / `peak_sweep_summary_confirm.csv` | 系列ごとのピーク `W*`・gap・予測 `W_pred` | 同上 | 同上 | 同上（`--summary-csv`） |
| `peak_plateau.csv` / `peak_plateau_confirm.csv` | ピークの「台」（ピークの95%CI と重なる連続 W 区間） | 付録C `app:theta_sweep` | `peak_sweep*.csv` から算出（run なし） | `scripts/peak_plateau.py --csv artifacts/peak_sweep.csv --out artifacts/peak_plateau.csv` |
| `e1_bias_w1.00.md` | `e1_bias*.csv` の W=1.00 の16セルを表に書き出した控え | `tab:bias_sweep_w10`、`tab:bias_sweep_w10_confirm` | `e1_bias*.csv` | 手で転記（元は CSV） |
| `e3_theta_share_table.tex` | 上の閾値近傍 CSV から作った LaTeX 表フラグメント | `tab:theta_share_near` | `e3_threshold*.csv`、`e3_near_threshold*.csv` | 手で転記（元は CSV） |

## 数値を保証しているもの

各 CSV の「出典」の run ディレクトリに、次の4点が git 追跡下で入っている。分析はここを読むだけで、
数値を再計算しない。

- `manifest.json` — 解決済みの全設定（`clip_R`・`network.kind`・`theta_react_override` を含む）
- `summary/part.parquet` — 1行=1 (seed, W, 条件) の22列。**数値の正典**
- `checks/part.parquet` — 不変条件チェックの結果
- `report/report.md` — 自動レポート

## 論文に載っているが CSV を持たない数値

表・図の数値がログにしかないもの。run とログは残してある。

| 掲載箇所 | 出典 |
|---|---|
| RQ3・「介入効果（シナリオ1）」項（$T^*$ での $\max_i|R_i(T^*)-R_i(T^*-1)|$ の最大値と $T_{\mathrm{max}}$ 到達件数） | `run_20261021_214837_bbf0` / `run_20261021_214837_2a85`（`logs/96_convergence_check.log`、`scripts/convergence_check.py`） |
| 付録C `tab:s2_points`、`fig:scenario2_erate` | `run_20261028_141015_7d9e` / `run_20261028_141710_fb5a`（`logs/91_`, `logs/92_`） |
| 付録C `tab:sensitivity_analysis`、`fig:sensitivity_ratio` | `configs/sens_*` の22 run（`logs/67_sensitivity.log` ほか） |
| 付録C `tab:crn_effect`、`fig:crn_variance` | `run_20261021_222255_c081`（`logs/61_compare_crn.log`） |
| 付録C `tab:robustness_extra` | `configs/c2_*` の6 run（`logs/82_c2_robustness.log`） |
| 5.6 `tab:mechanism` のクリップなし版・θ 同一版 | `run_20261021_222255_7ac7` / `..._b12c` / `run_20261026_171648_7cd5`（`logs/65_b2.log`） |

## git に入れていない入力

次の2つは `.gitignore` 済みで、clone しただけの環境には無い。CSV を作り直すときだけ必要。

- `e3_near_threshold*.csv` は run の `trajectory/` を読み直して作る。該当2 run の現物は `runs/` にある。
- `peak_sweep*` の `W_pred` は `static/seed_*.parquet` の `theta_react` 経験分布を使う。

どちらも run を再実行すれば戻る（`kind="ws"` は bit-for-bit）。
