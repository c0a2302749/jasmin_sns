# logs/ — 実行ログの索引（保持版）

実験・検証・分析の標準出力を実行順に `NN_<内容>.log` で貯めたディレクトリ。
**生の記録であり、数値の正典ではない**。正典は `runs/<run_id>/summary/part.parquet` と
`artifacts/*.csv`。ログは「その数値をどのコマンド・どのコミットで出したか」を辿る証拠。

何を残し何を捨てるかの基準は **`docs/data_retention.md`**。ここは残っているものの索引だけ。

- 文字コード: **UTF-8**。
- ★ = `latex/*.tex` がファイル名を引用している（＝消すと論文の根拠が切れる）。
- ファイル名は**変えないこと**。`latex/5b_appendix_setup.tex`・`latex/v1.4.1.md`・
  `docs/verification_report.md` が `logs/<name>` を本文参照し、`scripts/fig/data.py` は
  `logs/21_decomp_main.log` を**実行時にパースする**。
- 追記のみ。過去のログは書き換えない（`commit=... DIRTY` も当時の作業ツリーの記録）。

## 命名規則

- `NN_<内容>[_<variant>].log` — `NN` は実行順。番号衝突が既にあるので**新規は 96 以降**。
- `_confirm` — 確認シード（60-89）側。探索（0-29）と対で読む。
- `seeds0-29` / `seeds60-89` — シード範囲を明示する版。
- 分析スクリプトは先頭に `scripts/runlog.py` のヘッダ（`commit=` / `config=` / `run_id=` /
  `uncommitted:`）を出す。**どのログがどの run を読んだかはこのヘッダで分かる**。

---

## 1. 環境構築と不具合の切り分け（2026-10-02）

経緯の文章は `docs/verification_report.md`（1〜7 節がこのログ群に対応）。

| ログ | 内容 |
|---|---|
| `01_pytest_full.log` | 着手時点の `uv run pytest` 全件（91 passed） |
| `02_stage0_attempt.log` | 段階0の実行 → `ModuleNotFoundError`。修正前の障害記録 |
| `03_diag_blockers.log` / `04_diag_after_fix.log` | 同一切因の切り分け（`LoggingConfig` の `debug_terms` 欠落 → 修正後 OK） |
| `05_stage0_C1_C4.log` ★ | 段階0 の C1–C4 実測（persona A/B、30シード）。`latex/B_appendix_setup.tex` が引用 |
| `06_verify_invariants.log` | 不変条件検証の初版（10シード。**スクリプト自身のバグを含むので判定に使わない**） |
| `07_pytest_after_fix.log` | 修正後の退行確認（91 passed） |

## 2. 不変条件・既知解・近傍不変性・陰性対照（検証）

| ログ | 実行 | 結果 |
|---|---|---|
| `08_verify_invariants_30seeds.log` | `scripts/verify_invariants.py --n-seeds 30` | 14 PASS / 0 FAIL（初回） |
| `90_verify_invariants_seeds30_20261028.log` ★ | 同上（**最終**） | `合計 14 項目: PASS 14 / FAIL 0`。付録 B の表 B.5 の出典 |
| `93_pytest_20261029.log` ★ | `uv run pytest`（2026-10-29） | `121 passed in 60.68s`。同上 |
| `14_verify_fj.log` | `scripts/verify_fj.py` | 既知解（FJ）との照合（1シード） |
| `94_verify_fj_30seeds_20261029.log` ★ | 同上 `--n-seeds 30`（W=0.2） | `worst max err over 30 seeds: 2.995e-13` / ALL PASS |
| `95_neighbor_inv_30seeds_20261029.log` ★ | `scripts/neighbor_invariance_check.py --n-seeds 30`（W=0.5） | 総合 PASS。対照（none）の max ΔO = 1.997e-01 |
| `44_negative_controls.log` ★ | `scripts/negative_controls.py`（30シード、commit `407fb51`） | C2/C4 の陰性対照。既定 b の `E(0.5)=-0.02567` `E(1.0)=-0.01633`、`T_max=500` で収束 30/30 |

`44_` の C4（`T_max` を 10・12・500 と動かす）の設計理由は `latex/B_appendix_setup.tex` の注記にある。

## 3. 設定・ペルソナ・主実験の選定

| ログ | 内容 |
|---|---|
| `41_select_persona.log` / `plan_persona.log` | `scripts/select_persona.py`。ペルソナ表 A/B/C の C1–C4 判定 |
| `17b_personab.log` | persona B の感度確認（C1 再現率 0.833） |
| `20_select_main.log` / `31_select_main_7pt.log` | `scripts/select_main_experiment.py`。主実験の W 点・条件の選定（7点版 → 最終21点） |
| `12_retest_peak.log` / `13_diagnose_beta0.log` | ピーク W の再確認、`b=0` の診断 |

## 4. 用量反応（2026-10-13）

| ログ | 内容 |
|---|---|
| `09_dose_response.log` | `scripts/analyze_dose_response.py`。Q1/Q2（W の増加と意見形状）ほか |
| `10_dose_response_persona.log` | 同上 + persona 条件（Q7） |
| `23_a6_c2c3_main.log` / `35_a6_c2c3_confirm.log` | 同上の A6/C2/C3 節（探索 / 確認） |

## 5. 主実験 grid（2026-10-21、hive 移行後）

`configs/main_o0_080_grid.yaml`（mu=0.80、21点W × 5条件、`log_every: 5`）。
探索 = `run_20261021_214837_bbf0`、確認 = `run_20261021_214837_2a85`。

| ログ | 内容 |
|---|---|
| `50_grid_runner.log` / `50_main_grid_seeds0-29.log` / `51_main_grid_seeds60-89.log` | `scripts/run_expriment.py -c configs/main_o0_080_grid.yaml -o runs`（確認は `--seed-start 60`） |
| `52_report_seeds0-29.log` / `53_report_seeds60-89.log` | `scripts/make_report.py` |
| `45b_export_schema_explore.log` / `45_export_schema_confirm.log` | `scripts/export_schema_csv.py` → `artifacts/schema_summary_seeds*_*.csv` |
| `21_decomp_main.log` ★ | `scripts/decompose_effect.py`。総効果の20点分解。**`scripts/fig/data.py` が実行時に読む**（図5.8） |
| `34_decomp_main_confirm.log` / `47_decomp_o0_05_confirm.log` | 同分解の確認側 / O0=0.5 版 |
| `60_decompose_seeds60-89.log` | 確認 run 群での分解（`--run` 指定） |
| `22_b1_main.log` / `22b_b1_main_confirm.log` / `36_b1_confirm.log` / `62_b1.log` | `scripts/b1_contribution.py`（B1: ピーク W での寄与） |
| `24_b2_baseline.log` `25_b2_noclip.log` `26_b2_theta05.log` / `37_` `38_` `39_` / `65_b2.log` | `scripts/b2_mechanism.py --run-baseline/--run-noclip/--run-theta05`（B2: 機構） |
| `66_c_robustness.log` | `scripts/c_robustness.py`（C の確認側） |
| `16_sensitivity.log` / `32_sens_main_o80.log` / `67_sensitivity.log` | `scripts/sensitivity.py --run label=key=value`（1次元感度。付録 C 図5.6） |
| `15_compare_crn.log` / `33_compare_crn_main_o80.log` / `61_compare_crn.log` | `scripts/compare_crn.py`（CRN 対 独立シード。図5.5） |
| `11_check_emaj.log` / `63_ci_emaj.log` / `64_emaj_rates.log` | `scripts/check_emaj_rates.py` / `scripts/analyze_ci_emaj.py`（賛成率の効果と CI） |
| `18_ci_mu05.log` `19_ci_mu09.log` `48_ci_o0_08.log` | 同上の CI を mu / O0 別に出したもの |
| `54_run_rest.log` | 主実験の残りを並列で流したランナー。`[start]/[done] rc=` で各 run の成否が分かる |
| `96_convergence_check.log` | `scripts/convergence_check.py --run <探索> <確認> --verify`（`--run` は1回だけ書き、run を並べる）。$T^*$ での $\max_i|R_i(T^*)-R_i(T^*-1)|$ の最大値（2.4e-5）と $T_{\mathrm{max}}$ 到達件数（0件）、条件別の $T^*$ の範囲（none 13–16/13–18、ABL-SNS+ALPHA 40–51/43–51）。RQ3・「介入効果（シナリオ1）」項の数値の出典 |

## 6. E1（事前事後比較の偏り）

`configs/e1_sb{0.0,0.5,1.0,1.5}_o0{0.5,0.7,0.8,0.9}.yaml` の16セル。探索 0-29 / 確認 60-89。

| ログ | 内容 |
|---|---|
| `70_e_configs_runner.log` | 16セル×2シード範囲の一括ランナー。`done <config> seeds=<N> -> runs/<run_id>` の対応表 |
| `72_e1_bias_explore.log` / `73_e1_bias_explore.log` | `scripts/e1_bias.py`（探索）。`73_` が最終版 |
| `74_e1_bias_confirm.log` | 同上（確認） |

成果物 `artifacts/e1_bias{,_confirm}.csv`、付録表 `artifacts/e1_bias_w1.00.md`。

## 7. E2（介入なしの変化 D の内訳）

`configs/e2_sb{0.0,1.0}_o0{0.5,0.8}.yaml` の4セル。

| ログ | 内容 |
|---|---|
| `74_e2_decompose_d_ext_seeds0-29.log` / `75_e2_decompose_d_ext_seeds60-89.log` | 4条件（`none, ABL-ALPHA, ABL-SNS, ABL-SNS+ALPHA`）での 2x2x2 飽和分解（**本文5.5.3**）→ `artifacts/e2_decompose_d_ext{,_confirm}.csv` |

4条件版の run は `run_20261026_*`。旧2条件 run（`run_20261022_*`）は 2条件版 CSV の出典として残置。

## 8. E3(a) 閾値走査 / E3(b) sigma 走査 / E4 ネットワーク走査

| ログ | 内容 |
|---|---|
| `77_e3_threshold_explore.log` / `78_e3_threshold_confirm.log` | `scripts/e3_threshold.py`（二値化閾値 θ の走査）→ `artifacts/e3_threshold{,_confirm}.csv` |
| `79_e3b_e4_runner.log` | E3(b)/E4 の一括ランナー（`done <config> -> runs/<run_id>` の対応表） |
| `80_e3b_sigma.log` / `80_e3b_sigma_confirm.log` | `scripts/decomp_sweep.py --run label=path`（σ 走査）→ `artifacts/e3b_sigma{,_confirm}.csv` |
| `80_e4_network.log` / `80_e4_network_confirm.log` | 同（k×p 走査、18 run）→ `artifacts/e4_network{,_confirm}.csv` |

## 9. 閾値近傍の分析（2026-10-26、5.6.2項）

| ログ | 内容 |
|---|---|
| `70_near_threshold_seeds0-29.log` / `71_near_threshold_seeds60-89.log` | `scripts/near_threshold.py`。E3(a) の trajectory を読み直す（**再実行しない**）→ `artifacts/e3_near_threshold{,_confirm}.csv` |

`trajectory/` は git 管理外なので、このログを再現するには E3(a) の run を再実行する必要がある。

## 10. θreact 分布の走査とピークの台（2026-10-26、5.7.2項）

| ログ | 内容 |
|---|---|
| `86_peak_sweep_seeds0-29.log` / `87_peak_sweep_seeds60-89.log` | `scripts/peak_sweep.py --run label=path`。`E_rate(W)` のピーク W*・gap・予測 W_pred → `artifacts/peak_sweep{,_confirm}.csv`, `peak_sweep_summary{,_confirm}.csv` |

`peak_plateau{,_confirm}.csv` は上記 CSV だけから `scripts/peak_plateau.py --csv ... --out ...` で作る（ログなし）。
`W_pred` は run の `static/seed_*.parquet`（git 管理外）の `theta_react` 経験分布を使う。

## 11. C2 追加確認（persona・参加者数、2026-10-22）

| ログ | 内容 |
|---|---|
| `81_c2_.log` / `81_c2_c2_{n50,n200,n500,persona_B,persona_C}.log` | `configs/c2_*.yaml`（15シード、W 0.1刻み、`none` のみ）の実行ランナー |
| `82_c2_robustness.log` | `scripts/c_robustness.py --run label=path`。ピーク W / E_rate の絶対値 / 対ペア差の CI |

2026-10-22 の再実行で persona A/B/C・N=50/200 が旧 run と数値一致し、`kind="ws"` の
bit-for-bit 再現性を確認した記録でもある。

## 12. scenario2 20点（2026-10-28、付録 C 図5.7）

| ログ | 内容 |
|---|---|
| `91_scenario20_explore.log` ★ | `configs/scenario2_20point.yaml`、seeds 0-29 → `run_20261028_141015_7d9e` |
| `92_scenario20_confirm.log` ★ | 同、seeds 60-89 → `run_20261028_141710_fb5a` |

`latex/5a_appendix_eval.tex` の該当箇所はコメントアウトされているが、
図5.7（`tab:s2_points` の探索列）がこの run を出典にしている。

---

## 新しくログを足すとき

1. 番号は **96 以降**。`NN_<内容>[_confirm].log`。
2. `uv run python scripts/<script>.py ... 2>&1 | tee logs/NN_<内容>.log` で残す。
   分析スクリプトは `runlog.py` のヘッダが自動で入るので、**`--run` を必ず渡す**（`run_id=` が記録される）。
3. **「出力先: runs/&lt;id&gt;」だけの1行ログは作らない**（run 側の `manifest.json` で辿れる）。
   一括ランナーのログは、`done <config> -> runs/<run_id>` の対応表を含む形で1本だけ残す。
4. `artifacts/` に CSV を出す場合は `artifacts/README.md` の表に追記する（run_id と sha256）。
