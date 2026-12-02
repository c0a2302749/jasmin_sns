# runs/ — hive 実行ディレクトリの索引

`scripts/run_expriment.py -c configs/<x>.yaml -o runs` が 1 実行ごとに作るディレクトリ。
ディレクトリ名は `run_<YYYYMMDD>_<HHMMSS>_<config hash 4桁>` で、`config hash` は
`config.run_id()` が `model`(=`clip_R` 含む)・`network.kind`・`personas.theta_react_override`
から作る。**同じ config でもシード範囲が違えば別ディレクトリになる**（例: 主実験の探索と確認）。

## 中身

| パス | 内容 | git |
|---|---|---|
| `manifest.json` | 解決済みの全設定 + status + warnings（分析はここを読む。再計算しない） | 追跡 |
| `summary/part.parquet` | 1行=1 (seed, W, 条件)。22列。正典 | 追跡 |
| `checks/part.parquet` | 不変条件チェックの結果 | 追跡 |
| `report/report.md` | 自動レポート | 追跡 |
| `trajectory/` | 軌跡（`W_<W>/seed_<N>/ablation_<cond>/arm_{ctrl,treat}/part.parquet`）。ctrl は `W_0.00` に1回だけ | 無視 |
| `static/` | 世界生成の固定情報（`theta_react` など）。`peak_sweep.py` が読む | 無視 |

`trajectory/` と `static/`、`report/*.png` は `.gitignore` 済み（PNG は `scripts/make_report.py` で再生成）。
**別マシンに引き継ぐとこの2つは失われる**ので、必要な run はコピーするか再実行する
（`kind="ws"` は bit-for-bit 再現可能）。保持・削除の判断基準は `docs/data_retention.md` を見る。

## 索引

114 run（2026-12-02 時点）。`n` = シード数、`W` = `W_values` の点数、`cond` = `ablation_conditions` の数。
シードは探索 0-29 / 確認 60-89（C 系は 15、CRN は 1000-1029）。

| run_id | config | seeds | W | cond | 用途 | status |
|---|---|---|---|---|---|---|
| `run_20261021_214837_2a85` | `main_o0_080_grid.yaml` | 60-89 | 21 | 5 | 主実験 grid (21点W×5条件) | completed |
| `run_20261021_214837_bbf0` | `main_o0_080_grid.yaml` | 0-29 | 21 | 5 | 主実験 grid (21点W×5条件) | completed |
| `run_20261021_222255_7ac7` | `b2_no_clip.yaml` | 0-29 | 21 | 1 | B2 機構 | completed |
| `run_20261021_222255_b12c` | `b2_theta05.yaml` | 0-29 | 21 | 1 | B2 機構 | completed |
| `run_20261021_222255_c081` | `crn_independent.yaml` | 1000-1029 | 21 | 1 | CRN 独立シード | completed |
| `run_20261021_225544_5234` | `sens_initmean_05.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_225544_7be1` | `sens_initmean_03.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_225725_02ed` | `sens_initmean_07.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_225725_3ca5` | `sens_initmean_085.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_225850_2a41` | `sens_S_10.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_225911_2f7e` | `sens_S_15.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_225912_f32e` | `sens_S_25.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230038_e7cc` | `sens_kreact_00.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230100_0359` | `sens_kreact_05.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230101_be65` | `sens_kreact_15.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230234_3e81` | `sens_kreact_20.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230254_bbb2` | `sens_knet_2.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230256_4e7d` | `sens_knet_6.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230436_0d2b` | `sens_knet_10.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230459_e7af` | `sens_p_000.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230504_d463` | `sens_p_005.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230638_33ec` | `sens_p_010.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230659_b454` | `sens_p_030.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230702_8714` | `sens_p_100.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230827_48b1` | `sens_std_005.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230845_6df9` | `sens_std_015.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261021_230847_9d1b` | `sens_std_020.yaml` | 0-29 | 3 | 1 | 感度分析 | completed |
| `run_20261022_122029_195e` | `e1_sb0.5_o0.5.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122029_6fa5` | `e1_sb0.0_o0.9.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122029_71a4` | `e1_sb0.0_o0.7.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122029_7e87` | `e1_sb0.0_o0.8.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122029_d16c` | `e1_sb0.0_o0.5.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122132_886c` | `e1_sb0.5_o0.7.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122132_a10f` | `e1_sb0.5_o0.8.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122133_5c8a` | `e1_sb0.5_o0.9.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122134_eebf` | `e1_sb1.0_o0.5.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122136_e8d0` | `e1_sb1.0_o0.7.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122239_3cdc` | `e1_sb1.5_o0.5.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122239_7653` | `e1_sb1.0_o0.8.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122239_d2ac` | `e1_sb1.0_o0.9.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122242_116a` | `e1_sb1.5_o0.8.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122242_e9c2` | `e1_sb1.5_o0.7.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122346_3cb8` | `e1_sb1.5_o0.9.yaml` | 0-29 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122436_a70c` | `e3a_main_o0_080.yaml` | 0-29 | 3 | 4 | E3(a) 閾値走査 | completed |
| `run_20261022_122436_cf6d` | `e1_sb0.0_o0.5.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122439_aa33` | `e1_sb0.0_o0.8.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122440_3282` | `e1_sb0.0_o0.7.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122459_9e18` | `e1_sb0.0_o0.9.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122554_1d88` | `e1_sb0.5_o0.5.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122556_c483` | `e1_sb0.5_o0.7.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122559_6412` | `e1_sb0.5_o0.8.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122616_2e9b` | `e1_sb0.5_o0.9.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122703_3868` | `e1_sb1.0_o0.5.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122706_6af8` | `e1_sb1.0_o0.7.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122710_9222` | `e1_sb1.0_o0.8.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122730_930e` | `e1_sb1.0_o0.9.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122820_4286` | `e1_sb1.5_o0.5.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122826_caca` | `e1_sb1.5_o0.7.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122829_b030` | `e1_sb1.5_o0.8.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_122846_65e9` | `e1_sb1.5_o0.9.yaml` | 60-89 | 2 | 1 | E1 事前事後比較の偏り | completed |
| `run_20261022_123025_9d27` | `e3a_main_o0_080.yaml` | 60-89 | 3 | 4 | E3(a) 閾値走査 | completed |
| `run_20261022_131237_64ef` | `e4_k10_p0.15.yaml` | 0-29 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_131237_7cfc` | `e3b_sigma0.15.yaml` | 0-29 | 2 | 4 | E3(b) sigma 走査 | completed |
| `run_20261022_131237_802a` | `e3b_sigma0.05.yaml` | 0-29 | 2 | 4 | E3(b) sigma 走査 | completed |
| `run_20261022_131237_ed12` | `e3b_sigma0.2.yaml` | 0-29 | 2 | 4 | E3(b) sigma 走査 | completed |
| `run_20261022_131237_f938` | `e3b_sigma0.1.yaml` | 0-29 | 2 | 4 | E3(b) sigma 走査 | completed |
| `run_20261022_131716_a1ca` | `e4_k10_p0.yaml` | 0-29 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_131717_3fb6` | `e4_k10_p1.yaml` | 0-29 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_131718_1287` | `e4_k2_p0.yaml` | 0-29 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_131718_3f97` | `e4_k2_p0.15.yaml` | 0-29 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_131720_7cac` | `e4_k2_p1.yaml` | 0-29 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_132206_7979` | `e4_k4_p0.yaml` | 0-29 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_132206_f938` | `e4_k4_p0.15.yaml` | 0-29 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_132207_8c1b` | `e4_k4_p1.yaml` | 0-29 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_132211_93be` | `e3b_sigma0.05.yaml` | 60-89 | 2 | 4 | E3(b) sigma 走査 | completed |
| `run_20261022_132215_aef5` | `e3b_sigma0.1.yaml` | 60-89 | 2 | 4 | E3(b) sigma 走査 | completed |
| `run_20261022_132659_9196` | `e3b_sigma0.15.yaml` | 60-89 | 2 | 4 | E3(b) sigma 走査 | completed |
| `run_20261022_132702_b11e` | `e3b_sigma0.2.yaml` | 60-89 | 2 | 4 | E3(b) sigma 走査 | completed |
| `run_20261022_132703_f55f` | `e4_k10_p0.15.yaml` | 60-89 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_132706_b8d9` | `e4_k10_p0.yaml` | 60-89 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_132710_9fa2` | `e4_k10_p1.yaml` | 60-89 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_133153_30aa` | `e4_k2_p0.15.yaml` | 60-89 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_133157_90c2` | `e4_k2_p0.yaml` | 60-89 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_133158_e329` | `e4_k2_p1.yaml` | 60-89 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_133159_aef5` | `e4_k4_p0.15.yaml` | 60-89 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_133206_bd99` | `e4_k4_p0.yaml` | 60-89 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_133647_e3bf` | `e4_k4_p1.yaml` | 60-89 | 2 | 4 | E4 k×p 走査 | completed |
| `run_20261022_162737_f26b` | `c2_default.yaml` | 0-14 | 11 | 1 | C2 追加確認 (persona/N) | completed |
| `run_20261022_163125_07cb` | `c2_persona_C.yaml` | 0-14 | 11 | 1 | C2 追加確認 (persona/N) | completed |
| `run_20261022_163125_6cca` | `c2_n500.yaml` | 0-14 | 11 | 1 | C2 追加確認 (persona/N) | completed |
| `run_20261022_163125_7a71` | `c2_n200.yaml` | 0-14 | 11 | 1 | C2 追加確認 (persona/N) | completed |
| `run_20261022_163125_b04e` | `c2_persona_B.yaml` | 0-14 | 11 | 1 | C2 追加確認 (persona/N) | completed |
| `run_20261022_163125_dcc9` | `c2_n50.yaml` | 0-14 | 11 | 1 | C2 追加確認 (persona/N) | completed |
| `run_20261026_165332_3169` | `e2_sb1.0_o0.8.yaml` | 0-29 | 1 | 4 | E2 D の内訳 | completed |
| `run_20261026_165556_341f` | `e2_sb0.0_o0.8.yaml` | 0-29 | 1 | 4 | E2 D の内訳 | completed |
| `run_20261026_165556_a8ef` | `e2_sb1.0_o0.8.yaml` | 60-89 | 1 | 4 | E2 D の内訳 | completed |
| `run_20261026_165709_a871` | `e2_sb0.0_o0.8.yaml` | 60-89 | 1 | 4 | E2 D の内訳 | completed |
| `run_20261026_165710_0ea4` | `e2_sb1.0_o0.5.yaml` | 0-29 | 1 | 4 | E2 D の内訳 | completed |
| `run_20261026_165824_1f5f` | `e2_sb1.0_o0.5.yaml` | 60-89 | 1 | 4 | E2 D の内訳 | completed |
| `run_20261026_165825_5e3c` | `e2_sb0.0_o0.5.yaml` | 0-29 | 1 | 4 | E2 D の内訳 | completed |
| `run_20261026_165940_fb5c` | `e2_sb0.0_o0.5.yaml` | 60-89 | 1 | 4 | E2 D の内訳 | completed |
| `run_20261026_170501_03cf` | `peak_nu50.yaml` | 0-29 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261026_170501_59d5` | `peak_nu5.yaml` | 0-29 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261026_170501_7db5` | `peak_mu_p010.yaml` | 0-29 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261026_171047_7eee` | `peak_nu50.yaml` | 60-89 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261026_171049_3512` | `peak_mu_p010.yaml` | 60-89 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261026_171052_2436` | `peak_nu5.yaml` | 60-89 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261026_171648_7cd5` | `b2_theta05.yaml` | 60-89 | 21 | 1 | B2 機構 | completed |
| `run_20261026_171653_6c2b` | `peak_mu_m010.yaml` | 0-29 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261026_171658_4135` | `peak_nu20.yaml` | 0-29 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261026_172321_ae2d` | `peak_mu_m010.yaml` | 60-89 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261026_172323_541b` | `peak_nu20.yaml` | 60-89 | 20 | 1 | 5.7.2 theta_react 分布走査 | completed |
| `run_20261028_141015_7d9e` | `scenario2_20point.yaml` | 0-29 | 20 | 1 | scenario2 20点 | completed |
| `run_20261028_141710_fb5a` | `scenario2_20point.yaml` | 60-89 | 20 | 1 | scenario2 20点 | completed |

## 再生成

この索引は `manifest.json` から機械的に作れる（run を追加したら作り直す）:

```bash
uv run python - <<'EOF'
import json, pathlib
for d in sorted(pathlib.Path("runs").iterdir()):
    if not d.is_dir(): continue
    j = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    c, ex = j["config"], j["config"]["experiment"]
    print(d.name, pathlib.Path(str(c.get("source_path",""))).name,
          f"{ex['master_seed_start']}-{ex['master_seed_start']+ex['n_seeds']-1}",
          len(ex.get("W_values") or []), len(ex.get("ablation_conditions") or []), j["status"])
EOF
```

## どの run が「正」か

- 主実験（本文の数値）: 探索 `run_20261021_214837_bbf0` / 確認 `run_20261021_214837_2a85`
  （`configs/main_o0_080_grid.yaml`、21点W・5条件）。CSV は `artifacts/README.md` を参照。
- E1–E4: 各 config の `0-29` が探索、`60-89` が確認。成果物は `artifacts/e*_{,confirm}.csv`。
- E2 は4条件版（`run_20261026_*` の 8 run）が正。2条件版は使わない。
- 付録 `tab:robustness_extra` は `c2_*`（15シード）が正。
- ここに載っていない run は索引に要らない（判断基準は `docs/data_retention.md`）。
  論文のどの数値に効いているかは `artifacts/README.md` の「出典」列で引く。
