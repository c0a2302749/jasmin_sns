# AGENTS.md — jasmin-sns

SNS opinion-dynamics simulation (Python >=3.12, `uv`-managed). `README.md` is empty; design truth lives in `docs/md/設計①②③*.md` and the `F-/NFR-/A-` tags cited in each module docstring.

## Commands

- Setup: `uv sync`
- All tests: `uv run pytest`
- Single file / test: `uv run pytest tests/test_rng.py`, `uv run pytest tests/test_world.py::test_F07_ablation_does_not_mutate_params`
- No lint, typecheck, CI, or pre-commit config exists — pytest is the only verification step.

## Imports

- `pyproject.toml` sets `pythonpath = ["src"]`, so imports are top-level: `import rng`, `from config import Config, load`, `from world.build import build_world`.
- `src/` has no `__init__.py` (namespace package); do not add one or switch to `from src import ...` — `tests/test_rng.py` already mixes both styles and relies on this layout.

## Architecture (`src/`)

- `config.py` — load/validate YAML into frozen dataclasses (`Config`, `ModelConfig`, ...). `run_id()` = timestamp + 4-hex config hash (hash covers `model` incl. `clip_R`, `network.kind`, `personas.theta_react_override`).
- `rng.py` — `streams(master_seed)` derives exactly 4 `Generator`s (`network`, `init`, `persona`, `order`) via `SeedSequence.spawn`.
- `world/build.py` — `build_world(config, seed)` is the aggregation point; `World` is a frozen dataclass passed downstream. Applies `personas.theta_react_override` via `dataclasses.replace` **after** persona assignment but **before** `Attrs` construction, so both `params` and `attrs` reflect it without consuming RNG.
- `world/{network,persona}.py`, `world/ablation.py` — components; `run/{arm,checks,metrics,experiment}.py`, `layers/`, `io_/{schema,writer}.py`, `analysis/` are implemented. `configs/` holds canonical YAML.
- `world/network.py` `build_neighbors(kind=...)` supports `ws` (Watts-Strogatz), `er` (connected GNP retried up to `max_tries`), `ba` (Barabasi-Albert, `m=k//2`). All take the network-stream `Generator` as `seed=`.
- `src/io/` is named `src/io_/` on purpose: a top-level `io` package shadows the stdlib `io` module and breaks `from io.writer import ...` at runtime (設計③:230 records `io_` as the pre-rename name).
- Column names and dtypes are canonical in `io_/schema.py` — `writer.py`, `run/metrics.py`, and `run/checks.py` emit dict keys that must match those schemas exactly. `SUMMARY_SCHEMA` is 22 columns (append-only); `rate_init`/`rate_ctrl`/`rate_treat`/`mean_w_eff_treat` are the last four.
- New tests: reuse the `small_config(tmp_path)` fixture in `tests/conftest.py` — it writes a minimal config + persona YAML pair.

## Hive runs (`runs/<run_id>/`) and analysis

- `scripts/run_expriment.py -c configs/<x>.yaml -o runs` writes a hive directory per run: `manifest.json`, `summary/part.parquet`, `checks/part.parquet`, `report/report.md`, plus bulk `trajectory/` and `static/` (git-ignored). `--seed-start` / `--n-seeds` override the seed range without editing the config.
- `manifest.json` embeds the full resolved config (incl. `clip_R`, `kind`, `theta_react_override`); analysis scripts read it, never recompute.
- `scripts/hive.py` is the shared loader: `load_manifest`, `load_summary` (rejects pre-22-column runs with exit 2), `run_label`.
- Analysis scripts are `--run`-based: `decompose_effect.py`, `compare_crn.py` (`--run-common`/`--run-independent`, `INDEP_OFFSET=1000`), `b1_contribution.py`, `analyze_ci_emaj.py` (`--with-persona-do` reads `trajectory/`), `check_emaj_rates.py`, `b2_mechanism.py` (`--run-baseline/--run-noclip/--run-theta05`), `c_robustness.py` (`--run label=path`, repeatable), `sensitivity.py` (`--run label=key=value`, repeatable), `export_schema_csv.py`. `aggregate_sens.py` remains for legacy `logs/raw_sens` JSONL only (those inputs were deleted on 2026-12-02, so it no longer runs).
- Trajectory layout: `trajectory/W_<W:.2f>/seed_<N>/ablation_<cond>/arm_{ctrl,treat}/part.parquet`. The ctrl arm is stored once under `W_0.00`.
- Indexes (handover): `artifacts/README.md` maps every paper CSV → what it is → LaTeX table/figure → source run → regenerate command; `runs/README.md` maps every `run_id` → config / seed range / purpose; `logs/README.md` maps every log file → script / run / config, plus the naming rules. **Do not rename or move log files** — the LaTeX and `scripts/fig/data.py` reference `logs/<name>` (the latter parses `logs/21_decomp_main.log` at runtime).
- Retention rule (handover): `docs/data_retention.md` decides what is tracked. Keep only what the LaTeX cites, what backs an `artifacts/*.csv`, or what a script reads at runtime. `trajectory/`, `static/`, `report/*.png`, `logs/raw_*`, 1-line runner logs and `out/` scratch files are ignored or deleted — do not "keep just in case".
- `artifacts/` is the single home for the data the paper shows: the CSVs the LaTeX cites, and nothing else (copies, legacy CSVs and un-cited exports live in git history only). Its `README.md` is the entry point for a new reader — what each file is, where it appears, which run backs it, how to regenerate it.

## Thesis analysis scripts (E1–E4 line of work)

- `scripts/e1_bias.py` — 事前事後比較の偏り (`D`, `Δ_obs`, 偏り率, 過大評価倍率) per `sb`/`O0` cell.
- `scripts/e2_decompose_d.py` — 介入なしの変化 `D` の内訳 (2x2: 基準リスク主効果 / `α` 主効果 / 交互作用).
- `scripts/e3_threshold.py` — 二値化閾値 `θ` の走査 (増幅割合 `E_total-E_direct` / `E_total`).
- `scripts/decomp_sweep.py` — 分解の頑健性 (E3(b) `σ` 走査 / E4 `k`×`p` 走査). `--run label=path` (複数可), `--w`, `--csv`; `--run` は同一 `--w` の run を1件にまとめ、`none`/`ABL-SNS`/`ABL-ALPHA`/`ABL-SNS+ALPHA` の4条件から `E_total`/`E_direct`/2x2/`D`/`Δ_obs`/偏り率を算出する。
- `scripts/traj.py` — 軌跡の集計 (trajectory parquet を読む唯一の補助)。
- 出力 CSV: `artifacts/e1_bias{,_confirm}.csv`, `artifacts/e2_decompose_d{,_confirm}.csv`, `artifacts/e3_threshold{,_confirm}.csv`, `artifacts/e3b_sigma{,_confirm}.csv`, `artifacts/e4_network{,_confirm}.csv`. `_confirm` は確認シード (60–89) の版。
- 設定: `configs/e1_*.yaml`, `configs/e2_*.yaml`, `configs/e3_*.yaml`, `configs/e3b_sigma{0.05,0.1,0.15,0.2}.yaml`, `configs/e4_k{2,4,10}_p{0,0.15,1}.yaml`. E3(b)/E4 は O0=0.8・`ablation_conditions` 4条件・`n_seeds: 30`・`W_values: [0.6, 1.0]`。探索 = シード0–29、確認 = 60–89 (`--seed-start`/`--n-seeds` で上書き)。
- 追加の確認（persona・参加者数）: `configs/c2_{default,persona_B,persona_C,n50,n200,n500}.yaml` = 15シード・`W` 0.1刻み・`ablation_conditions: [none]`。`scripts/c_robustness.py --run label=path` でピーク $W$ / $|E_{rate}|$ / 対ペア差のCIを出す（label に `=` を含めないこと）。2026-10-22 の再実行で persona_A/B/C・N=50/200 は旧 run と数値が一致し、`kind="ws"` の再現性（bit-for-bit）を確認した。

### 追加の実験・分析（2026-10-26）

- **E2 の拡張（5.5.3項）**: `configs/e2_*.yaml` の `ablation_conditions` を 4条件 (`none, ABL-ALPHA, ABL-SNS, ABL-SNS+ALPHA`) に拡張し、探索・確認とも再実行した（新旧 run の `none`/`ABL-ALPHA` 行は 8セルとも bit 一致を確認済み）。`scripts/e2_decompose_d.py` は 4条件が揃うと `b_scale × alpha × w_sns` の 2x2x2 飽和分解と「b 効果の内訳（孤立時 / 基準時 / うち S_R 経由 / うち alpha 経由）」を追記出力する（2条件 run でも従来どおり動く）。成果物 `artifacts/e2_decompose_d_ext{,_confirm}.csv`（旧 `artifacts/e2_decompose_d{,_confirm}.csv` は 2条件 run の記録のまま）。
- **閾値近傍の分析（5.6.2項）**: `scripts/near_threshold.py --run runs/<id> [--delta] [--theta] [--w] [--conditions] [--csv]` — T* で `|O-theta|<delta` の参加者割合、初期→T* の閾値またぎ人数、ctrl と treat が反対側にいる割合を E3(a) の run の trajectory から集計する（再実行しない）。成果物 `artifacts/e3_near_threshold{,_confirm}.csv`。
- **θreact 分布の走査（5.7.2項）**: `scripts/peak_sweep.py --run label=path`（複数, `=` でラベル）`[--csv] [--summary-csv]` — `|E_rate(W)|` のピーク $W^\ast$・gap `|E(1.0)|-|E(W*)|`・予測 $W_{pred}$（平均 $W_{eff}$ の傾き $1-2F(W)+F(W/2)=0$ の解。$F$ は run の `static/seed_*.parquet` の `theta_react` の経験分布、跳ね点 {$\theta_i$} ∪ {$2\theta_i$} を走査して求める）を並べる。成果物 `artifacts/peak_sweep{,_confirm}.csv` と `artifacts/peak_sweep_summary{,_confirm}.csv`。
- **ピークの台（5.7.2項の表）**: `scripts/peak_plateau.py --csv artifacts/peak_sweep{,_confirm}.csv --out artifacts/peak_plateau{,_confirm}.csv` — ピーク $W^\ast$（同点なら最小W）と、ピークの95%CI と重なる連続W点の区間（台）を系列ごとに求める（再実行なし・CSV読取のみ）。
- 設定: `configs/peak_nu{5,20,50}.yaml`（`concentration_nu` の走査）、`configs/peak_mu_{m010,p010}.yaml` ＋ ペルソナ表 `configs/persona_A_mu_{m010,p010}.yaml`（全型の `mu_react` を ∓/±0.10 シフト）。いずれも O0=0.8・`W_values` 0.05刻み20点・`ablation_conditions: [none]`・`log_every: 5`。**nu=10 は主実験 run（`run_20261021_214837_bbf0` / `_2a85`）、全員0.5 は `b2_theta05` の run（探索 `run_20261021_222255_b12c`、確認は新規 run）を流用**する。
- 付録表: `artifacts/e1_bias_w1.00.md` — E1 の $W=1.00$ の16セル（探索・確認）。本文の偏り率 0.187 / 約5.3倍は `s_b=1.0, O0=0.8` の行（`artifacts/e1_bias.csv`）。

## Invariants (do not break)

- **RNG**: only `rng.py` may call `np.random.default_rng()`. Everything else receives a `Generator` from `streams()`. Governance/ablation layers consume no RNG (FR-G3). `build_world` call order is fixed — `network → init → persona → order` — to keep cross-ablation comparability (NFR-2).
- **Immutability**: `O0`, `R0`, `update_order`, neighbor arrays, and all `Attrs` arrays are `writeable=False`. `apply_ablation()` must use `dataclasses.replace`, never mutate `params` — always route through it, even for `condition="none"`.
- **Config (NFR-5)**: no defaults in code; `configs/*.yaml` is canonical. Persona table path resolves relative to the config file's parent dir, not cwd (NFR-7). Validation: `S > 0` else `ConfigError` (`S > 2` = bistable warning, A3); `T_max >= 1`, `T_min <= T_max`, `eps > 0`; `k` even and `< n`; `p`, `W_values` in `[0,1]`; `max_tries >= 1`; `std >= 0`; `n_seeds >= 1` (`< 5` = warning); `master_seed_start >= 0`; malformed structure/keys/values raise `ConfigError` (never raw `KeyError`/`TypeError`/`ValueError`); `ablation_conditions` ∈ `none, ABL-SYS, ABL-SNS, ABL-ALPHA, ABL-SNS+ALPHA, ABL-REACT`; `update_mode` ∈ `gauss_seidel, jacobi`; `network.kind` ∈ `ws, er, ba` (`ba` requires `k >= 2`); `clip_R` must be bool; `theta_react_override` is null or in `[0,1]`.
- **Persona**: `share` sum must be 1 (`atol=1e-6`); headcounts use largest-remainder method; labels are `rng.shuffle`d to avoid spatial bias on the WS ring; `theta_react ~ Beta(mu*nu, (1-mu)*nu)` via `scipy.stats.beta.rvs(random_state=rng)`, clipped to `[0,1]`.
- **Network**: pass the `Generator` directly as `seed=` to `nx.connected_watts_strogatz_graph` (requires NetworkX ≥ 3.3); wrap `NetworkXError` as `NetworkGenerationError`. `kind="ws"` must reproduce legacy results bit-for-bit.
