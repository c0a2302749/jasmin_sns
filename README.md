# jasmin-sns — SNS 上の意見変化をシミュレーションするプロジェクト

## これは何？

SNS（ソーシャルメディア）の上で、人々の意見がどのように広まり、割れ、あるいは
安定するのかを、コンピュータの中で再現して調べるためのシミュレーションプログラムです。

たとえば次のような問いに答えるために使います。

- 強い介入（情報発信やキャンペーン）をすると、人々の意見やリスク認知はどう変わるか
- SNS の機能（拡散・推薦など）を止めると、結果はどう変わるか
- 人の性格の違い（反応しやすさなど）や、ネットワークの形が結果にどう効くか

「介入した場合」と「介入しなかった場合」を同じ条件で並べて比べる（反実仮想比較）ことで、
介入そのものの効果を取り出します。結果は統計的に集計され、論文用の表・図の元データになります。

### 用語のやさしい説明

| 用語 | 意味 |
|---|---|
| 参加者（エージェント） | SNS を利用する人1人1人。意見 `O`（0〜1）とリスク認知 `R` を持ちます。 |
| ペルソナ | 人のタイプ。意見の動きやすさ `θ_react` などのパラメータを分布から割り当てます。 |
| ネットワーク | 誰と誰がつながっているか。WS（Watts-Strogatz）、ER、BA の形を作れます。 |
| 介入 `W` | 外部からどれだけ強く働きかけるか（0〜1）。`W=0` は介入なしです。 |
| アブレーション条件 | SNS の機能やパラメータを意図的に外した条件（`none`, `ABL-SYS`, `ABL-SNS`, `ABL-ALPHA`, `ABL-REACT` など）。効果の原因を切り分けるために使います。 |
| シード | 乱数の初期値。同じ設定・同じシードなら同じ結果が再現されます。 |
| 実行（run） | 設定ファイル1つとシード範囲をまとめて回した1回分の実験。`runs/<run_id>/` に保存されます。 |

## 必要なもの

- Python 3.12 以上
- [uv](https://docs.astral.sh/uv/)（Python のパッケージ管理ツール）

`uv` が入っていれば、Python 本体やライブラリは自動で準備されます。

## セットアップ（最初に1回だけ）

プロジェクトのフォルダで、ターミナルを開いて次を実行します。

```bash
uv sync
```

これで、実行に必要なライブラリ（numpy, scipy, networkx, polars, pyyaml, matplotlib, pytest）が
`.venv/` に入ります。

## テストを実行する

プログラムが正しく動くか確認します。

```bash
uv run pytest
```

すべて `passed` になれば OK です。特定のテストだけ回すなら
`uv run pytest tests/test_rng.py` のようにファイルを指定します。

## シミュレーションを実行する

設定ファイル（`configs/*.yaml`）を指定して実行します。

```bash
uv run python scripts/run_expriment.py -c configs/default.yaml -o runs
```

> ファイル名の `run_expriment.py` はタイプミスではなく、そのままの名前です。

主なオプション:

| オプション | 意味 |
|---|---|
| `-c`, `--config` | 使う設定ファイル（例: `configs/default.yaml`） |
| `-o`, `--out` | 出力先のフォルダ（既定: `runs`） |
| `--seed-start N` | シードの開始値を上書き（例: `60`） |
| `--n-seeds N` | シードの数を上書き（例: `1` でお試し実行） |

動作確認だけしたい場合は、`configs/quick.yaml`（小さいネットワーク・短いターン数・5シード）
を使ってください。数秒で終わります。

```bash
uv run python scripts/run_expriment.py -c configs/quick.yaml -o runs
```

> `n_seeds` は 5 以上にするのが推奨です（5 未満だと統計的信頼区間の精度が不十分なため警告が出ます）。
> `configs/default.yaml` は本番相当（100人・500ターン・30シード・4条件・5段階の W）なので、
> 全部回すと数分〜数十分かかります。お試しのときは `configs/quick.yaml` を推奨します。

### 設定ファイルについて

`configs/*.yaml` に、モデルのパラメータ・ネットワークの形・ペルソナ表・
検証する `W` の値・アブレーション条件・シード範囲などが書かれています。
コード側に既定値は持たない方針なので、**設定を変えたいときは YAML を編集するか、
新しい YAML を作ってください**。代表的な設定:

| 設定ファイル | 用途 |
|---|---|
| `configs/default.yaml` | 本番相当の標準設定（100人・500ターン・30シード） |
| `configs/quick.yaml` | 動作確認用の小さい設定（20人・50ターン・5シード） |
| `configs/main_o0_080.yaml` / `main_o0_080_grid.yaml` | 論文の主実験 |
| `configs/e1_*.yaml` 〜 `e4_*.yaml` | 論文の各分析（E1〜E4）用 |
| `configs/c2_*.yaml` | ペルソナ・参加者数などの追加確認 |

### 出力されるもの

実行すると `runs/<run_id>/` が作られます（`run_id` は日時と設定ハッシュ）。

| ファイル | 中身 |
|---|---|
| `manifest.json` | 解決済みの全設定・実行状態・ハッシュ |
| `summary/part.parquet` | 1行 = 1（シード × W × 条件）の指標一覧（22列）。数値の正典 |
| `checks/part.parquet` | 不変条件チェックの結果 |
| `report/report.md` | 自動生成されたレポート |
| `trajectory/...` | 各ターンの軌跡データ（大きいので通常は共有しません） |
| `static/seed_*.parquet` | シードごとの初期状態（ネットワーク・ペルソナなど） |

`trajectory/` と `static/` は容量が大きいので、引継ぎ用パックには入れていません。
同じ設定・同じシードで再実行すれば作り直せます。

## 分析用のスクリプトについて

もとのリポジトリの `scripts/` には、実行結果を集計して論文の表・図のもとになる CSV を作る
スクリプトが多数あります（`export_schema_csv.py`, `e1_bias.py`, `e2_decompose_d.py`,
`e3_threshold.py`, `decomp_sweep.py`, `near_threshold.py`, `peak_sweep.py`,
`c_robustness.py`, `sensitivity.py`, 作図用の `fig/` など）。

この引継ぎ用パックには、**実験を実行するための入口である `scripts/run_expriment.py` だけ**を
入れています。分析スクリプトや論文の生データ（`artifacts/`, `docs/`, `logs/`, `runs/` など）は
含めていません。同じ設定・同じシードで再実行すれば結果は再現できます。

## フォルダ構成（コア）

```
src/            本体のコード
  config.py       設定 YAML の読み込み・検証・実行ID生成
  rng.py          乱数ストリーム（4本）の生成
  world/          ネットワーク・ペルソナ・初期状態の構築、アブレーション
  layers/         参加者・SNS・ガバナンスの3層の更新処理
  run/            1回のシミュレーション実行・指標計算・チェック
  io_/            Parquet / manifest の書き出し（標準ライブラリ io と衝突しないよう io_）
  analysis/       レポート・統計
tests/          自動テスト（pytest）
scripts/        実験実行の入口（run_expriment.py）
configs/        設定 YAML の正典（ペルソナ表を含む）
runs/           実験結果の出力先（実行時に自動で作られます）
```

## 引継ぎ用パック（zip）

本当に必要な最小限のファイルだけを `jasmin_sns_handover.zip` にまとめています。
含まれるもの:

- `README.md`（このファイル）
- `pyproject.toml`, `uv.lock`, `.python-version`（環境定義）
- `src/`（`src/README.md` を含む）, `tests/`（`tests/README.md` を含む）
- `configs/` の主要な設定のみ: `default.yaml`, `quick.yaml`, `main_o0_080.yaml`,
  `main_o0_080_grid.yaml`, `persona_A.yaml`, `persona_B.yaml`, `persona_C.yaml`
- `scripts/run_expriment.py`（実験を実行するための入口）と
  `scripts/verify_fj.py`, `scripts/runlog.py`（`tests/test_remaining.py` が読み込むため）

含まれないもの（容量が大きい、再生成可能、または引継ぎに不要）:

- `.venv/`（`uv sync` で再作成）
- `configs/` のうち E1〜E4・感度分析・ロバスト性確認など主実験以外の設定
- `scripts/` の分析・作図スクリプト、`artifacts/`, `docs/`, `logs/`, `runs/`
- `latex/`, `figures/`, `out/`, `AGENTS.md`
- `.git/`, `.jj/`, キャッシュ類

受け取った人は zip を展開して、`uv sync` → `uv run pytest` で動作確認し、
`configs/default.yaml` でお試し実行すれば、すぐに試せます。
実験データは同じ設定・同じシードで再実行すればすぐに再現できます。
