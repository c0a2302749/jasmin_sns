# src/ — シミュレーション本体

SNS 上の意見変化を再現するためのコード本体です。トップレベルのモジュールとして
`import config`、`from run.experiment import run` のように読み込まれます
（`pyproject.toml` の `pythonpath = ["src"]`、`src/` は名前空間パッケージなので
`__init__.py` は置いていません）。

## 構成

| パス | 役割 |
|---|---|
| `config.py` | 設定 YAML を読み込み、値を検査して frozen なデータクラスに詰める。実行ID（日時＋設定ハッシュ）もここで作る。 |
| `rng.py` | マスターシードから4本の乱数ストリーム（`network`, `init`, `persona`, `order`）を導出する。乱数生成はここだけ。 |
| `world/build.py` | `build_world(config, seed)`。`network → init → persona → order` の順に乱数を消費して初期世界を組み立てる集約点。 |
| `world/network.py` | ネットワーク生成（Watts-Strogatz `ws` / 連結 ER `er` / Barabási-Albert `ba`）。 |
| `world/persona.py` | ペルソナ表から人数配分・パラメータ割り当て。`theta_react ~ Beta(...)` を生成。 |
| `world/ablation.py` | アブレーション条件（`none`, `ABL-SYS`, `ABL-SNS`, `ABL-ALPHA`, `ABL-SNS+ALPHA`, `ABL-REACT`）を適用する。 |
| `layers/participant.py` | 参加者1人の意見・リスク認知の更新処理。 |
| `layers/sns.py` | SNS 層の影響（タイムライン由来の効果）。 |
| `layers/governance.py` | ガバナンス層（システム由来の介入・効果）。 |
| `run/arm.py` | 1本のシミュレーション（統制アーム `W=0` または処置アーム）を実行する。 |
| `run/metrics.py` | 共通評価時刻 `T*` で統制・処置アームを揃えて指標を計算する。 |
| `run/checks.py` | 実行結果の不変条件チェック。 |
| `run/experiment.py` | シード × アブレーション条件 × `W` の組み合わせを回して書き出す。 |
| `io_/schema.py` | `summary` / `checks` などの列名と型の正典。 |
| `io_/writer.py` | `manifest.json`、Parquet、軌跡・静的データの書き出し。 |
| `analysis/stats.py` | 統計計算（ブートストラップなど）。 |
| `analysis/report.py` | 実行結果の自動レポート（`report/report.md`）生成。 |
| `analysis/persona_select.py` | ペルソナ表の選定補助。 |

> `io_` という名前は、Python 標準ライブラリの `io` と衝突しないようにするためのものです。
> リネームしないでください。

## 設計上の大事な約束ごと

- **乱数**: `np.random.default_rng()` を呼んでよいのは `rng.py` だけ。他の場所は `streams()` が返す
  `Generator` を受け取る。ガバナンス層・アブレーション層は乱数を消費しない。
- **世界の組み立て順**: `world/build.py` の `build_world` は
  `network → init → persona → order` の順を固定している（条件間の比較可能性のため）。
- **不変性**: `O0`, `R0`, `update_order`, 隣接配列, `Attrs` の配列は書き換え不可。
  アブレーションは `dataclasses.replace` を使い、`params` を直接書き換えない。
- **設定**: コードに既定値を持たず、`configs/*.yaml` が正典。ペルソナ表のパスは
  設定ファイルの親ディレクトリ基準で解決される。
- **スキーマ**: 列名・型は `io_/schema.py` が正典。`writer.py` / `run/metrics.py` /
  `run/checks.py` が出力するキーはここに一致させる。

## 開発のしかた

プロジェクトルートで:

```bash
uv sync
uv run pytest
```

モジュールの詳しい仕様は各ファイル先頭の docstring と `docs/` の設計メモを参照してください。
