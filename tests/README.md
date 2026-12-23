# tests/ — 自動テスト

`pytest` で動く自動テストです。プロジェクトルートで次を実行します。

```bash
uv run pytest
```

特定のファイル・テストだけを実行する場合:

```bash
uv run pytest tests/test_rng.py
uv run pytest tests/test_world.py::test_F07_ablation_does_not_mutate_params
```

`pyproject.toml` に `pythonpath = ["src"]` が設定されているため、`import config` のように
トップレベル名で `src/` のモジュールを読み込めます。

## 共通フィクスチャ（`conftest.py`）

- `small_config` — 一時ディレクトリに最小構成の設定 YAML とペルソナ表を書き出して
  `config.load()` した `Config` を返すフィクスチャ。新しいテストはこれを使うと
  小さな参加者数・短い `T_max` で高速に回せます。

## テストファイル一覧

| ファイル | 対象 |
|---|---|
| `test_config.py` | 設定の読み込み・検証・エラー処理・`run_id` の一貫性 |
| `test_rng.py` | 4本の乱数ストリームの再現性と独立性 |
| `test_world.py` | ネットワーク・ペルソナ・初期意見・アブレーションの構築と不変性 |
| `test_layers.py` | `layers/*` の更新処理（純粋関数としての振る舞い） |
| `test_arm.py` | 1アーム実行（`run/arm.py`）の動作 |
| `test_pair.py` | 統制・処置ペアの指標計算と不変条件チェック |
| `test_experiment.py` | `experiment.run` と hive 出力（manifest / summary / checks / 間引き）の smoke テスト |
| `test_invariants.py` | 決定論性とアーキテクチャ上の不変条件（乱数の使い方、不変性、比較可能性など） |
| `test_analysis.py` | 統計計算とレポート生成 |
| `test_remaining.py` | 残課題（CI 対検定・FJ・単調性・型別効果など）の回帰テスト |

テストを通すことが唯一の検証基準です。変更後は必ず `uv run pytest` を回してください。
