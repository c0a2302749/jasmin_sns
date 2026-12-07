# figures/ — 構造図（PlantUML）のソース

論文の「図A.1 のツリー」の代わり、または第4章への追加に使う構造図。
描画は PlantUML（`.puml` → PNG）。概念図（fig_concept.py）とは別系統で、
こちらは**コードの import 関係と dataclass をそのまま写した図**である。

```bash
# 1本ずつ（plantuml.jar は各自用意。VS Code の PlantUML 拡張でもよい）
java -DPLANTUML_LIMIT_SIZE=8192 -jar plantuml.jar -tpng -Sdpi=120 figures/fig4_3_packages.puml
# まとめて
for f in figures/fig{4_3_packages,4_4_seq_turn,4_5_seq_experiment,4_6_classes,1_2_usecase,A_1_datamodel}.puml; do
  java -DPLANTUML_LIMIT_SIZE=8192 -jar plantuml.jar -tpng -Sdpi=120 "$f"
done
```

- `PLANTUML_LIMIT_SIZE` を上げないと、大きい図が 4096px に縮小される。
- `latex/` は git 管理外、`\includegraphics` は `utf8-win/fig/` を指す。
  コンパイルするツリーへ PNG をコピーする（`figures/fig3_1_modules.png` 等と同じ運用）。

## 図 → 置き場所 → 何を主張するか

| ファイル | 図の種類 | 置き場所（案） | ラベル（案） | 図が言うこと |
| --- | --- | --- | --- | --- |
| `fig4_3_packages.puml` | パッケージ（コンポーネント）図 | 4.2.1 項、または付録A.3.1 の図A.1（ツリー）の代わり | `fig:packages` | 依存は `config`/`rng` → `world` → `layers`/`run` → `io_`/`analysis` の一方向。`layers` の3モジュールは互いを import しない。状態配列の書き込みは `run/arm.py` の1箇所だけ |
| `fig4_4_seq_turn.puml` | シーケンス図①（1ターン） | 4.4 節（擬似コードの直後。`latex/4_implement.tex` に挿入済み） | `fig:seq_turn` | 実行部・ガバナンス・SNS・参加者の間の受け渡しとして、`W_eff` はターンの前に一度、`R` を先に計算してから新しい `R` で `O` を計算する。近傍は更新済みなら t+1、未更新なら t を読む |
| `fig4_5_seq_experiment.puml` | シーケンス図②（実験全体） | 4.2.1 項（図4.1 の隣）、または 4.5 節 | `fig:seq_experiment` | `experiment` → `build_world` → `apply_ablation` → `run_arm`（ctrl/treat）→ `metrics` → `checks` → `writer`。乱数を使う区間（`build_world` の1回）と使わない区間を色で分ける |
| `fig4_6_classes.puml` | クラス図 | 付録A.3（実装の詳細）、または 4.3 節 | `fig:classes` | `Config` / `World` / `Attrs` / `ParticipantParams`（＝参加者の固定属性）/ `ArmRecord`（＝軌跡）とレイヤ関数の関係。配列は `writeable=False` |
| `fig1_2_usecase.puml` | ユースケース図（優先度低） | 1.3 節、または第4章冒頭 | `fig:usecase` | 運営者（W の走査・レポート出力）と研究者（Ablation・前提確認・ペルソナ変更）の操作。どれも `config.load` と「同一世界での2アーム実行」を include する |
| `figA_1_datamodel.puml` | データモデル（ER）図（優先度低） | A.3.5 項 | `fig:datamodel` | 4種の Parquet（`static` / `trajectory` / `summary` / `checks`）を `seed`・`participant_id`・`turn`・`W`・`ablation_condition`・`arm` で結ぶ。`static` が `W`/`arm` を持たないことが「全アームが同じ世界を共有」の証拠 |

## LaTeX への入れ方（例）

```latex
\begin{figure}[H]
    \centering
    \includegraphics[width=0.9\linewidth]{utf8-win/fig/fig4_3_packages.png}
    \caption{パッケージの依存方向と、状態を書き込む唯一の箇所（\texttt{run/arm.py}）}
    \label{fig:packages}
\end{figure}
```

2段組（`卒論概要.tex`）では `\linewidth` ではなく `\columnwidth` を使う。
`fig4_4_seq_turn` は縦長なので、2段組なら `width=\columnwidth` でほぼ原寸になる。

## コードとの照合メモ（2026-12 時点）

- `src/layers/` の3ファイルは、いずれも `numpy` 以外を import しない
  （`participant.py` は `sns`/`governance` を、`sns.py` は `governance` を参照しない）。
  `AGENTS.md` が参照する `tests/test_imports.py` は現存しないため、図の根拠は import 文の実読。
- `Persona` というクラスは無い。ペルソナ表（YAML）は `world/persona.py` が読み、
  参加者1人分の固定属性は `ParticipantParams`（frozen）に入る。
- `Trajectory` というクラスも無い。ターン別の軌跡は `run/arm.py` の `ArmRecord`（frozen）が持ち、
  `io_/writer.py` が `TRAJECTORY_SCHEMA` で Parquet に落とす。
- `W_eff` は参加者ごと・ターンごとではなく、**1アームにつき1回**（ターンループの外）で計算する。
  `run/arm.py` が `calculate_w_eff` を呼び、以降は `W_eff[i]` を参照するだけ。
- **図の記号は擬似コードと字面を一致させる**（2026-12 の方針）。関数名（`social_signals` 等）、
  内部配列名（`O_curr` 等）、ファイル名は図に出さず、ライフラインも「実行部 / ガバナンス / SNS / 参加者」と
  本文の用語で書く。実装との対応は付録A.3（ファイル単位）とキャプションの一文に委ねる。
  旧案（図中にファイル名・関数名・引数を出した版）は `fig4_4_seq_turn_impl.puml` に残してある。
- `ctrl`（`W=0`）は Ablation 条件ごとに1回だけ実行し、`W_values` に 0.0 が含まれる場合は
  `treat ← ctrl` として再計算しない（`run/experiment.py`）。
- `S_O` / `S_R` はターン `t` の更新時にしか計算されないため、`turn = T_max` の行は NaN。
- `写像の記号`: 本文の擬似コードは `κ`、クラス図・シーケンス図はコードに合わせて `S`（`update_O` の引数）。
  同じ量であることを本文で一度断っておくとよい。
