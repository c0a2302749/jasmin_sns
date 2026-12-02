# データ保持方針 — 何を git に残すか

引継ぎのたびに「これは要るのか」を判断し直さなくて済むようにするための規約。
**迷ったらここに戻る。**

## 結論

残すのは **「`latex/` に数値として載っているデータ」と「その出典 run」** だけ。
論文に出していない探索・旧版・検証用の run / CSV / ログは、再生成できるかどうかに関係なく残さない。

## 判定規則（上から順に当てる）

1. **`latex/*.tex` が数値・表・図として使っているか**（本文・付録を問わない） → 使っていれば残す。
   - 対応する CSV は `artifacts/` に置く（`artifacts/README.md` に対応表）。
   - CSV がなく LaTeX に直接書かれている表（`tab:s2_points`、`tab:sensitivity_analysis`、
     `tab:crn_effect`、`tab:robustness_extra`）は、その数値を出した run とログを残す。
2. **その数値の出典 run か**（CSV の `run` 列、または LaTeX が `run_<id>` を名指し） → 残す。
3. **`scripts/` が実行時に読むか** → 読むなら必ず残す
   （例: `scripts/fig/data.py` は `logs/21_decomp_main.log` をパースする）。
4. **上のどれでもない** → **残さない。** 再生成できるかどうかは基準にしない。
   - 「確認用に回した」「旧版だが一応残す」「あとで見るかも」は残す理由にならない。
   - 旧版の数値が新版の一部の行と bit 一致するなら、新版だけ残す。

## どこに何を置くか

| 層 | 中身 | 置き場 | 索引 |
|---|---|---|---|
| **A. 論文のデータ** | 本文・付録の表・図の数値 | `artifacts/*.csv`（CSV があるもの）、`logs/NN_*.log`（ログにしかないもの） | `artifacts/README.md` |
| **B. 保証する記録** | A の出典 run（`manifest.json` / `summary/` / `checks/` / `report/report.md`） | `runs/<run_id>/` | `runs/README.md` |
| **C. ログ** | A の数値を出したコマンドの記録 | `logs/NN_*.log` | `logs/README.md` |
| **D. それ以外** | 論文外の探索・旧版、`trajectory/`、`static/`、`report/*.png`、`out/`、`logs/raw_*` | git 外（無視 or 削除） | — |

`artifacts/` が論文データの唯一の置き場。読み方（どの CSV が何で、どこに載っていて、どう作るか）は
`artifacts/README.md` にまとめてあるので、まずそこを開く。

## 新しくデータを足すとき

1. run を回したら `runs/README.md` の索引に1行足す（config / seed / 用途）。
2. `artifacts/` に CSV を出したら `artifacts/README.md` の表に「何のデータか・掲載箇所・出典・作り方」を足す。
   **論文で使っていない CSV は `artifacts/` に置かない。**
3. ログは `logs/NN_<内容>.log`（`NN` は 96 以降）で残し、`logs/README.md` に1行足す。
   **1行の「出力先: runs/<id>」だけのログは作らない**（run 側の `manifest.json` で辿れる）。
4. 論文で使わない探索・試行の run は消す。残すと次の人が同じ判断をやり直すことになる。

## 消したもの

削除した run / CSV / ログは git 履歴に残っている。戻したいときは削除コミットの親から取り出す:

```bash
git checkout <削除コミット>^ -- runs/<run_id>
```

run は `configs/` の YAML からも再実行できる（`kind="ws"` は bit-for-bit）。
