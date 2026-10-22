"""scripts/regress_check.py — 回帰検査: 再実行した run の summary を保存済み CSV と突き合わせる。

コード変更 (personas.b_scale の追加など) が既存の実験数値を変えていないことを
確認するための検査。参照CSV (artifacts/) の該当行と、新 run の summary の
該当行を、文字列として1行ずつ比較する (float の表記も含む完全一致)。

実行:
  uv run python scripts/regress_check.py --run runs/<run_id> \
      --ref-csv artifacts/schema_summary_seeds0-29_bbf0.csv --w 0.5 0.6 1.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import polars as pl

from hive import load_manifest, load_summary, run_label


def _rows_as_text(df: pl.DataFrame) -> dict[tuple, str]:
    """(seed, W, cond) をキーに、行を CSV 相当の文字列として返す。"""
    out: dict[tuple, str] = {}
    for row in df.iter_rows(named=True):
        key = (int(row["seed"]), float(row["W"]), str(row["ablation_condition"]))
        out[key] = ",".join(str(v) for v in row.values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="回帰検査 (再実行 vs 保存済み CSV)")
    ap.add_argument("--run", required=True, help="再実行した run_id ディレクトリ")
    ap.add_argument("--ref-csv", required=True, help="保存済み summary CSV")
    ap.add_argument("--w", type=float, nargs="+", required=True, help="比較する W 値")
    ap.add_argument("--tol", type=float, default=0.0,
                    help="float 列の許容誤差 (0.0 = 完全一致)")
    args = ap.parse_args()

    manifest = load_manifest(args.run)
    df = load_summary(args.run, w_exact=args.w)
    if df.height == 0:
        print(f"エラー: run に該当 W の行が無い: {args.w}", file=sys.stderr)
        sys.exit(2)

    ref = pl.read_csv(args.ref_csv)
    ref = ref.filter(pl.col("W").is_in(args.w))

    new_rows = _rows_as_text(df)
    ref_rows = _rows_as_text(ref)

    missing = sorted(set(ref_rows) - set(new_rows))
    extra = sorted(set(new_rows) - set(ref_rows))
    common = sorted(set(new_rows) & set(ref_rows))

    diffs: list[tuple[tuple, str, str]] = []
    for key in common:
        if new_rows[key] != ref_rows[key]:
            diffs.append((key, ref_rows[key], new_rows[key]))

    print("=" * 100)
    print(f"回帰検査: run={run_label(args.run)} vs {Path(args.ref_csv).name}")
    print(f"  config={manifest['config'].get('source_path', '-')}  W={args.w}")
    print(f"  参照行={len(ref_rows)}  新規行={len(new_rows)}  共通={len(common)}")
    print("=" * 100)
    if missing:
        print(f"  参照にのみある行: {len(missing)} 件 (例: {missing[:3]})")
    if extra:
        print(f"  新規にのみある行: {len(extra)} 件 (例: {extra[:3]})")
    if diffs:
        print(f"  不一致: {len(diffs)} 件")
        for key, a, b in diffs[:5]:
            print(f"    key={key}\n      ref={a}\n      new={b}")
    if not missing and not extra and not diffs:
        print("  結果: 全行が完全一致 (bit 一致)")
        return
    sys.exit(1)


if __name__ == "__main__":
    main()
