"""scripts/sensitivity.py — 感度分析 (hive)。

実行: uv run python scripts/sensitivity.py --run k_react=0.0=runs/<id> \
        --run S=1.5=runs/<id> ...   (label=value 形式の第1=第2=パス)
  各感度変種は config 差し替えで run_expriment.py から生成した独立 run。
  本スクリプトは summary だけを読み、E(0.5)/E(1.0)/ctrl率/ABL-SYSゼロを表にする。

基準: 結論の向き (E_rate(0.5)<0、ABL-SYS で効果消失) が保たれる範囲を特定。
非単調性は同一シードで対にした差の bootstrap 信頼区間で判定する
（差の定義は d = E(0.5) - E(1.0)。非単調なら d<0）。
旧 raw JSONL (logs/raw_sens) は aggregate_sens.py で集計する（legacy）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from analysis.stats import bootstrap_paired_diff
from hive import load_manifest, load_summary, run_label
from runlog import log_header


def parse_spec(spec: str) -> tuple[str, str]:
    parts = spec.split("=", 2)
    if len(parts) != 3:
        print(f"エラー: --run は label=key=value 形式: {spec}", file=sys.stderr)
        sys.exit(2)
    return f"{parts[0]}={parts[1]}", parts[2]


def report_one(label: str, path: str, B: int, bs: int) -> None:
    manifest = load_manifest(path)
    config = manifest["config"]
    df = load_summary(path)

    none_df = df.filter((pl.col("ablation_condition") == "none")
                        & (pl.col("W").is_in([0.5, 1.0])))
    per_seed: dict[int, dict[float, float]] = {}
    for row in none_df.iter_rows(named=True):
        per_seed.setdefault(int(row["seed"]), {})[float(row["W"])] = float(row["E_rate"])
    seeds = sorted(s for s, d in per_seed.items() if 0.5 in d and 1.0 in d)
    e05 = [per_seed[s][0.5] for s in seeds]
    e10 = [per_seed[s][1.0] for s in seeds]

    w0 = df.filter((pl.col("ablation_condition") == "none") & (pl.col("W") == 0.0))
    ctrl_rate = float(w0["rate_ctrl"].mean()) if w0.height else float("nan")

    sys_rows = df.filter(pl.col("ablation_condition") == "ABL-SYS")
    if sys_rows.height:
        sys_zero = bool(((sys_rows["E_rate"] == 0.0)
                         & (sys_rows["flip_rate"] == 0.0)
                         & (sys_rows["dO_mean"] == 0.0)).all())
        sys_txt = "Y" if sys_zero else "*N*"
    else:
        sys_txt = "-"

    if not seeds:
        print(f"  {label:16s} (W=0.5/1.0 の none 行が無い)")
        return
    m05, m10 = float(np.mean(e05)), float(np.mean(e10))
    neg = m05 < 0
    pd = bootstrap_paired_diff(e05, e10, B=B, seed=bs)
    nonmono = bool(pd["significant"]) and pd["mean"] < 0
    print(f"  {label:16s} {m05:+.5f}  {m10:+.5f}  {ctrl_rate:.3f}  "
          f"{'Y' if neg else '*N*'}      {'Y' if nonmono else 'n'}       "
          f"{pd['mean']:+.5f} [{pd['lo']:+.5f},{pd['hi']:+.5f}]  {sys_txt}")


def main() -> None:
    ap = argparse.ArgumentParser(description="感度分析 (hive)")
    ap.add_argument("--run", action="append", required=True,
                    help="label=key=value 形式 (例: k_react=0.0=runs/<id>)")
    args = ap.parse_args()

    first_manifest = load_manifest(parse_spec(args.run[0])[1])
    B = int(first_manifest["config"]["metrics"]["bootstrap_B"])
    bs = int(first_manifest["config"]["metrics"]["bootstrap_seed"])

    log_header(None, "sens hive runs=" + ",".join(args.run))
    print("=" * 120)
    print("感度分析 (hive)")
    print("基準: E_rate(0.5)<0 の向き + ABL-SYS ゼロ + 非単調(対ペア差が負に有意)")
    print("=" * 120)
    print("  条件            E(0.5)    E(1.0)    ctrl率  向き負?  非単調?  d=E.5-E1.0 [95%CI]       ABL-SYSゼロ?")
    for spec in args.run:
        label, path = parse_spec(spec)
        report_one(label, path, B, bs)


if __name__ == "__main__":
    main()
