"""scripts/c_robustness.py — C: 規模・ネットワーク種別・persona構成比のロバストネス (hive)。

各変種は config 拡張 (network.kind / network.n / personas.table) で生成した
独立した hive run。本スクリプトは run の summary を集計するだけ。

実行: uv run python scripts/c_robustness.py \
        --run N50=runs/<id> --run N200=runs/<id> --run N500=runs/<id> ...
  label=path 形式。省略した run は manifest から自動ラベル (N=.. / WS|ER|BA / persona名)。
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


def auto_label(manifest: dict) -> str:
    cfg = manifest["config"]
    table = str(cfg["personas"]["table"])
    kind = str(cfg["network"]["kind"]).upper()
    n = int(cfg["network"]["n"])
    if table != "persona_A":
        return table
    if kind != "WS":
        return kind
    return f"N={n}"


def verdict(manifest: dict, df: pl.DataFrame, label: str) -> None:
    cfg = manifest["config"]
    B = int(cfg["metrics"]["bootstrap_B"])
    bs = int(cfg["metrics"]["bootstrap_seed"])
    W_grid = sorted(df["W"].unique().to_list())
    seeds = sorted(df["seed"].unique().to_list())
    e: dict[float, list[float]] = {w: [] for w in W_grid}
    weff: dict[float, list[float]] = {w: [] for w in W_grid}
    for row in df.iter_rows(named=True):
        W = float(row["W"])
        e[W].append(float(row["E_rate"]))
        weff[W].append(float(row["mean_w_eff_treat"]))
    means = {W: float(np.mean(e[W])) for W in W_grid}
    peak = max(W_grid, key=lambda w: abs(means[w]))
    mono = all(abs(means[a]) <= abs(means[b]) + 1e-12
               for a, b in zip(W_grid, W_grid[1:]))
    pd = bootstrap_paired_diff(e[peak], e[W_grid[-1]], B=B, seed=bs)
    print(f"  {label:14s} seeds={len(seeds)} peakW={peak:.2f} |E|={abs(means[peak]):.5f}  "
          f"d(E_peak-E_tail)={pd['mean']:+.5f}[{pd['lo']:+.5f},{pd['hi']:+.5f}]  "
          f"単調={mono}  非単調={'残る' if not mono else '消える'}")
    print("       " + " ".join(f"W={w:.2f}:{means[w]:+.4f}" for w in W_grid))
    print("       平均W_eff: " + " ".join(
        f"W={w:.2f}:{float(np.mean(weff[w])):.3f}" for w in W_grid))


def parse_run_arg(spec: str) -> tuple[str | None, str]:
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label, path
    return None, spec


def main() -> None:
    ap = argparse.ArgumentParser(description="C ロバストネス (hive)")
    ap.add_argument("--run", action="append", required=True,
                    help="label=path または path (省略時 manifest から自動ラベル)")
    args = ap.parse_args()

    log_header(None, "C hive runs=" + ",".join(args.run))
    print("=" * 100)
    print("C ロバストネス (hive)")
    print("=" * 100)
    for spec in args.run:
        label_opt, path = parse_run_arg(spec)
        manifest = load_manifest(path)
        label = label_opt or auto_label(manifest)
        df = load_summary(path, conditions=["none"])
        df = df.filter(pl.col("W") > 0.0)
        if df.height == 0:
            print(f"  {label}: (none 条件の W>0 行が無い)", file=sys.stderr)
            continue
        verdict(manifest, df, label)


if __name__ == "__main__":
    main()
