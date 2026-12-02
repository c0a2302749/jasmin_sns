"""scripts/b2_mechanism.py — B2: 非単調性の機構切り分け (主実験 mu=0.80)。

variant (それぞれ独立した hive run。config 拡張で生成):
  baseline  : 現行 (R クリップあり, theta_react は分布)
  no_clip   : model.clip_R=false。非単調が消えれば R の可動域制約が原因。
  theta05   : personas.theta_react_override=0.5。ピーク位置が theta 分布で決まるかの確認。

各 run の summary から E_rate と mean_w_eff_treat を読み、
E_rate を平均 W_eff の関数として見る。

実行: uv run python scripts/b2_mechanism.py --run-baseline runs/<id> \
        --run-noclip runs/<id2> --run-theta05 runs/<id3>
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


def report(run_dir: str, label: str) -> None:
    config = load_manifest(run_dir)["config"]
    B = int(config["metrics"]["bootstrap_B"])
    bs = int(config["metrics"]["bootstrap_seed"])

    df = load_summary(run_dir, conditions=["none"])
    df = df.filter(pl.col("W") > 0.0)
    W_grid = sorted(df["W"].unique().to_list())
    seeds = sorted(df["seed"].unique().to_list())
    clip_R = bool(config["model"]["clip_R"])
    override = config["personas"]["theta_react_override"]

    e: dict[float, list[float]] = {w: [] for w in W_grid}
    weff: dict[float, list[float]] = {w: [] for w in W_grid}
    for row in df.iter_rows(named=True):
        W = float(row["W"])
        e[W].append(float(row["E_rate"]))
        weff[W].append(float(row["mean_w_eff_treat"]))

    means = {W: float(np.mean(e[W])) for W in W_grid}
    mweff = {W: float(np.mean(weff[W])) for W in W_grid}
    peak = max(W_grid, key=lambda w: abs(means[w]))
    tail = max(W_grid)
    dec_start = None
    for a, b in zip(W_grid, W_grid[1:]):
        if b > peak and abs(means[b]) < abs(means[a]) - 1e-12:
            dec_start = b
            break
    pd = bootstrap_paired_diff(e[peak], e[tail], B=B, seed=bs)
    mono = all(abs(means[a]) <= abs(means[b]) + 1e-12 for a, b in zip(W_grid, W_grid[1:]))

    print("=" * 88)
    print(f"B2 機構切り分け: variant={label} run={run_label(run_dir)} "
          f"seeds={seeds[0]}..{seeds[-1]} ({len(seeds)}) "
          f"clip_R={clip_R} theta_react_override={override}")
    print("=" * 88)
    print("  W      E_rate      平均W_eff   |E_rate|")
    for W in W_grid:
        print(f"  {W:.2f}   {means[W]:+.5f}   {mweff[W]:.4f}     {abs(means[W]):.5f}")
    print()
    print(f"  ピーク W={peak:.2f} (|E_rate|={abs(means[peak]):.5f})  減少開始 W={dec_start}")
    print(f"  d_s(E_peak-E_tail)={pd['mean']:+.5f} 95%CI [{pd['lo']:+.5f},{pd['hi']:+.5f}] "
          f"significant={bool(pd['significant'])}")
    print(f"  全域で単調増加か: {mono}  → {'非単調なし(山が消えた)' if mono else '非単調が残る'}")
    print()
    print("  E_rate を平均 W_eff の関数として (W: meanWeff -> E_rate):")
    print("   " + "  ".join(f"{W:.2f}:{mweff[W]:.3f}->{means[W]:+.4f}" for W in W_grid))
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="B2 非単調性の機構切り分け (hive)")
    ap.add_argument("--run-baseline", default=None, help="baseline run")
    ap.add_argument("--run-noclip", default=None, help="no_clip run (clip_R=false)")
    ap.add_argument("--run-theta05", default=None, help="theta05 run (override=0.5)")
    args = ap.parse_args()

    provided = [(args.run_baseline, "baseline"),
                (args.run_noclip, "no_clip"),
                (args.run_theta05, "theta05")]
    provided = [(p, lb) for p, lb in provided if p]
    if not provided:
        print("エラー: 少なくとも1つの run を指定してください", file=sys.stderr)
        sys.exit(2)

    log_header(None, "B2 hive " + " ".join(f"{lb}={run_label(p)}" for p, lb in provided))
    for path, label in provided:
        report(path, label)


if __name__ == "__main__":
    main()
