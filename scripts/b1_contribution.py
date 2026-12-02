"""scripts/b1_contribution.py — B1: 観測変化に占める介入の寄与 (主実験 mu=0.80)。

各シードで初期 / ctrl(W=0) / treat(W*) の賛成率を run の summary から読み、
観測変化 (treat最終 - 初期) のうち E_rate (treat最終 - ctrl最終) が占める割合を出す。
残りは参加者内部と社会的影響による変化。

実行: uv run python scripts/b1_contribution.py --run runs/<run_id> --w 0.6
注: O_mean 版の参考値は summary に無いため廃止。dO_mean (treat-ctrl@T*) を添える。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from analysis.stats import bootstrap_ci
from hive import load_manifest, load_summary, run_label
from runlog import log_header


def main() -> None:
    ap = argparse.ArgumentParser(description="B1 観測変化への介入寄与 (hive)")
    ap.add_argument("--run", required=True, help="run_id ディレクトリ")
    ap.add_argument("--w", type=float, default=0.6)
    args = ap.parse_args()

    config = load_manifest(args.run)["config"]
    B = int(config["metrics"]["bootstrap_B"])
    bs = int(config["metrics"]["bootstrap_seed"])
    log_header(None, f"B1 run={run_label(args.run)} W*={args.w} B={B}")

    df = load_summary(args.run, conditions=["none"], w_exact=[args.w])
    if df.height == 0:
        print(f"エラー: W={args.w} の none 行が無い", file=sys.stderr)
        sys.exit(2)

    seeds = df["seed"].to_list()
    E = df["E_rate"].to_numpy()
    init_r = df["rate_init"].to_numpy()
    rc_r = df["rate_ctrl"].to_numpy()
    rt_r = df["rate_treat"].to_numpy()
    dO = df["dO_mean"].to_numpy()

    obs_rate = rt_r - init_r
    share = np.where(np.abs(obs_rate) > 1e-12, E / obs_rate, np.nan)

    print("=" * 96)
    print(f"B1. 観測変化への介入寄与 (hive)  run={run_label(args.run)}, W*={args.w}, "
          f"seeds={seeds[0]}..{seeds[-1]} ({len(seeds)})")
    print("=" * 96)
    print(f"  賛成率: 初期={init_r.mean():.4f}  ctrl={rc_r.mean():.4f}  treat={rt_r.mean():.4f}")
    print(f"  E_rate(平均)={E.mean():+.5f}")
    print(f"  dO_mean(treat-ctrl@T*)(平均)={dO.mean():+.5f}")
    print(f"  観測変化(treat最終-初期)={obs_rate.mean():+.4f}"
          f"  [95%CI {bootstrap_ci(list(obs_rate), B=B, seed=bs)['lo']:+.4f},"
          f"{bootstrap_ci(list(obs_rate), B=B, seed=bs)['hi']:+.4f}]")
    print(f"  寄与割合 E_rate/観測変化 = {np.nanmean(share):.4f} "
          f"(シード毎平均。95%CI {bootstrap_ci([s for s in share if s == s], B=B, seed=bs)['lo']:.4f},"
          f"{bootstrap_ci([s for s in share if s == s], B=B, seed=bs)['hi']:.4f})")
    print(f"  平均ベースの寄与 = {E.mean()/obs_rate.mean():.4f}")
    print()
    print(f"  残り {1 - E.mean()/obs_rate.mean():.4f} は参加者内部と社会的影響による変化。")


if __name__ == "__main__":
    main()
