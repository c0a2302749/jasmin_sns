"""scripts/check_emaj_rates.py — B1: E_maj=0の理由特定 (hive)。

- B1a: 主実験 run の summary から介入なし賛成率 rate_ctrl の水準を確認する
  (rate_ctrl は W に依存しないので W=0 行を使用。評価時点は pair T* (A10))。
- B1b: O0平均0.7/0.9 の変異 run で W={0.45,0.5,1.0} の E_rate/E_maj を集計し、
  E_maj が識別力を持つ適用範囲を示す (要: --run-mu07 / --run-mu09)。

実行: uv run python scripts/check_emaj_rates.py --run runs/<main_run> \
        [--run-mu07 runs/<id>] [--run-mu09 runs/<id>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from analysis.stats import summarize_emaj
from hive import load_manifest, load_summary, run_label
from runlog import log_header


def report_b1a(run_dir: str) -> None:
    df = load_summary(run_dir, conditions=["none"], w_exact=[0.0])
    rc = df["rate_ctrl"].to_numpy()
    seeds = df["seed"].to_list()
    nclip = df["n_clipped_O0"].to_numpy()
    n = int(load_manifest(run_dir)["config"]["network"]["n"])
    print("=" * 96)
    print(f"B1a. 介入なし賛成率 rate_ctrl の水準 (run={run_label(run_dir)}, pair T* 評価)")
    print("=" * 96)
    print(f"  mean(rate_ctrl)={float(np.mean(rc)):.5f}  "
          f"min={float(np.min(rc)):.3f} max={float(np.max(rc)):.3f}")
    print(f"  n_clipped_O0={int(nclip.sum())}/{len(seeds) * n} "
          f"= {float(np.mean(nclip)) / n:.5f}")
    print(f"  rate_ctrl>=0.5 のシード数: {int(np.sum(rc >= 0.5))}/{len(seeds)}")
    print(f"  rate_ctrl>=0.5 が0件なら、両アームは常に0.5の同側→E_maj=0が必然。")
    hist, edges = np.histogram(rc, bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01])
    print("  分布: " + ", ".join(f"[{lo:.1f},{hi:.1f}):{c}"
                                for (lo, hi), c in zip(zip(edges, edges[1:]), hist)))


def report_b1b(run_dir: str, mu: float) -> None:
    df = load_summary(run_dir, conditions=["none"])
    df = df.filter(pl.col("W").is_in([0.45, 0.5, 1.0]))
    n_seeds = df["seed"].n_unique()
    n = int(load_manifest(run_dir)["config"]["network"]["n"])
    clip = int(df.filter(pl.col("W") == 0.45)["n_clipped_O0"].sum())
    print(f"  mu={mu:.1f} run={run_label(run_dir)}")
    for W in (0.45, 0.5, 1.0):
        sub = df.filter(pl.col("W") == W)
        if sub.height == 0:
            print(f"  mu={mu:.1f} W={W:.2f} (行が無い)")
            continue
        em = summarize_emaj(sub["E_maj"].to_list())
        print(f"  mu={mu:.1f} W={W:.2f} E_rate={float(sub['E_rate'].mean()):+.5f} "
              f"mean(rate_ctrl)={float(sub['rate_ctrl'].mean()):.3f} "
              f"mean(rate_treat)={float(sub['rate_treat'].mean()):.3f} "
              f"E_maj: mean={em['mean']:+.3f} p(-1)={em['p_minus1']:.3f} "
              f"p(0)={em['p_0']:.3f} p(+1)={em['p_plus1']:.3f}")
    print(f"  mu={mu:.1f} n_clipped_O0={clip}/{n_seeds * n} "
          f"= {clip / (n_seeds * n):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="E_maj=0の理由: rate_ctrl水準とO0変異でのE_maj (hive)")
    ap.add_argument("--run", required=True, help="主実験 run (B1a 用)")
    ap.add_argument("--run-mu07", default=None, help="O0mean=0.7 run (B1b 用)")
    ap.add_argument("--run-mu09", default=None, help="O0mean=0.9 run (B1b 用)")
    args = ap.parse_args()

    log_header(None, f"emaj check run={run_label(args.run)}")
    report_b1a(args.run)

    print()
    print("=" * 96)
    print("B1b. O0平均0.7/0.9での E_rate / E_maj (W=0.45,0.5,1.0)")
    print("=" * 96)
    if args.run_mu07:
        report_b1b(args.run_mu07, 0.7)
    else:
        print("  (スキップ: --run-mu07 未指定)")
    if args.run_mu09:
        report_b1b(args.run_mu09, 0.9)
    else:
        print("  (スキップ: --run-mu09 未指定)")


if __name__ == "__main__":
    main()
