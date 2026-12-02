"""scripts/peak_sweep.py — θreact 分布の走査とピーク位置の照合 (hive)。

5.7.2項: 介入強度 W に対する |E(W)| のピーク位置が、θreact の分布の
どの特徴（集中度 ν / 平均 μ）に由来するかを、走査 run の summary から比較する。

  W*        = argmax_W |E_rate(W)| （run に含まれる W 点のうち）
  gap       = |E(W=1.00)| - |E(W*)| （正ならピークが終端より高い）
  W_pred    = 平均 W_eff の傾き 1 - 2F(W) + F(W/2) が 0 になる W
              （k=1 のとき平均 W_eff の導関数。F は θreact の分布関数、
               run の static/seed_*.parquet の theta_react の経験分布で評価）
  W_eff 実測の最大点も併記（予測式の検証）。

実行:
  uv run python scripts/peak_sweep.py \
      --run nu5=runs/<id> --run nu10=runs/<id> ... \
      [--csv artifacts/peak_sweep.csv] [--summary-csv artifacts/peak_sweep_summary.csv]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from analysis.stats import bootstrap_ci
from hive import load_manifest, load_summary, run_label
from runlog import log_header


def parse_run_arg(spec: str) -> tuple[str | None, str]:
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label, path
    return None, spec


def theta_samples(run_dir: str) -> np.ndarray:
    """run の全シードの θreact を集める (static/seed_*.parquet)。"""
    vals: list[np.ndarray] = []
    for p in sorted(Path(run_dir).glob("static/seed_*.parquet")):
        df = pl.read_parquet(p, columns=["theta_react"])
        vals.append(df["theta_react"].to_numpy())
    if not vals:
        raise SystemExit(f"エラー: {run_dir}/static/seed_*.parquet が無い")
    return np.concatenate(vals)


def slope_zero(th: np.ndarray) -> float:
    """1 - 2F(W) + F(W/2) = 0 となる最小の W を返す (経験分布 F)。

    g(W) は F が階段関数なので {θ_i} ∪ {2θ_i} でのみ跳ねる。候補点を
    昇順に評価し、初めて g(W) <= 0 となる点を解とする。
    """
    s = np.sort(th)
    n = len(s)
    F = lambda x: float(np.searchsorted(s, x, side="right")) / n  # noqa: E731

    def g(w: float) -> float:
        return 1.0 - 2.0 * F(w) + F(w / 2.0)

    cand = np.unique(np.concatenate([s, np.clip(2.0 * s, 0.0, 1.0), [0.0, 1.0]]))
    for w in cand:
        if g(float(w)) <= 0.0:
            return float(w)
    return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description="θreact 分布走査とピーク位置の照合")
    ap.add_argument("--run", action="append", required=True, help="label=path または path")
    ap.add_argument("--csv", default=None, help="W ごとの E/W_eff 表の出力先")
    ap.add_argument("--summary-csv", default=None, help="ピーク・予測の集計表の出力先")
    args = ap.parse_args()

    log_header(None, "peak_sweep runs=" + ",".join(args.run))
    print("=" * 116)
    print("θreact 分布の走査: |E_rate(W)| のピーク W* と平均 W_eff の傾き 0 の予測 W_pred")
    print("  gap = |E(W=1.00)| - |E(W*)| (正ならピークが終端より高い)")
    print("=" * 116)

    rows_w: list[dict[str, object]] = []
    rows_sum: list[dict[str, object]] = []

    for spec in args.run:
        label_opt, path = parse_run_arg(spec)
        manifest = load_manifest(path)
        cfg = manifest["config"]
        B = int(cfg["metrics"]["bootstrap_B"])
        bs = int(cfg["metrics"]["bootstrap_seed"])
        p = cfg["personas"]
        label = label_opt or run_label(path)
        seed_range = cfg["experiment"]["master_seed_start"]

        df = load_summary(path, conditions=["none"])
        df = df.filter(pl.col("W") > 0.0)
        if df.height == 0:
            print(f"[{label}] (none 条件の W>0 行が無い)", file=sys.stderr)
            continue

        th = theta_samples(path)
        w_pred = slope_zero(th)
        n_seeds = len(df["seed"].unique().to_list())

        means: dict[float, float] = {}
        weff: dict[float, float] = {}
        for W in sorted(df["W"].unique().to_list()):
            sub = df.filter(pl.col("W") == W)
            er = sub["E_rate"].to_list()
            r = bootstrap_ci(er, B=B, seed=bs)
            m_eff = float(sub["mean_w_eff_treat"].mean())
            means[W] = r["mean"]
            weff[W] = m_eff
            rows_w.append({"label": label, "run": run_label(path),
                           "nu": p["concentration_nu"], "table": p["table"],
                           "override": p["theta_react_override"], "W": W,
                           "E_rate": r["mean"], "E_rate_lo": r["lo"],
                           "E_rate_hi": r["hi"],
                           "dO_mean": float(sub["dO_mean"].mean()),
                           "mean_w_eff_treat": m_eff, "n": n_seeds,
                           "seed_start": seed_range})

        W_star = max(means, key=lambda w: abs(means[w]))
        gap = abs(means.get(1.0, float("nan"))) - abs(means[W_star])
        W_eff_star = max(weff, key=lambda w: weff[w])
        rec = {"label": label, "run": run_label(path), "nu": p["concentration_nu"],
               "table": p["table"], "override": p["theta_react_override"],
               "seed_start": seed_range, "n_seeds": n_seeds,
               "W_star": W_star, "E_star": means[W_star],
               "E_W1.0": means.get(1.0, float("nan")), "gap": gap,
               "W_pred": w_pred, "W_eff_max": W_eff_star,
               "mean_W_eff_star": weff[W_star],
               "mean_W_eff_W1.0": weff.get(1.0, float("nan")),
               "theta_mean": float(np.mean(th)), "theta_sd": float(np.std(th))}
        rows_sum.append(rec)

        print(f"\n[{label}] run={run_label(path)} nu={p['concentration_nu']} "
              f"table={p['table']} override={p['theta_react_override']} "
              f"seeds {seed_range}..{seed_range + n_seeds - 1} n={n_seeds}")
        print(f"  theta_react: mean={rec['theta_mean']:.4f} sd={rec['theta_sd']:.4f} "
              f"(n={len(th)})")
        print(f"  {'W':>5} {'E_rate':>10} {'[95%CI]':>26} {'dO_mean':>10} "
              f"{'meanW_eff':>10}")
        for W in sorted(means):
            sub = [r for r in rows_w if r["label"] == label and r["W"] == W]
            ci = sub[0]
            print(f"  {W:5.2f} {means[W]:+10.5f} "
                  f"[{ci['E_rate_lo']:+.5f},{ci['E_rate_hi']:+.5f}]"
                  f"{'':>4} {ci['dO_mean']:+10.5f} {weff[W]:10.5f}")
        print(f"  -> ピーク W*={W_star:.2f} (E={means[W_star]:+.5f})  "
              f"|E(1.00)|-|E(W*)|={gap:+.5f}")
        print(f"  -> 予測 W_pred(傾き=0)={w_pred:.4f}   "
              f"実測 meanW_eff 最大 W={W_eff_star:.2f} "
              f"(傾き0との差 {W_eff_star - w_pred:+.4f})")

    print("\n" + "=" * 116)
    print(f"{'label':16} {'nu':>6} {'override':>8} {'seeds':>6} {'W*':>5} "
          f"{'gap':>9} {'W_pred':>7} {'W_eff最大':>9}")
    for r in rows_sum:
        print(f"{r['label']:16} {r['nu']:>6} {str(r['override']):>8} "
              f"{r['seed_start']:>6} {r['W_star']:5.2f} {r['gap']:+9.5f} "
              f"{r['W_pred']:7.4f} {r['W_eff_max']:9.2f}")

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_w[0].keys()))
            w.writeheader()
            w.writerows(rows_w)
        print(f"\n-> {out} ({len(rows_w)} 行)")
    if args.summary_csv and rows_sum:
        out = Path(args.summary_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_sum[0].keys()))
            w.writeheader()
            w.writerows(rows_sum)
        print(f"-> {out} ({len(rows_sum)} 行)")


if __name__ == "__main__":
    main()
