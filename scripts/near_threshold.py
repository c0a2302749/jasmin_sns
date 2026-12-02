"""scripts/near_threshold.py — 閾値近傍の参加者割合と閾値またぎ人数 (hive)。

5.6.2項の「増幅割合が theta=0.5 で最大」の解釈（閾値近傍に参加者が集まり、
閾値またぎが起きやすい位置に分布が寄る）を、保存済みの軌跡から検証する。
再実行はしない（E3(a) の実行と同じ run を読む）。

  frac_near = |O(T*) - theta| < delta の参加者割合 (条件 x アーム x theta x delta)
  cross     = O(initial) と O(T*) が theta をまたいだ参加者数 (ctrl = 介入なし,
              treat = 介入あり)
  switch    = T* で ctrl と treat が theta をまたいで反対側にいる参加者数
              (介入によって側が変わった人数。E_rate の分子と対応)

実行:
  uv run python scripts/near_threshold.py --run runs/<id> \
      [--delta 0.05 0.1] [--theta 0.3 0.4 0.5 0.6 0.7] [--w 0.5 0.6 1.0] \
      [--csv artifacts/e3_near_threshold.csv]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from analysis.stats import bootstrap_ci
from hive import load_manifest, load_summary, run_label
from runlog import log_header
from traj import load_O_at_turns

DEFAULT_CONDS: tuple[str, ...] = ("none", "ABL-SNS+ALPHA")
ARM_LABEL = {"ctrl": "介入なし", "treat": "介入あり"}


def crossed(o_init: np.ndarray, o_end: np.ndarray, theta: float) -> np.ndarray:
    """theta をまたいだ参加者 (初期と T* で閾値の反対側) のブール配列。"""
    return (o_init >= theta) != (o_end >= theta)


def main() -> None:
    ap = argparse.ArgumentParser(description="閾値近傍の参加者割合と閾値またぎ人数")
    ap.add_argument("--run", required=True, help="run_id ディレクトリ (runs/<run_id>)")
    ap.add_argument("--delta", nargs="+", type=float, default=[0.05, 0.1])
    ap.add_argument("--theta", nargs="+", type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--w", nargs="+", type=float, default=None,
                    help="既定: run に含まれる W (0.0 は除外)")
    ap.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDS))
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    manifest = load_manifest(args.run)
    cfg = manifest["config"]
    B = int(cfg["metrics"]["bootstrap_B"])
    bs = int(cfg["metrics"]["bootstrap_seed"])

    log_header(None, f"near_threshold run={run_label(args.run)}")
    print("=" * 116)
    print(f"閾値近傍の参加者割合と閾値またぎ: run={run_label(args.run)} "
          f"delta={args.delta} theta={args.theta}")
    print("  frac_near=|O(T*)-theta|<delta の割合 / cross=初期->T* で閾値またぎの人数 "
          "/ switch=T* で ctrl と treat が反対側の人数")
    print("=" * 116)

    df_all = load_summary(args.run, conditions=list(args.conditions))
    W_list = args.w or sorted(w for w in df_all["W"].unique().to_list() if w > 0.0)

    rows_out: list[dict[str, object]] = []
    for W in W_list:
        for cond in args.conditions:
            df = load_summary(args.run, conditions=[cond], w_exact=[W])
            if df.height == 0:
                print(f"  W={W:.2f} {cond}: (データなし)")
                continue
            # {theta: {delta: {"frac": [seed,...], "cross": [...], "switch": [...]}}}
            acc: dict[float, dict[float, dict[str, list[float]]]] = {
                th: {d: {"frac_ctrl": [], "frac_treat": [], "cross_ctrl": [],
                         "cross_treat": [], "switch": []} for d in args.delta}
                for th in args.theta}
            n_seed = 0
            for row in df.sort("seed").iter_rows(named=True):
                seed = int(row["seed"])
                t_star = int(row["T_star"])
                ctrl = load_O_at_turns(args.run, seed, cond, "ctrl", 0.0, [t_star])
                treat = load_O_at_turns(args.run, seed, cond, "treat", W, [t_star])
                init = load_O_at_turns(args.run, seed, cond, "ctrl", 0.0, [0])
                if t_star not in ctrl or t_star not in treat or 0 not in init:
                    continue
                n_seed += 1
                c, t, o0 = ctrl[t_star], treat[t_star], init[0]
                n = float(len(c))
                for th in args.theta:
                    for d in args.delta:
                        a = acc[th][d]
                        a["frac_ctrl"].append(float(np.mean(np.abs(c - th) < d)))
                        a["frac_treat"].append(float(np.mean(np.abs(t - th) < d)))
                        a["cross_ctrl"].append(float(np.count_nonzero(crossed(o0, c, th))) / n)
                        a["cross_treat"].append(float(np.count_nonzero(crossed(o0, t, th))) / n)
                        a["switch"].append(float(np.count_nonzero((c >= th) != (t >= th))) / n)

            for th in args.theta:
                for d in args.delta:
                    a = acc[th][d]
                    rec: dict[str, object] = {"run": run_label(args.run), "W": W,
                                              "condition": cond, "theta": th,
                                              "delta": d, "n": n_seed}
                    for key, vals in a.items():
                        r = bootstrap_ci(vals, B=B, seed=bs) if vals else {
                            "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
                        rec[f"{key}_mean"] = r["mean"]
                        rec[f"{key}_lo"] = r["lo"]
                        rec[f"{key}_hi"] = r["hi"]
                    rows_out.append(rec)

        # 人の目盛り: theta=0.5, delta=0.10 のみ表示
        print(f"\n  W={W:.2f}  (frac_near: |O-theta|<delta の割合, 95%CI)")
        print(f"    {'cond':16} {'theta':>5} {'delta':>5} "
              f"{'ctrl(介入なし)':>22} {'treat(介入あり)':>22}")
        for cond in args.conditions:
            for th in args.theta:
                for d in args.delta:
                    sel = [r for r in rows_out if r["W"] == W and r["condition"] == cond
                           and r["theta"] == th and r["delta"] == d]
                    if not sel:
                        continue
                    r = sel[0]
                    print(f"    {cond:16} {th:5.2f} {d:5.2f} "
                          f"{r['frac_ctrl_mean']:+.4f} [{r['frac_ctrl_lo']:+.4f},"
                          f"{r['frac_ctrl_hi']:+.4f}] "
                          f"{r['frac_treat_mean']:+.4f} [{r['frac_treat_lo']:+.4f},"
                          f"{r['frac_treat_hi']:+.4f}]")
        print(f"\n  W={W:.2f}  (cross: 初期->T* の閾値またぎ人数割合 / switch: "
              f"ctrl と treat が反対側の割合)")
        print(f"    {'cond':16} {'theta':>5} {'cross_ctrl':>10} {'cross_treat':>12} "
              f"{'switch':>10}")
        for cond in args.conditions:
            for th in args.theta:
                sel = [r for r in rows_out if r["W"] == W and r["condition"] == cond
                       and r["theta"] == th and r["delta"] == args.delta[0]]
                if not sel:
                    continue
                r = sel[0]
                print(f"    {cond:16} {th:5.2f} {r['cross_ctrl_mean']:10.4f} "
                      f"{r['cross_treat_mean']:12.4f} {r['switch_mean']:10.4f}")

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f"\n-> {out} ({len(rows_out)} 行)")


if __name__ == "__main__":
    main()
