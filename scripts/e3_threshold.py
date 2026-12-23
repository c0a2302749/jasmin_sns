"""scripts/e3_threshold.py — E3(a): 二値化閾値 theta の走査 (hive)。

docs/plan_e1_e3_20261022.md §3(a)。主実験と同じ実行から軌跡を事後読みして、
賛成率の閾値 theta を 0.3〜0.7 で走査する（再実行はしない）。

    E_total(theta)   = rate_treat(theta) - rate_ctrl(theta)   （ベースライン条件）
    E_direct(theta)  = 条件 ABL-SNS+ALPHA の E（同一定義）
    増幅分           = E_total - E_direct
    増幅割合         = 増幅分 / E_total

比較用として連続量（平均意見）の増幅割合（docs/plan の既存定義）も併記する。
T* は条件ごとに summary から取り、同じ評価時刻で ctrl/treat を比較する。

実行:
  uv run python scripts/e3_threshold.py --run runs/<id> \
      [--theta 0.3 0.4 0.5 0.6 0.7] [--w 0.5 0.6 1.0] [--csv artifacts/...]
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
from traj import load_O_at_turns

DIRECT_COND = "ABL-SNS+ALPHA"  # b_i=0 かつ alpha=0: 介入効果のみ
BASE_COND = "none"


def rate_at(o: np.ndarray, theta: float) -> float:
    """閾値 theta 以上の割合。"""
    return float(np.mean(o >= theta))


def collect(run_dir: str, condition: str, W: float, thetas: list[float],
            B: int, bs: int) -> dict[float, dict]:
    """1条件・1 W の theta ごとの E を集める。

    Returns:
        {theta: {"E": mean, "lo":..., "hi":..., "obs": mean(率) の平均, "n":  Seeds}}
    """
    df = load_summary(run_dir, conditions=[condition], w_exact=[W])
    per_theta: dict[float, list[float]] = {t: [] for t in thetas}
    obs_rate: dict[float, list[float]] = {t: [] for t in thetas}
    for row in df.sort("seed").iter_rows(named=True):
        seed = int(row["seed"])
        t_star = int(row["T_star"])
        ctrl = load_O_at_turns(run_dir, seed, condition, "ctrl", 0.0, [t_star])
        treat = load_O_at_turns(run_dir, seed, condition, "treat", W, [t_star])
        if t_star not in ctrl or t_star not in treat:
            continue
        c, t = ctrl[t_star], treat[t_star]
        for th in thetas:
            rc, rt = rate_at(c, th), rate_at(t, th)
            per_theta[th].append(rt - rc)
            obs_rate[th].append(rt - float(row["rate_init"]))
    out: dict[float, dict] = {}
    for th in thetas:
        r = bootstrap_ci(per_theta[th], B=B, seed=bs) if per_theta[th] else {
            "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
        out[th] = {"E": r["mean"], "lo": r["lo"], "hi": r["hi"],
                   "obs": float(np.mean(obs_rate[th])) if obs_rate[th] else float("nan"),
                   "n": len(per_theta[th])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E3(a) 閾値theta走査 (hive)")
    ap.add_argument("--run", required=True, help="run_id ディレクトリ (runs/<id>)")
    ap.add_argument("--theta", nargs="+", type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--w", nargs="+", type=float, default=[0.5, 0.6, 1.0])
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    manifest = load_manifest(args.run)
    cfg = manifest["config"]
    B = int(cfg["metrics"]["bootstrap_B"])
    bs = int(cfg["metrics"]["bootstrap_seed"])
    o0 = float(cfg["init_opinion"]["mean"])

    log_header(None, f"E3a run={run_label(args.run)}", run_id=run_label(args.run))
    print("=" * 112)
    print(f"E3(a): 二値化閾値 theta の走査 (O0={o0:g})")
    print(f"  E_total={BASE_COND} の E, E_direct={DIRECT_COND} の E, 増幅割合=1-E_direct/E_total")
    print("=" * 112)

    rows_out: list[dict[str, object]] = []
    for W in args.w:
        base = collect(args.run, BASE_COND, W, args.theta, B, bs)
        direct = collect(args.run, DIRECT_COND, W, args.theta, B, bs)
        df = load_summary(args.run, conditions=[BASE_COND], w_exact=[W])
        d_o_mean = float(df["dO_mean"].mean()) if df.height else float("nan")
        df_d = load_summary(args.run, conditions=[DIRECT_COND], w_exact=[W])
        d_o_direct = float(df_d["dO_mean"].mean()) if df_d.height else float("nan")
        print(f"\nW={W:.2f}  (連続量の増幅割合 = 1 - dO_mean(direct)/dO_mean(base) = "
              f"{1 - d_o_direct / d_o_mean:.4f})" if d_o_mean else f"\nW={W:.2f}")
        print(f"  {'theta':>5}  {'E_total':>9} {'E_direct':>9} {'増幅分':>9} "
              f"{'増幅割合':>9}  {'obs_rate':>9}")
        for th in args.theta:
            e_t, e_d = base[th]["E"], direct[th]["E"]
            amp = e_t - e_d
            share = amp / e_t if abs(e_t) > 1e-12 else float("nan")
            print(f"  {th:5.2f}  {e_t:+9.5f} {e_d:+9.5f} {amp:+9.5f} {share:9.4f}  "
                  f"{base[th]['obs']:+9.5f}")
            rows_out.append({"run": run_label(args.run), "W": W, "theta": th,
                             "E_total": e_t, "E_total_lo": base[th]["lo"],
                             "E_total_hi": base[th]["hi"],
                             "E_direct": e_d, "amp": amp, "amp_share": share,
                             "obs_rate": base[th]["obs"],
                             "amp_share_dO": (1 - d_o_direct / d_o_mean)
                             if d_o_mean else float("nan"),
                             "n": base[th]["n"]})

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f"\n-> {out}")


if __name__ == "__main__":
    main()
