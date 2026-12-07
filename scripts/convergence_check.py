"""scripts/convergence_check.py — T* での R の静止と T_max 到達件数の確認。

3.5.2（評価時刻 T*）は「実装では T* で max_i|R_i(t+1)-R_i(t)| も確認する。
T_max に達した実行は、その件数を報告する」と書いている。本スクリプトは、
その2つの値を run から求める（run の実行をやり直すのではなく、R は O に
依存しないので、同じ世界・更新順序・属性で R だけを回し直す）。

  max_dR  = T* における max_i |R_i(T*) - R_i(T*-1)|（介入あり・なしの両アーム）
  n_tmax  = t_conv が None（= T_max までに収束しなかった）実行の件数

R だけの再計算が run の軌跡と一致することは --verify で trajectory/ の
保存ターン（log_every 刻み）と突き合わせて確かめる。

実行:
  uv run python scripts/convergence_check.py --run runs/<id> [--run ...] [--verify]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from config import load
from hive import load_manifest, load_summary, run_label
from layers import governance
from runlog import log_header
from traj import trajectory_path
from world.ablation import Ablation, Attrs, apply_ablation
from world.build import World, build_world

DEFAULT_CONFIG = "configs/main_o0_080_grid.yaml"
CONDITIONS = ("none", "ABL-SYS", "ABL-SNS", "ABL-ALPHA", "ABL-SNS+ALPHA")


def simulate_R(world: World, attrs: Attrs, W: float, n_turns: int) -> np.ndarray:
    """arm.py と同じ順序で R だけを n_turns ターン進め、履歴 (n_turns+1, n) を返す。

    R の更新は O に依存しない（3.5.2）ので、R の履歴は R だけで再現できる。
    Gauss-Seidel（既定）のインプレース更新をそのまま写している。
    """
    n = world.R0.size
    R = np.empty((n_turns + 1, n), dtype=np.float64)
    R[0] = world.R0
    w_eff, _ = governance.calculate_w_eff(W, attrs.theta_react, attrs.k_react)
    w_sys, w_sns, b = attrs.w_sys, attrs.w_sns, attrs.b
    neigh = world.neighbors
    for t in range(n_turns):
        cur = R[t].copy()
        for i in world.update_order[t]:
            i = int(i)
            nb = neigh[i]
            s_r = float(sum(cur[j] for j in nb) / nb.size) if nb.size else 0.0
            r_raw = w_sys[i] * w_eff[i] + w_sns[i] * s_r + b[i]
            cur[i] = 0.0 if r_raw < 0.0 else (1.0 if r_raw > 1.0 else r_raw)
        R[t + 1] = cur
    return R


def verify_against_trajectory(run_dir: str, config, seed: int, cond: str,
                              W: float, arm: str, turns: list[int]) -> float | None:
    """保存済み軌跡の R と、simulate_R の R の最大差を返す（軌跡が無ければ None）。"""
    world = build_world(config, seed)
    attrs = apply_ablation(world.params, Ablation(cond), config.model.k_react)
    path = trajectory_path(run_dir, seed, cond, arm, W)
    if not path.exists():
        return None
    R = simulate_R(world, attrs, W, max(turns))
    df = pl.read_parquet(path, columns=["turn", "participant_id", "R"])
    worst = 0.0
    for t in turns:
        sub = df.filter(pl.col("turn") == t).sort("participant_id")
        if sub.height != R.shape[1]:
            raise RuntimeError(f"軌跡の参加者数が合わない: {path} turn={t}")
        worst = max(worst, float(np.max(np.abs(sub["R"].to_numpy() - R[t]))))
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description="T* での max|ΔR| と T_max 到達件数")
    ap.add_argument("--run", nargs="+", required=True,
                    help="run_id ディレクトリ (runs/<run_id>)。複数は --run A B と並べる"
                         "（--run を2回書くと後ろの1つだけが残る）。")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--verify", action="store_true",
                    help="R だけの再計算を trajectory/ の保存ターンと突き合わせる")
    args = ap.parse_args()

    config = load(args.config)
    if config.stopping.update_mode != "gauss_seidel":
        raise SystemExit("simulate_R は既定の逐次更新（gauss_seidel）専用")
    log_header(config, f"convergence_check runs={[run_label(r) for r in args.run]}")

    rows_all: list[dict[str, object]] = []
    n_tmax_ctrl = 0
    n_ctrl = 0
    n_treat = 0
    n_treat_tmax = 0

    for run in args.run:
        man = load_manifest(run)["config"]
        got = {k: man["model"][k] for k in ("T_max", "T_min", "eps", "clip_R")}
        want = {k: getattr(config.model, k) for k in ("T_max", "T_min", "eps", "clip_R")}
        if got != want or man["network"]["n"] != config.network.n:
            raise SystemExit(f"{run} の manifest が {args.config} と一致しない: "
                             f"{got} vs {want}")
        df = load_summary(run)
        max_t = int(df["T_star"].max())
        print(f"{run_label(run)}: {df.height} 組（{2 * df.height} 実行）、"
              f"T* の範囲 {int(df['T_star'].min())}–{max_t}")
        print("  条件別 T*: " + " / ".join(
            f"{cond} {int(s['T_star'].min())}–{int(s['T_star'].max())}"
            for cond in CONDITIONS
            if (s := df.filter(pl.col("ablation_condition") == cond)).height))

        cache_world: dict[tuple[int, str], World] = {}
        cache_attrs: dict[tuple[int, str], Attrs] = {}
        cache_Rctrl: dict[tuple[int, str], np.ndarray] = {}

        for row in df.iter_rows(named=True):
            seed = int(row["seed"])
            cond = str(row["ablation_condition"])
            W = float(row["W"])
            t_star = int(row["T_star"])
            key = (seed, cond)
            if key not in cache_world:
                world = build_world(config, seed)
                attrs = apply_ablation(world.params, Ablation(cond),
                                       config.model.k_react)
                cache_world[key] = world
                cache_attrs[key] = attrs
                cache_Rctrl[key] = simulate_R(world, attrs, 0.0, max_t)
                n_ctrl += 1
                if int(row["t_conv_ctrl"]) < 0:
                    n_tmax_ctrl += 1
            attrs = cache_attrs[key]

            R_treat = simulate_R(cache_world[key], attrs, W, t_star)
            n_treat += 1
            if int(row["t_conv_treat"]) < 0:
                n_treat_tmax += 1

            d_ctrl = float(np.max(np.abs(cache_Rctrl[key][t_star]
                                         - cache_Rctrl[key][t_star - 1])))
            d_treat = float(np.max(np.abs(R_treat[t_star] - R_treat[t_star - 1])))
            rows_all.append({"run": run_label(run), "seed": seed, "W": W,
                             "condition": cond, "T_star": t_star,
                             "dR_ctrl": d_ctrl, "dR_treat": d_treat})

    if args.verify:
        print("\n[確認] R だけの再計算 vs trajectory/ の保存ターン")
        verify_worst = 0.0
        n_verified = 0
        skipped: list[str] = []
        for run in args.run:
            for seed in (0, 7):
                for cond, W, arm in (("none", 0.60, "treat"), ("none", 0.70, "treat"),
                                     ("none", 0.00, "ctrl"),
                                     ("ABL-SNS+ALPHA", 1.00, "treat")):
                    worst = verify_against_trajectory(run, config, seed, cond, W, arm,
                                                      [0, 5, 10, 15, 20])
                    if worst is None:
                        print(f"  {run_label(run)}: trajectory/ が無いため省略")
                        skipped.append(run_label(run))
                        break
                    verify_worst = max(verify_worst, worst)
                    n_verified += 1
                    print(f"  {run_label(run)} seed={seed:<3} {cond:14} W={W:.2f} "
                          f"{arm:5} max|Δ|={worst:.1e}")
        if n_verified:
            print(f"  最大差 {verify_worst:.1e}（{n_verified} 組）")
        else:
            print("  一致検証は行っていない（trajectory/ を持つ run が無い）")
        if skipped:
            print("  注: " + "、".join(sorted(set(skipped)))
                  + " は trajectory/ を保存していないため、一致検証は軌跡を持つ run のみ。"
                  "軌跡を持たない run の max|ΔR| は再計算値であり、軌跡とは突き合わせていない。")

    d = pl.DataFrame(rows_all)
    print("\n" + "=" * 96)
    print("T* での max_i|R_i(t+1)-R_i(t)|")
    print("=" * 96)
    for run in d["run"].unique(maintain_order=True).to_list():
        sub = d.filter(pl.col("run") == run)
        print(f"  {run}: 組 {sub.height}, 最大 "
              f"{max(sub['dR_ctrl'].max(), sub['dR_treat'].max()):.3e}"
              f" (ctrl {sub['dR_ctrl'].max():.3e} / treat {sub['dR_treat'].max():.3e})")
        for cond in CONDITIONS:
            s = sub.filter(pl.col("condition") == cond)
            if s.height:
                print(f"      {cond:14} 最大 "
                      f"{max(s['dR_ctrl'].max(), s['dR_treat'].max()):.3e}")
    worst_row = d.with_columns(
        pl.max_horizontal("dR_ctrl", "dR_treat").alias("dR")
    ).sort("dR", descending=True).head(1)
    print(f"\n  全体の最大 {float(worst_row['dR'][0]):.3e}  ({worst_row['run'][0]} "
          f"seed={worst_row['seed'][0]} W={worst_row['W'][0]:.2f} "
          f"{worst_row['condition'][0]})")

    print("\n" + "=" * 96)
    print("T_max 到達（t_conv = None）の件数")
    print("=" * 96)
    print(f"  介入なし {n_ctrl} 実行中 {n_tmax_ctrl} 件 / "
          f"介入あり {n_treat} 実行中 {n_treat_tmax} 件")
    tmax_row = d.sort("T_star", descending=True).head(1)
    print(f"  T* の最小 {int(d['T_star'].min())} / 最大 {int(d['T_star'].max())}"
          f" ({tmax_row['condition'][0]}, {tmax_row['run'][0]}, "
          f"W={tmax_row['W'][0]:.2f}, seed={tmax_row['seed'][0]})")
    print("  条件別 T*: " + " / ".join(
        f"{cond} {int(s['T_star'].min())}–{int(s['T_star'].max())}"
        for cond in CONDITIONS
        if (s := d.filter(pl.col("condition") == cond)).height))


if __name__ == "__main__":
    main()
