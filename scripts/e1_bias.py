"""scripts/e1_bias.py — E1: 事前事後比較の偏りの仮定依存 (hive)。

docs/plan_e1_e3_20261022.md §1。基準リスクのスケール s_b (personas.b_scale) と
初期意見の平均 O_0 を動かしながら、

    E(W)  = Y(W) - Y(0)          （介入効果。反実仮想比較）
    D     = Y(0) - Y_initial      （介入なしでも生じる変化）
    Δ_obs = E(W) + D              （介入ありで観測される事前事後差）

を、率 (二値化賛成率) と連続量 (平均意見) の両方で求める。
D の連続量は summary に無いため、介入なしアームの軌跡を T* で読む。

割合 E/Δ_obs は分母が小さいセルで発散するため、D の絶対量を主役とし、
割合は補助として表示する（分母 0.1 未満のセルは * を付す）。

実行:
  uv run python scripts/e1_bias.py --run sb0.0_o0.5=runs/<id> --run ... \
      [--csv artifacts/e1_bias.csv]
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

SHARE_FLOOR = 0.1  # 割合を報告する最小 |Δ_obs|


def parse_run_arg(spec: str) -> tuple[str | None, str]:
    """label=path 形式を解析する（label 省略時は manifest から自動ラベル）。"""
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label, path
    return None, spec


def auto_label(manifest: dict) -> str:
    """manifest からセル名を自動生成する。"""
    cfg = manifest["config"]
    sb = float(cfg["personas"]["b_scale"])
    o0 = float(cfg["init_opinion"]["mean"])
    return f"sb{sb:g}_o0{o0:g}"


def cell_metrics(run_dir: str, df: pl.DataFrame, W: float,
                 B: int, bs: int, t_max: int, n_participants: int) -> dict[str, object]:
    """1セル（1条件・1 W）の匯総値を返す。"""
    rows = df.filter(pl.col("W") == W).sort("seed")
    e_rate: list[float] = []
    d_rate: list[float] = []
    obs_rate: list[float] = []
    share_rate: list[float] = []
    e_cont: list[float] = []
    d_cont: list[float] = []
    obs_cont: list[float] = []
    share_cont: list[float] = []
    clip: list[float] = []
    clip_treat: list[float] = []
    n = int(rows["seed"].n_unique())

    for row in rows.iter_rows(named=True):
        seed = int(row["seed"])
        t_star = int(row["T_star"])
        e = float(row["E_rate"])
        r_init = float(row["rate_init"])
        r_ctrl = float(row["rate_ctrl"])
        r_treat = float(row["rate_treat"])
        d_o = float(row["dO_mean"])

        obs = r_treat - r_init
        e_rate.append(e)
        d_rate.append(r_ctrl - r_init)
        obs_rate.append(obs)
        share_rate.append(e / obs if abs(obs) > 1e-12 else float("nan"))
        e_cont.append(d_o)

        # 介入なしアームの軌跡から連続量の D を得る（turn 0 = 初期意見）
        turns = load_O_at_turns(run_dir, seed, "none", "ctrl", 0.0, [0, t_star])
        if 0 not in turns or t_star not in turns:
            continue
        d_c = float(np.mean(turns[t_star]) - np.mean(turns[0]))
        d_cont.append(d_c)
        obs_c = d_o + d_c
        obs_cont.append(obs_c)
        share_cont.append(d_o / obs_c if abs(obs_c) > 1e-12 else float("nan"))

        # R クリップ率 (C2 の指標、分母 T_max x n)
        clip.append(float(row["n_clipped_R_ctrl"]) / (t_max * n_participants))
        clip_treat.append(float(row["n_clipped_R_treat"]) / (t_max * n_participants))

    def ci(vals: list[float]) -> tuple[float, float, float]:
        if not vals:
            return (float("nan"),) * 3
        r = bootstrap_ci(vals, B=B, seed=bs)
        return (r["mean"], r["lo"], r["hi"])

    def mean(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else float("nan")

    def rmean(vals: list[float]) -> float:
        vals = [v for v in vals if v == v]
        return float(np.mean(vals)) if vals else float("nan")

    e_m, e_lo, e_hi = ci(e_rate)
    d_m, d_lo, d_hi = ci(d_rate)
    o_m, o_lo, o_hi = ci(obs_rate)
    s_m, s_lo, s_hi = ci([v for v in share_rate if v == v])
    ec_m = mean(e_cont)
    dc_m = mean(d_cont)
    oc_m = mean(obs_cont)
    sc_m = rmean(share_cont)
    clip_m = mean(clip)
    clip_t_m = mean(clip_treat)

    return {
        "n": n,
        "E_rate": e_m, "E_rate_lo": e_lo, "E_rate_hi": e_hi,
        "D_rate": d_m, "D_rate_lo": d_lo, "D_rate_hi": d_hi,
        "obs_rate": o_m, "obs_rate_lo": o_lo, "obs_rate_hi": o_hi,
        "share_rate": s_m, "share_rate_lo": s_lo, "share_rate_hi": s_hi,
        "E_cont": ec_m, "D_cont": dc_m, "obs_cont": oc_m, "share_cont": sc_m,
        "share_rate_ratio_of_means": (e_m / o_m) if abs(o_m) > 1e-12 else float("nan"),
        "overestimation_rate": (o_m / e_m) if abs(e_m) > 1e-12 else float("nan"),
        "overestimation_cont": (oc_m / ec_m) if abs(ec_m) > 1e-12 else float("nan"),
        "clip_rate_ctrl": clip_m,
        "clip_rate_treat": clip_t_m,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="E1 偏りの仮定依存 (hive)")
    ap.add_argument("--run", action="append", required=True, help="label=path または path")
    ap.add_argument("--csv", default=None, help="結果をCSVで出力するパス")
    args = ap.parse_args()

    log_header(None, "E1 runs=" + ",".join(args.run))
    print("=" * 118)
    print("E1: 事前事後比較の偏りの仮定依存")
    print("  E=介入効果(反実仮想), D=介入なしの変化, Δ_obs=E+D")
    print("  割合は分母が小さいセルで発散するため D の絶対量が主役 (分母<0.1 は *)")
    print("=" * 118)

    rows_out: list[dict[str, object]] = []
    for spec in args.run:
        label_opt, path = parse_run_arg(spec)
        manifest = load_manifest(path)
        label = label_opt or auto_label(manifest)
        cfg = manifest["config"]
        B = int(cfg["metrics"]["bootstrap_B"])
        bs = int(cfg["metrics"]["bootstrap_seed"])
        sb = float(cfg["personas"]["b_scale"])
        o0 = float(cfg["init_opinion"]["mean"])
        t_max = int(cfg["model"]["T_max"])
        n_participants = int(cfg["network"]["n"])

        df = load_summary(path, conditions=["none"])
        W_list = sorted(w for w in df["W"].unique().to_list() if w > 0.0)
        seed_range = f"{int(df['seed'].min())}-{int(df['seed'].max())}"
        print(f"\n[{label}] sb={sb:g} O0={o0:g} seeds={seed_range} "
              f"run={run_label(path)}")
        print(f"  {'W':>5}  {'E_rate':>9} {'D_rate':>9} {'obs_rate':>9} {'割合':>7} "
              f"{'過大評価':>8}  {'E_cont':>9} {'D_cont':>9} {'obs_cont':>9} {'割合':>7}  "
              f"{'clipT':>7}")
        for W in W_list:
            m = cell_metrics(path, df, W, B, bs, t_max, n_participants)
            flag = "*" if abs(float(m["obs_rate"])) < SHARE_FLOOR else " "
            print(f"  {W:5.2f}  {m['E_rate']:+9.5f} {m['D_rate']:+9.5f} "
                  f"{m['obs_rate']:+9.5f} {m['share_rate']:6.3f}{flag} "
                  f"{m['overestimation_rate']:8.2f}  "
                  f"{m['E_cont']:+9.5f} {m['D_cont']:+9.5f} {m['obs_cont']:+9.5f} "
                  f"{m['share_cont']:6.3f}  {m['clip_rate_treat']:7.4f}")
            rows_out.append({"label": label, "run": run_label(path), "b_scale": sb,
                             "O0_mean": o0, "W": W, "seed_range": seed_range, **m})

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
