"""scripts/e2_decompose_d.py — E2: 介入なしの変化 D の内訳 (hive)。

docs/plan_e1_e3_20261022.md §2。W=0（介入なし）の実行だけを使い、
基準リスク b_i (personas.b_scale) と同調 alpha の 2x2 で D を分解する。

    ベースライン (b on, alpha on)
    b=0        (b off, alpha on)
    alpha=0    (b on, alpha off)   = ABL-ALPHA
    b=0,alpha=0(b off, alpha off)  = 内部由来（tanh飽和とO0への固執）の残余

  基準リスク項の寄与 = D(ベースライン) - D(b=0)
  意見の同調の寄与   = D(ベースライン) - D(alpha=0)
  内部由来の残余     = D(b=0, alpha=0)
  社会的影響の合計   = D(ベースライン) - D(b=0, alpha=0)

更新式は非線形なので分解は加算で閉じない（差の大小のみを記述する）。

実行:
  uv run python scripts/e2_decompose_d.py --run sb1.0_o0.5=runs/<id> \
      --run sb0.0_o0.5=runs/<id> --run sb1.0_o0.8=runs/<id> \
      --run sb0.0_o0.8=runs/<id>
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


def parse_run_arg(spec: str) -> tuple[str | None, str]:
    """label=path 形式を解析する。"""
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label, path
    return None, spec


def no_intervention_change(run_dir: str, condition: str, B: int, bs: int) -> dict:
    """介入なしアームの変化 (D) を率と連続量で求める。

    Args:
        run_dir: hive run のディレクトリ。
        condition: Ablation 条件（"none" | "ABL-ALPHA"）。
        B: ブートストラップ回数。
        bs: ブートストラップの乱数シード。

    Returns:
        {"D_rate": (mean, lo, hi), "D_cont": (mean, lo, hi), "rate_init": ..., ...}
    """
    df = load_summary(run_dir, conditions=[condition], w_exact=[0.0])
    if df.height == 0:
        raise SystemExit(f"エラー: {run_dir} に W=0 の {condition} 行が無い")

    d_rate: list[float] = []
    d_cont: list[float] = []
    r_init: list[float] = []
    for row in df.sort("seed").iter_rows(named=True):
        seed = int(row["seed"])
        t_star = int(row["T_star"])
        r_init.append(float(row["rate_init"]))
        d_rate.append(float(row["rate_ctrl"]) - float(row["rate_init"]))
        turns = load_O_at_turns(run_dir, seed, condition, "ctrl", 0.0, [0, t_star])
        if 0 in turns and t_star in turns:
            d_cont.append(float(np.mean(turns[t_star]) - np.mean(turns[0])))

    def ci(vals: list[float]) -> tuple[float, float, float]:
        if not vals:
            return (float("nan"),) * 3
        r = bootstrap_ci(vals, B=B, seed=bs)
        return (r["mean"], r["lo"], r["hi"])

    return {
        "D_rate": ci(d_rate),
        "D_cont": ci(d_cont),
        "rate_init": float(np.mean(r_init)) if r_init else float("nan"),
        "n": df.height,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="E2 介入なしの変化Dの内訳 (hive)")
    ap.add_argument("--run", action="append", required=True, help="label=path または path")
    ap.add_argument("--csv", default=None, help="結果をCSVで出力するパス")
    args = ap.parse_args()

    log_header(None, "E2 runs=" + ",".join(args.run))
    print("=" * 110)
    print("E2: 介入なしの変化 D の内訳 (b_i と alpha の 2x2)")
    print("=" * 110)

    cells: dict[tuple[float, float], dict[str, dict]] = {}
    rows_out: list[dict[str, object]] = []
    for spec in args.run:
        label_opt, path = parse_run_arg(spec)
        manifest = load_manifest(path)
        cfg = manifest["config"]
        B = int(cfg["metrics"]["bootstrap_B"])
        bs = int(cfg["metrics"]["bootstrap_seed"])
        sb = float(cfg["personas"]["b_scale"])
        o0 = float(cfg["init_opinion"]["mean"])
        label = label_opt or f"sb{sb:g}_o0{o0:g}"

        base = no_intervention_change(path, "none", B, bs)
        alpha0 = no_intervention_change(path, "ABL-ALPHA", B, bs)
        cells[(sb, o0)] = {"base": base, "alpha0": alpha0}
        print(f"\n[{label}] run={run_label(path)} sb={sb:g} O0={o0:g} n={base['n']}")
        print(f"  条件                D_rate [95%CI]              D_cont [95%CI]")
        for cname, c in (("ベースライン (b on, a on)", base),
                         ("alpha=0 (b on, a off)", alpha0)):
            dr, dc = c["D_rate"], c["D_cont"]
            print(f"  {cname:22s} {dr[0]:+.5f} [{dr[1]:+.5f},{dr[2]:+.5f}]   "
                  f"{dc[0]:+.5f} [{dc[1]:+.5f},{dc[2]:+.5f}]")
        rows_out.append({"label": label, "run": run_label(path), "b_scale": sb,
                         "O0_mean": o0, "cond": "none",
                         "D_rate": base["D_rate"][0], "D_cont": base["D_cont"][0],
                         "rate_init": base["rate_init"]})
        rows_out.append({"label": label, "run": run_label(path), "b_scale": sb,
                         "O0_mean": o0, "cond": "ABL-ALPHA",
                         "D_rate": alpha0["D_rate"][0], "D_cont": alpha0["D_cont"][0],
                         "rate_init": alpha0["rate_init"]})

    print()
    for o0 in sorted({k[1] for k in cells}):
        base_cell = cells.get((1.0, o0))
        zero_cell = cells.get((0.0, o0))
        if base_cell is None or zero_cell is None:
            continue
        b_base = base_cell["base"]
        a_base = base_cell["alpha0"]
        b_zero = zero_cell["base"]
        a_zero = zero_cell["alpha0"]
        print(f"--- O0={o0:g} の内訳 (連続量 D_cont と率 D_rate) ---")
        for name, vals in (
            ("ベースライン D", (b_base["D_cont"][0], b_base["D_rate"][0])),
            ("b=0 の D", (b_zero["D_cont"][0], b_zero["D_rate"][0])),
            ("alpha=0 の D", (a_base["D_cont"][0], a_base["D_rate"][0])),
            ("b=0 & alpha=0 の D", (a_zero["D_cont"][0], a_zero["D_rate"][0])),
        ):
            print(f"  {name:22s} D_cont={vals[0]:+.5f}   D_rate={vals[1]:+.5f}")
        risk_c = b_base["D_cont"][0] - b_zero["D_cont"][0]
        risk_r = b_base["D_rate"][0] - b_zero["D_rate"][0]
        social_c = b_base["D_cont"][0] - a_base["D_cont"][0]
        social_r = b_base["D_rate"][0] - a_base["D_rate"][0]
        resid_c = a_zero["D_cont"][0]
        resid_r = a_zero["D_rate"][0]
        print(f"  基準リスク項の寄与    D_cont={risk_c:+.5f}   D_rate={risk_r:+.5f}")
        print(f"  意見の同調の寄与      D_cont={social_c:+.5f}   D_rate={social_r:+.5f}")
        print(f"  内部由来の残余        D_cont={resid_c:+.5f}   D_rate={resid_r:+.5f}")
        print(f"  社会的影響の合計      D_cont={b_base['D_cont'][0]-resid_c:+.5f}   "
              f"D_rate={b_base['D_rate'][0]-resid_r:+.5f}")

        # 2x2 因子分解: D(b, alpha) = mu + beta_b*b + beta_a*alpha + beta_int*b*alpha
        def factor2(d11: float, d01: float, d10: float, d00: float) -> tuple:
            mu = d00
            beta_b = d10 - d00
            beta_a = d01 - d00
            beta_int = d11 - d10 - d01 + d00
            return mu, beta_b, beta_a, beta_int

        for tag, i in (("D_cont", 0), ("D_rate", 1)):
            d11 = (b_base["D_cont"][0], b_base["D_rate"][0])[i]
            d01 = (b_zero["D_cont"][0], b_zero["D_rate"][0])[i]
            d10 = (a_base["D_cont"][0], a_base["D_rate"][0])[i]
            d00 = (a_zero["D_cont"][0], a_zero["D_rate"][0])[i]
            mu, beta_b, beta_a, beta_int = factor2(d11, d01, d10, d00)
            print(f"  [{tag}] 2x2因子分解: mu={mu:+.5f} b主効果={beta_b:+.5f} "
                  f"alpha主効果={beta_a:+.5f} 交互作用={beta_int:+.5f} "
                  f"(b主効果の占比|b|/|D|={abs(beta_b)/abs(d11):.3f})")
            rows_out.append({"label": f"factor2_o0{o0:g}_{tag}", "run": "-",
                             "b_scale": "-", "O0_mean": o0, "cond": "2x2因子分解",
                             "D_rate": beta_b, "D_cont": beta_a,
                             "rate_init": beta_int})
        rows_out.append({"label": f"summary_o0{o0:g}", "run": "-", "b_scale": "-",
                         "O0_mean": o0, "cond": "内訳",
                         "D_rate": b_base["D_rate"][0] - resid_r,
                         "D_cont": b_base["D_cont"][0] - resid_c,
                         "rate_init": b_base["rate_init"]})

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
