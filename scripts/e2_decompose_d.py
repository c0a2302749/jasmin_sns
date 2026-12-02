"""scripts/e2_decompose_d.py — E2: 介入なしの変化 D の内訳 (hive)。

docs/plan_e1_e3_20261022.md §2。W=0（介入なし）の実行だけを使い、
基準リスク b_i (personas.b_scale) と同調 alpha の 2x2 で D を分解する。
run に 4 条件が揃っている場合は、b_i x alpha x w_sns の 2x2x2 (8セル) に拡張する。
（5.5.3項: b_i の主効果を「b_i から直接生じる分」と「S_R 経由で伝わる分」に分ける）

    ベースライン (b on, alpha on, w_sns on)
    b=0        (b off, alpha on, w_sns on)
    alpha=0    (b on, alpha off, w_sns on)   = ABL-ALPHA
    b=0,alpha=0(b off, alpha off, w_sns on)  = 内部由来（tanh飽和とO0への固執）の残余
    w_sns=0    (b on, alpha on, w_sns off)   = ABL-SNS      （S_R 経由を除去）
    孤立       (b on, alpha off, w_sns off)  = ABL-SNS+ALPHA（参加者独立）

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

        have = set(load_summary(path)["ablation_condition"].to_list())
        wanted = (("base", "none", "ベースライン (b on, a on, s on)"),
                  ("alpha0", "ABL-ALPHA", "alpha=0 (b on, a off)"),
                  ("sns0", "ABL-SNS", "w_sns=0 (S_R経路 off)"),
                  ("iso", "ABL-SNS+ALPHA", "孤立 (a off, s off)"))
        cell = {k: no_intervention_change(path, c, B, bs)
                for k, c, _ in wanted if c in have}
        cells[(sb, o0)] = cell
        base = cell["base"]
        print(f"\n[{label}] run={run_label(path)} sb={sb:g} O0={o0:g} n={base['n']} "
              f"条件={[c for _, c, _ in wanted if c in have]}")
        print(f"  条件                D_rate [95%CI]              D_cont [95%CI]")
        for k, _, cname in wanted:
            if k not in cell:
                continue
            c = cell[k]
            dr, dc = c["D_rate"], c["D_cont"]
            print(f"  {cname:24s} {dr[0]:+.5f} [{dr[1]:+.5f},{dr[2]:+.5f}]   "
                  f"{dc[0]:+.5f} [{dc[1]:+.5f},{dc[2]:+.5f}]")
        for k, cname, _ in wanted:
            if k not in cell:
                continue
            c = cell[k]
            rows_out.append({"label": label, "run": run_label(path), "b_scale": sb,
                             "O0_mean": o0, "cond": cname,
                             "D_rate": c["D_rate"][0], "D_cont": c["D_cont"][0],
                             "rate_init": c["rate_init"]})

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

        # 3要因 (b_scale x alpha x w_sns) の 2x2x2 飽和分解 (5.5.3項)
        need = ("base", "alpha0", "sns0", "iso")
        if not (all(k in cells.get((1.0, o0), {}) for k in need)
                and all(k in cells.get((0.0, o0), {}) for k in need)):
            print("  [3要因分解] 条件不足 (ABL-SNS / ABL-SNS+ALPHA が無い run) のため省略")
            continue

        def cell_val(b_on: bool, a_on: bool, s_on: bool, i: int) -> float:
            # a_on: alpha が有効 (ABL-ALPHA 以外), s_on: w_sns が有効 (ABL-SNS 以外)
            key = ("base" if (a_on and s_on) else "sns0" if a_on else
                   "alpha0" if s_on else "iso")
            c = cells[(1.0 if b_on else 0.0, o0)][key]
            return (c["D_cont"][0], c["D_rate"][0])[i]

        def coeffs(i: int) -> dict[str, float]:
            g = lambda b, a, s: cell_val(b, a, s, i)  # noqa: E731
            c0 = g(False, False, False)
            return {
                "mu(b0a0s0)": c0,
                "b主効果": g(True, False, False) - c0,
                "alpha主効果": g(False, True, False) - c0,
                "w_sns主効果": g(False, False, True) - c0,
                "b:alpha": (g(True, True, False) - g(True, False, False)
                            - g(False, True, False) + c0),
                "b:w_sns": (g(True, False, True) - g(True, False, False)
                             - g(False, False, True) + c0),
                "alpha:w_sns": (g(False, True, True) - g(False, True, False)
                                - g(False, False, True) + c0),
                "b:alpha:w_sns": (g(True, True, True) - g(True, True, False)
                                  - g(True, False, True) - g(False, True, True)
                                  + g(True, False, False) + g(False, True, False)
                                  + g(False, False, True) - c0),
            }

        def b_effects(c: dict[str, float]) -> dict[str, float]:
            # D(b=1,a,s)-D(b=0,a,s) = b + ba*a + bs*s + bas*a*s
            return {
                "b効果(孤立条件)": c["b主効果"],
                "b効果(基準 a=1,s=1)": (c["b主効果"] + c["b:alpha"]
                                        + c["b:w_sns"] + c["b:alpha:w_sns"]),
                "  うち S_R 経由 (s で変わる分, a で平均)": (
                    c["b:w_sns"] + c["b:alpha:w_sns"] / 2),
                "  うち alpha 経由 (a で変わる分, s で平均)": (
                    c["b:alpha"] + c["b:alpha:w_sns"] / 2),
            }

        cf, cr = coeffs(0), coeffs(1)
        print(f"\n--- O0={o0:g} の 3要因 (b_scale x alpha x w_sns) 分解 "
              f"(2x2x2=8セル) ---")
        print("  コーディング: b=1 は b_scale=1、a=1 は alpha 有効、s=1 は w_sns 有効。"
              "主効果は他の2要因を0に固定したときの差、『うち』は他の要因で平均。")
        print("  セル (b_scale, 条件): " + ", ".join(
            f"({b:g},{k})={cells[(b, o0)][k]['D_cont'][0]:+.5f}/{cells[(b, o0)][k]['D_rate'][0]:+.5f}"
            for b in (1.0, 0.0) for k in need))
        for tag, c in (("D_cont", cf), ("D_rate", cr)):
            print(f"  [{tag}] 飽和分解: " + "  ".join(
                f"{k}={v:+.5f}" for k, v in c.items()))
            be = b_effects(c)
            print(f"  [{tag}] " + "  ".join(f"{k}={v:+.5f}" for k, v in be.items()))
        for name in cf:
            rows_out.append({"label": f"factor3_o0{o0:g}_{name}", "run": "-",
                             "b_scale": "-", "O0_mean": o0, "cond": "3要因因子分解",
                             "D_rate": cr[name], "D_cont": cf[name],
                             "rate_init": float("nan")})
        for name, v in b_effects(cr).items():
            rows_out.append({"label": f"factor3_o0{o0:g}_b分解_{name.strip()}",
                             "run": "-", "b_scale": "-", "O0_mean": o0,
                             "cond": "b効果の内訳", "D_rate": v,
                             "D_cont": b_effects(cf)[name], "rate_init": float("nan")})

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
