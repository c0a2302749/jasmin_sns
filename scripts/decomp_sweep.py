"""scripts/decomp_sweep.py — 総効果の分解 sweep（4条件 × パラメータ走査, hive）。

docs/plan_e1_e3_20261022.md §4 (E3(b)) / §5 (E4) 用。
1つの run に 4 条件（none / ABL-SNS / ABL-ALPHA / ABL-SNS+ALPHA）が入っており、
パラメータ（σ、k、p …）を動かしたときの分解を summary から再計算する（再実行はしない）。

    E_total   = none 条件の E
    E_direct  = ABL-SNS+ALPHA 条件の E（参加者が独立な直接効果）
    増幅分     = E_total - E_direct
    増幅割合   = 増幅分 / E_total

    2x2 因子分解: E(SNS on, ALPHA on) = mu + beta_sns*S + beta_alpha*A + beta_int*S*A
        d11=none, d10=ABL-SNS, d01=ABL-ALPHA, d00=ABL-SNS+ALPHA
        mu=d00, beta_sns=d10-d00, beta_alpha=d01-d00, beta_int=d11-d10-d01+d00

    連続量（平均意見）も同じ分解を行う。dO_mean は treat - ctrl の平均差。
    介入なしの変化 D は rate_ctrl - rate_init、事前事後差 Δ_obs = E + D。

E_rate と dO_mean は summary（metrics.theta の二値化済み）を使うため、
軌跡の読み出しは不要で、閾値依存の走査は別スクリプト（e3_threshold.py）で行う。

実行:
  uv run python scripts/decomp_sweep.py --run sigma0.05=runs/<id> \
      --run sigma0.1=runs/<id> [--w 0.6 1.0] [--csv artifacts/...]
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

BASE = "none"
SNS = "ABL-SNS"
ALPHA = "ABL-ALPHA"
DIRECT = "ABL-SNS+ALPHA"
CONDS = [BASE, SNS, ALPHA, DIRECT]


def parse_run_arg(spec: str) -> tuple[str | None, str]:
    """label=path 形式を解析する。"""
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label, path
    return None, spec


def per_seed(run_dir: str, condition: str, W: float) -> dict[str, list[float]]:
    """1条件・1 W のシードごとの値を summary から集める。"""
    df = load_summary(run_dir, conditions=[condition], w_exact=[W])
    if df.height == 0:
        raise SystemExit(f"エラー: {run_dir} に W={W:g} の {condition} 行が無い")
    e_rate: list[float] = []
    d_o: list[float] = []
    d_rate: list[float] = []
    for row in df.sort("seed").iter_rows(named=True):
        e_rate.append(float(row["E_rate"]))
        d_o.append(float(row["dO_mean"]))
        d_rate.append(float(row["rate_ctrl"]) - float(row["rate_init"]))
    return {"E_rate": e_rate, "dO_mean": d_o, "D_rate": d_rate}


def ci(vals: list[float], B: int, bs: int) -> tuple[float, float, float]:
    """ブートストラップ95%信頼区間。"""
    if not vals:
        return (float("nan"),) * 3
    r = bootstrap_ci(vals, B=B, seed=bs)
    return (r["mean"], r["lo"], r["hi"])


def main() -> None:
    ap = argparse.ArgumentParser(description="総効果の分解 sweep (hive)")
    ap.add_argument("--run", action="append", required=True, help="label=path または path")
    ap.add_argument("--w", nargs="+", type=float, default=[0.6, 1.0])
    ap.add_argument("--csv", default=None, help="結果をCSVで出力するパス")
    args = ap.parse_args()

    log_header(None, "decomp_sweep runs=" + ",".join(args.run))
    print("=" * 112)
    print("分解 sweep: E_total(none) / E_direct(ABL-SNS+ALPHA) / 増幅分 / 増幅割合")
    print("=" * 112)

    rows_out: list[dict[str, object]] = []
    for spec in args.run:
        label_opt, path = parse_run_arg(spec)
        manifest = load_manifest(path)
        cfg = manifest["config"]
        B = int(cfg["metrics"]["bootstrap_B"])
        bs = int(cfg["metrics"]["bootstrap_seed"])
        std = float(cfg["init_opinion"]["std"])
        k = int(cfg["network"]["k"])
        p = float(cfg["network"]["p"])
        o0 = float(cfg["init_opinion"]["mean"])
        label = label_opt or f"std{std:g}_k{k}_p{p:g}"

        for W in args.w:
            per_cond = {c: per_seed(path, c, W) for c in CONDS}

            def m(cond: str, key: str) -> float:
                return float(np.mean(per_cond[cond][key]))

            e_total = m(BASE, "E_rate")
            e_direct = m(DIRECT, "E_rate")
            amp = e_total - e_direct
            share = amp / e_total if abs(e_total) > 1e-12 else float("nan")

            do_total = m(BASE, "dO_mean")
            do_direct = m(DIRECT, "dO_mean")
            do_amp = do_total - do_direct
            do_share = do_amp / do_total if abs(do_total) > 1e-12 else float("nan")

            d_rate = m(BASE, "D_rate")
            d_obs = e_total + d_rate
            bias_share = e_total / d_obs if abs(d_obs) > 1e-12 else float("nan")

            # 2x2 因子分解（率指標・連続量）
            d11, d10, d01, d00 = (e_total, m(SNS, "E_rate"),
                                  m(ALPHA, "E_rate"), e_direct)
            mu = d00
            beta_sns = d10 - d00
            beta_alpha = d01 - d00
            beta_int = d11 - d10 - d01 + d00

            c11, c10, c01, c00 = (do_total, m(SNS, "dO_mean"),
                                  m(ALPHA, "dO_mean"), do_direct)
            cmu = c00
            cbeta_sns = c10 - c00
            cbeta_alpha = c01 - c00
            cbeta_int = c11 - c10 - c01 + c00

            _, e_lo, e_hi = ci(per_cond[BASE]["E_rate"], B, bs)

            print(f"\n[{label}] run={run_label(path)} sigma={std:g} k={k} p={p:g} "
                  f"O0={o0:g} W={W:g}")
            print(f"  {'条件':<16}{'E_rate':>11}{'dO_mean':>11}{'D_rate':>11}")
            for c in CONDS:
                print(f"  {c:<16}{m(c, 'E_rate'):+11.5f}{m(c, 'dO_mean'):+11.5f}"
                      f"{m(c, 'D_rate'):+11.5f}")
            print(f"  増幅分={amp:+.5f}  増幅割合={share:.4f}  "
                  f"連続量の増幅割合={do_share:.4f}")
            print(f"  2x2(率): mu={mu:+.5f} SNS主効果={beta_sns:+.5f} "
                  f"ALPHA主効果={beta_alpha:+.5f} 交互作用={beta_int:+.5f}")
            print(f"  2x2(連続): mu={cmu:+.5f} SNS主効果={cbeta_sns:+.5f} "
                  f"ALPHA主効果={cbeta_alpha:+.5f} 交互作用={cbeta_int:+.5f}")
            print(f"  D_rate={d_rate:+.5f}  Delta_obs={d_obs:+.5f}  "
                  f"偏り率(E/Delta_obs)={bias_share:.4f}")

            rows_out.append({
                "label": label, "run": run_label(path), "W": W,
                "sigma": std, "k": k, "p": p, "O0_mean": o0,
                "E_total": e_total, "E_total_lo": e_lo, "E_total_hi": e_hi,
                "E_direct": e_direct, "amp": amp, "amp_share": share,
                "E_sns": d10, "E_alpha": d01,
                "dO_total": do_total, "dO_direct": do_direct,
                "amp_share_dO": do_share,
                "mu_rate": mu, "beta_sns": beta_sns, "beta_alpha": beta_alpha,
                "beta_int": beta_int,
                "mu_dO": cmu, "cbeta_sns": cbeta_sns, "cbeta_alpha": cbeta_alpha,
                "cbeta_int": cbeta_int,
                "D_rate": d_rate, "obs_rate": d_obs, "bias_share": bias_share,
                "n": len(per_cond[BASE]["E_rate"]),
            })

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
