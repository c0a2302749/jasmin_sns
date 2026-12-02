"""scripts/compare_crn.py — 共通乱数法 (CRN) の分散削減効果 (5.3.6)。

実行: uv run python scripts/compare_crn.py --run-common runs/<run> --run-independent runs/<run2>
  2本の hive run から summary だけを読み込み再計算しない。
  共通 run: 通常実験 (seed s)。独立 run: 同一 config で --seed-start 1000 した
  シード s+1000 の run。ペア結合は summary の rate 列で行う:
    e_common(s)   = rate_treat_A(s)  - rate_ctrl_A(s)   (同一世界、pair T* で評価)
    e_indep(s)    = rate_treat_B(s+1000) - rate_ctrl_A(s) (別世界、各 run の pair T*)
  基準: var(e_common) < var(e_indep) (不偏分散 ddof=1)。
  注: 旧再計算版は ctrl のみで T* を決めていたが、hive 版は run の pair T*
  (A10) で評価する。比較の向きは変わらない。
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from hive import load_manifest, load_summary, run_label
from runlog import log_header

INDEP_OFFSET = 1000


def ratio_ci(e_common: list[float], e_indep: list[float], B: int, seed: int,
             alpha: float = 0.05) -> tuple[float, float]:
    """対を保った復元抽出による分散比 var_c/var_i の percentile CI。

    シード乱数系列には触れない (random.Random のみ使用)。
    """
    n = len(e_common)
    rng = random.Random(seed)
    ratios: list[float] = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        sc = [e_common[i] for i in idx]
        si = [e_indep[i] for i in idx]
        vc = statistics.variance(sc) if n > 1 else 0.0
        vi = statistics.variance(si) if n > 1 else 0.0
        ratios.append(vc / vi if vi > 0 else float("nan"))
    ratios = sorted(r for r in ratios if r == r)
    if not ratios:
        return float("nan"), float("nan")
    lo = ratios[min(max(int((alpha / 2) * len(ratios)), 0), len(ratios) - 1)]
    hi = ratios[min(max(int((1 - alpha / 2) * len(ratios)), 0), len(ratios) - 1)]
    return float(lo), float(hi)


def rates_by_seed(df: pl.DataFrame, W: float) -> dict[int, tuple[float, float]]:
    """{seed: (rate_ctrl, rate_treat)} を (none, W) 行から返す。"""
    sub = df.filter((pl.col("ablation_condition") == "none") & (pl.col("W") == W))
    return {int(r["seed"]): (float(r["rate_ctrl"]), float(r["rate_treat"]))
            for r in sub.iter_rows(named=True)}


def main() -> None:
    ap = argparse.ArgumentParser(description="共通乱数法の分散比較 (hive)")
    ap.add_argument("--run-common", required=True, help="共通 run (通常の実験 run)")
    ap.add_argument("--run-independent", required=True,
                    help="独立 run (同一 config, --seed-start 1000)")
    args = ap.parse_args()

    manifest = load_manifest(args.run_common)
    config = manifest["config"]
    B = int(config["metrics"]["bootstrap_B"])
    bs = int(config["metrics"]["bootstrap_seed"])
    log_header(None, f"common={run_label(args.run_common)} "
                     f"independent={run_label(args.run_independent)}")

    df_c = load_summary(args.run_common, conditions=["none"])
    df_i = load_summary(args.run_independent, conditions=["none"])
    W_list = sorted(w for w in df_c["W"].unique().to_list() if w > 0.0)
    seeds_c = sorted(df_c["seed"].unique().to_list())
    seeds_i = sorted(df_i["seed"].unique().to_list())
    if len(seeds_c) != len(seeds_i):
        print(f"エラー: シード数が不一致: common={len(seeds_c)} indep={len(seeds_i)}",
              file=sys.stderr)
        sys.exit(2)

    print("=" * 104)
    print("(a)共通 vs (b)独立 の E_rate 横本分散の比較 (比にbootstrap 95%CI)")
    print(f"common={run_label(args.run_common)} independent={run_label(args.run_independent)} "
          f"seeds={seeds_c[0]}..{seeds_c[-1]} ({len(seeds_c)}) indep_offset={INDEP_OFFSET}")
    print("=" * 104)
    print("  W      var_common  var_indep   比[95%CI]              mean_common  mean_indep  判定")
    all_pass = True
    for W in W_list:
        common_map = rates_by_seed(df_c, W)
        indep_map = rates_by_seed(df_i, W)
        e_common: list[float] = []
        e_indep: list[float] = []
        for s in seeds_c:
            if s not in common_map or (s + INDEP_OFFSET) not in indep_map:
                continue
            rc, rt = common_map[s]
            rc_i, rt_i = indep_map[s + INDEP_OFFSET]
            e_common.append(rt - rc)
            e_indep.append(rt_i - rc)
        n = len(e_common)
        if n < 2:
            print(f"  {W:.2f}   (データ不足 n={n})")
            all_pass = False
            continue
        vc = float(np.var(e_common, ddof=1))
        vi = float(np.var(e_indep, ddof=1))
        ratio = vc / vi if vi > 0 else float("nan")
        lo, hi = ratio_ci(e_common, e_indep, B=B, seed=bs)
        ok = bool(vc < vi)
        all_pass &= ok
        print(f"  {W:.2f}   {vc:.6f}    {vi:.6f}    {ratio:.3f} [{lo:.3f},{hi:.3f}]  "
              f"{float(np.mean(e_common)):+.5f}     {float(np.mean(e_indep)):+.5f}      "
              f"{'PASS' if ok else 'FAIL'}")
    print(f"基準 (全Wで var_common < var_indep): {'PASS' if all_pass else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
