"""scripts/analyze_ci_emaj.py — E_rate 95%CI・E_maj・対ペア差検定・型別ΔO_mean。

実行: uv run python scripts/analyze_ci_emaj.py --run runs/<run_id> [--with-persona-do]
  run の summary (22列) から読み込み再計算しない (ablation=none 行を使用)。
  --with-persona-do を付けると T3 の型別 ΔO_mean を trajectory (ローカル資産) から計算。

出力:
  T1. W ごとの E_rate 平均[95%CI] (percentile bootstrap) と E_maj 分布
  T2. 非単調性の対ペア検定: ピークW vs W=1.0 の差 d_s を同一シードで対にし bootstrap。
  T3. 型別 ΔO_mean (T* での mean(O_treat-O_ctrl) を persona 別に分解。要 trajectory)
  T4. 評価時点 T* の分布。
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from analysis.stats import bootstrap_ci, bootstrap_paired_diff, summarize_emaj
from hive import load_manifest, load_summary, run_label
from runlog import log_header


def persona_dO_from_trajectory(run_dir: Path, W: float, seeds: list[int],
                               t_star_map: dict[int, int]) -> dict[str, float]:
    """trajectory から T* の型別 mean(O_treat - O_ctrl) を計算する。

    ctrl アームは W=0.00 ディレクトリに、treat アームは W=<W> ディレクトリに
    保存される (experiment.py)。いずれも ablation_none を使用する。
    """
    ctrl_base = run_dir / "trajectory" / "W_0.00"
    treat_base = run_dir / "trajectory" / f"W_{W:.2f}"
    acc: dict[str, list[float]] = {}
    for s in seeds:
        t = t_star_map.get(s)
        if t is None:
            continue
        ctrl_path = ctrl_base / f"seed_{s}" / "ablation_none" / "arm_ctrl" / "part.parquet"
        treat_path = treat_base / f"seed_{s}" / "ablation_none" / "arm_treat" / "part.parquet"
        if not (ctrl_path.exists() and treat_path.exists()):
            continue
        ctrl = pl.read_parquet(ctrl_path).filter(pl.col("turn") == t)
        treat = pl.read_parquet(treat_path).filter(pl.col("turn") == t)
        merged = ctrl.select(["participant_id", "O"]).join(
            treat.select(["participant_id", "O"]), on="participant_id",
            suffix="_treat").with_columns(
            (pl.col("O_treat") - pl.col("O")).alias("dO"))
        static = pl.read_parquet(
            run_dir / "static" / f"seed_{s}.parquet").select(
            ["participant_id", "persona"])
        merged = merged.join(static, on="participant_id")
        for name, grp in merged.group_by("persona"):
            acc.setdefault(str(name[0]), []).extend(grp["dO"].to_list())
    return {nm: float(np.mean(v)) for nm, v in acc.items() if v}


def main() -> None:
    ap = argparse.ArgumentParser(description="E_rate CI / E_maj / paired test / persona dO (hive)")
    ap.add_argument("--run", required=True, help="run_id ディレクトリ")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--with-persona-do", action="store_true",
                    help="T3 を trajectory から計算 (ローカルに trajectory が必要)")
    args = ap.parse_args()

    run_dir = Path(args.run)
    config = load_manifest(run_dir)["config"]
    B = args.B
    boot_seed = int(config["metrics"]["bootstrap_seed"])
    theta = float(config["metrics"]["theta"])

    df = load_summary(run_dir, conditions=["none"])
    df = df.filter(pl.col("W") > 0.0)
    W_grid = sorted(df["W"].unique().to_list())
    seeds = sorted(df["seed"].unique().to_list())
    log_header(None, f"run={run_label(run_dir)} seeds={seeds[0]}..{seeds[-1]} "
                     f"({len(seeds)}) W点={len(W_grid)} B={B}")

    per_W_E: dict[float, list[float]] = {}
    per_W_M: dict[float, list[int]] = {}
    per_W_dO: dict[float, list[float]] = {}
    per_W_T: dict[float, list[int]] = {}
    t_star_map: dict[int, int] = {}
    for row in df.iter_rows(named=True):
        W = float(row["W"])
        per_W_E.setdefault(W, []).append(float(row["E_rate"]))
        per_W_M.setdefault(W, []).append(int(row["E_maj"]))
        per_W_dO.setdefault(W, []).append(float(row["dO_mean"]))
        per_W_T.setdefault(W, []).append(int(row["T_star"]))
        if W == W_grid[0]:
            t_star_map[int(row["seed"])] = int(row["T_star"])

    n = int(config["network"]["n"])
    clip_rows = df.filter(pl.col("W") == W_grid[0])
    n_clipped_O0 = int(clip_rows["n_clipped_O0"].sum())
    print(f"O0 clip: n_clipped_O0={n_clipped_O0}/{len(seeds) * n} "
          f"= {n_clipped_O0 / (len(seeds) * n):.4f}")
    print("=" * 100)
    print("T1. E_rate mean [95% CI] と E_maj 分布 (ablation=none, hive)")
    print(f"seeds={len(seeds)} B={B} boot_seed={boot_seed} theta={theta}")
    print("=" * 100)
    print("  W      E_rate_mean  lo        hi        dO_mean    E_maj: n  mean   p(-1)  p(0)  p(+1)")
    for W in W_grid:
        ci = bootstrap_ci(per_W_E[W], B=B, seed=boot_seed)
        em = summarize_emaj(per_W_M[W])
        dO = float(np.mean(per_W_dO[W]))
        print(f"  {W:.2f}   {ci['mean']:+.5f}  {ci['lo']:+.5f}  {ci['hi']:+.5f}  "
              f"{dO:+.5f}   {int(em['n']):3d}  {em['mean']:+.3f}  "
              f"{em['p_minus1']:.3f}  {em['p_0']:.3f}  {em['p_plus1']:.3f}")

    # T2. 非単調性の対ペア検定: |E|最大のW vs W=1.0。同値は最小のWを用いる。
    means = {W: float(np.mean(per_W_E[W])) for W in W_grid}
    peak_abs = max(abs(v) for v in means.values())
    tied = sorted(w for w in W_grid if abs(means[w]) >= peak_abs - 1e-12)
    peak = min(tied)
    tail = max(W_grid)
    pd = bootstrap_paired_diff(per_W_E[peak], per_W_E[tail], B=B, seed=boot_seed)
    print()
    print("=" * 100)
    print(f"T2. 非単調性の対ペア bootstrap 検定: W={peak:.2f} vs W={tail:.2f} (同一シードで対)")
    print("=" * 100)
    if len(tied) > 1:
        print(f"  ※同値{len(tied)}点 ({', '.join(f'{w:.2f}' for w in tied)}) のうち最小のWを用いた。")
    print(f"  mean(E_peak)={means[peak]:+.5f} mean(E_tail)={means[tail]:+.5f}")
    print(f"  d_s = E_peak,s - E_tail,s の平均 {pd['mean']:+.5f} "
          f"95%CI [{pd['lo']:+.5f}, {pd['hi']:+.5f}] "
          f"significant(0を含まない)={bool(pd['significant'])}")
    c = float(np.corrcoef(per_W_E[peak], per_W_E[tail])[0, 1]) if len(seeds) > 2 else float("nan")
    print(f"  参考: 2条件のシード間相関 r={c:.3f} (共通乱数で正の相関→対検定が高検出力)")

    print()
    print("=" * 100)
    print("T3. 型別 ΔO_mean (T* での mean(O_treat-O_ctrl), シード平均)")
    print("=" * 100)
    if not args.with_persona_do:
        print("  (スキップ: --with-persona-do を付けると trajectory から計算)")
    else:
        names: set[str] = set()
        per_W_persona: dict[float, dict[str, float]] = {}
        for W in W_grid:
            pdm = persona_dO_from_trajectory(run_dir, W, seeds, t_star_map)
            per_W_persona[W] = pdm
            names |= set(pdm)
        print("  W      " + "  ".join(f"{nm:>12s}" for nm in sorted(names)))
        for W in W_grid:
            cells = [f"{per_W_persona[W].get(nm, float('nan')):+.5f}"
                     if nm in per_W_persona[W] else "      n/a"
                     for nm in sorted(names)]
            print(f"  {W:.2f}   " + "  ".join(f"{c:>12s}" for c in cells))

    print()
    print("=" * 100)
    print("T4. 評価時点 T* の分布")
    print("=" * 100)
    for W in (0.5, 1.0):
        if W not in per_W_T:
            continue
        cnt = Counter(per_W_T[W])
        print(f"  W={W:.2f} min={min(per_W_T[W])} max={max(per_W_T[W])} "
              + " ".join(f"T={t}:{cnt[t]}" for t in sorted(cnt)))


if __name__ == "__main__":
    main()
