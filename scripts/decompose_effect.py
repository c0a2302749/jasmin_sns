"""scripts/decompose_effect.py — 総効果の分解 (2x2 要因計画)。

実行: uv run python scripts/decompose_effect.py --run runs/<run_id>
  run の summary (22列) から読み込み、再計算しない。run には
  none / ABL-SNS / ABL-ALPHA / ABL-SNS+ALPHA の4条件が含まれること。

2x2 計画:
  C0 none            : 全経路 on。E_total (増幅を含む総効果)
  C1 ABL-SNS         : w_sns=0 (R経由除去。O経由 αS_O は残る)
  C2 ABL-ALPHA       : alpha=0 (O経由除去。R経由は残る)
  C3 ABL-SNS+ALPHA   : 両方0。参加者独立。E_direct (個人内効果)

分解 (条件内で ctrl=W0 との差を取る。条件間の比較はしない):
  増幅分 = E_total - E_direct
  R経路の寄与 = E_C2 - E_direct (目安)
  O経路の寄与 = E_C1 - E_direct (目安)
  交互作用 = E_total - E_C1 - E_C2 + E_direct (二値化は非線形のため必ず報告)
主指標は連続量 dO_mean、副指標 E_rate。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from analysis.stats import bootstrap_paired_diff
from hive import load_manifest, load_summary, run_label
from runlog import log_header

CONDS: tuple[str, ...] = ("none", "ABL-SNS", "ABL-ALPHA", "ABL-SNS+ALPHA")


def main() -> None:
    ap = argparse.ArgumentParser(description="総効果の分解 (2x2)")
    ap.add_argument("--run", required=True, help="run_id ディレクトリ (runs/<run_id>)")
    args = ap.parse_args()

    manifest = load_manifest(args.run)
    config = manifest["config"]
    B = int(config["metrics"]["bootstrap_B"])
    bs = int(config["metrics"]["bootstrap_seed"])
    log_header(None, f"run={run_label(args.run)}")

    df = load_summary(args.run, conditions=list(CONDS))
    have = set(df["ablation_condition"].to_list())
    missing = [c for c in CONDS if c not in have]
    if missing:
        print(f"エラー: run に条件が不足: {missing}", file=sys.stderr)
        sys.exit(2)

    seeds = sorted(df["seed"].unique().to_list())
    W_list = sorted(w for w in df["W"].unique().to_list() if w > 0.0)
    theta = float(config["metrics"]["theta"])

    # {(cond, W): {seed: (E_rate, dO)}} を summary から構築
    pool: dict[tuple[str, float], dict[int, tuple[float, float]]] = {}
    for row in df.iter_rows(named=True):
        pool.setdefault((row["ablation_condition"], float(row["W"])), {})[
            int(row["seed"])] = (float(row["E_rate"]), float(row["dO_mean"]))

    print("=" * 118)
    print(f"総効果の分解 (hive): run={run_label(args.run)} "
          f"seeds={seeds[0]}..{seeds[-1]} ({len(seeds)}) W点={len(W_list)} B={B}")
    print("主指標 dO_mean / 副指標 E_rate。増幅分=E_total-E_direct (対ペア差の95%CI)")
    print("=" * 118)

    def paired(label_a, W, idx_a, label_b, idx_b):
        da = pool.get((label_a, W), {})
        db = pool.get((label_b, W), {})
        common = sorted(set(da) & set(db))
        return [da[s][idx_a] for s in common], [db[s][idx_b] for s in common], len(common)

    print("  W      E_total   E_direct  増幅分dE[95%CI]            増幅割合   dO_total  dO_direct dO増幅[95%CI]   n")
    for W in W_list:
        e_tot, e_dir, n = paired("none", W, 0, "ABL-SNS+ALPHA", 0)
        dO_tot, dO_dir, _ = paired("none", W, 1, "ABL-SNS+ALPHA", 1)
        if n == 0:
            print(f"  {W:.2f}   (データなし)")
            continue
        pd_e = bootstrap_paired_diff(e_tot, e_dir, B=B, seed=bs)
        pd_d = bootstrap_paired_diff(dO_tot, dO_dir, B=B, seed=bs)
        mean_tot, mean_dir = float(np.mean(e_tot)), float(np.mean(e_dir))
        amp = pd_e["mean"]
        share = (amp / mean_tot) if abs(mean_tot) > 1e-12 else float("nan")
        print(f"  {W:.2f}   {mean_tot:+.5f}  {mean_dir:+.5f}  "
              f"{amp:+.5f} [{pd_e['lo']:+.5f},{pd_e['hi']:+.5f}]  "
              f"{share:6.2f}  {float(np.mean(dO_tot)):+.5f}  {float(np.mean(dO_dir)):+.5f}  "
              f"{pd_d['mean']:+.5f} [{pd_d['lo']:+.5f},{pd_d['hi']:+.5f}]  {n:3d}")

    print()
    print("  経路別の目安 (0.5 と 1.0): R経路=E_C2-E_direct / O経路=E_C1-E_direct / 交互作用")
    for W in (0.5, 1.0):
        if W not in W_list:
            continue
        dicts = [pool.get((lb, W), {}) for lb in CONDS]
        common = sorted(set.intersection(*(set(d) for d in dicts))) if all(dicts) else []
        if not common:
            ns = "/".join(str(len(d)) for d in dicts)
            print(f"    W={W:.2f}: (データ不足 n={ns})")
            continue
        m = {lb: float(np.mean([dicts[i][s][0] for s in common]))
             for i, lb in enumerate(CONDS)}
        nn = len(common)
        r_path = m["ABL-ALPHA"] - m["ABL-SNS+ALPHA"]
        o_path = m["ABL-SNS"] - m["ABL-SNS+ALPHA"]
        ia = m["none"] - m["ABL-SNS"] - m["ABL-ALPHA"] + m["ABL-SNS+ALPHA"]
        print(f"    W={W:.2f}(n={nn}): R経路 {r_path:+.5f} / O経路 {o_path:+.5f} / "
              f"交互作用 {ia:+.5f} (E_total={m['none']:+.5f})")


if __name__ == "__main__":
    main()
