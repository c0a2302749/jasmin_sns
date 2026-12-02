"""scripts/peak_plateau.py — θreact 走査のピーク判定を「平坦な台」としてまとめる。

peak_sweep{,_confirm}.csv（W ごとの E_rate と 95%CI）から、系列ごとに
1. |E| が最大の W*（同点なら最小の W）
2. ピークの CI と重なる連続 W 点の区間（plateau = 平らな台）
を求める。台はピーク点を含む最大の連続区間とする。

出力: artifacts/peak_plateau.csv / artifacts/peak_plateau_confirm.csv
      および LaTeX 行（stdout に表示）
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

# 表示順（論文の表の系列順）
SERIES = ["nu5", "nu10", "nu20", "nu50", "theta05", "mu_m010", "mu_p010"]
LABELS = {
    "nu5": r"$\nu=5$",
    "nu10": r"$\nu=10$（既定）",
    "nu20": r"$\nu=20$",
    "nu50": r"$\nu=50$",
    "theta05": "全員0.5",
    "mu_m010": r"$\mu$ を $-0.10$",
    "mu_p010": r"$\mu$ を $+0.10$",
}


def plateau(rows: list[dict]) -> tuple[float, float, float, float]:
    """(W*, gap, 台の下限, 台の上限) を返す。CI がピークと重なる連続区間。"""
    W = np.array([float(r["W"]) for r in rows])
    e = np.array([float(r["E_rate"]) for r in rows])
    lo = np.array([float(r["E_rate_lo"]) for r in rows])
    hi = np.array([float(r["E_rate_hi"]) for r in rows])
    i = int(np.argmax(np.abs(e)))          # |E| 最大（同点は先頭=最小W）
    # ピーク CI [lo_i, hi_i] と重複する点
    overlap = (lo <= hi[i]) & (hi >= lo[i])
    # ピークを含む最大の連続 Run
    j0 = j1 = i
    while j0 - 1 >= 0 and overlap[j0 - 1]:
        j0 -= 1
    while j1 + 1 < len(rows) and overlap[j1 + 1]:
        j1 += 1
    return float(W[i]), float(abs(e[-1]) - abs(e[i])), float(W[j0]), float(W[j1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="peak_sweep*.csv")
    ap.add_argument("--out", required=True, help="出力 CSV")
    args = ap.parse_args()

    grouped: dict[str, list[dict]] = {}
    with Path(args.csv).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped.setdefault(row["label"], []).append(row)

    out_rows = []
    print("系列 & W* & 台 & gap")
    for label in SERIES:
        rows = sorted(grouped[label], key=lambda r: float(r["W"]))
        w_star, gap, w_lo, w_hi = plateau(rows)
        out_rows.append({"label": label, "W_star": f"{w_star:.2f}",
                         "plateau_lo": f"{w_lo:.2f}", "plateau_hi": f"{w_hi:.2f}",
                         "gap": f"{gap:.5f}"})
        print(f"{LABELS[label]:24s} & {w_star:.2f} & {w_lo:.2f}--{w_hi:.2f} & {gap:+.3f} \\\\")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
