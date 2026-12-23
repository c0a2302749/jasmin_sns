"""結果図: 図5.3, 図5.7, 図5.8。

数値は data.py が付録の表（tab:s1_sweep / tab:s2_points）と
logs/21_decomp_main.log から読む。軸範囲と図寸法は latex/img の既存PNGから
逆算した実測値で、旧版と版面を揃えている。

旧版からの修正:
  図5.3 (a) に95%信頼区間の帯を追加（本文5.4.5項が「帯は95%信頼区間」と
    約束しているのに旧版には無かった）
  図5.7 (b) の棒を20点の正しい W 位置に（旧版は探索の値が 0.40 ずれていた）
  図5.8 凡例 E_direct → E_iso、(b) 縦軸「増幅割合」→「追加寄与割合」
    （図キャプションと本文の用語に合わせた）
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import data
from common import (save, BAR, CI_FILL, COL_A, COL_E, COL_G, COL_P, ISO,
                    PEAK_FILL, REF, SOC_FILL)

XLIM = (0.021, 1.029)          # 旧版の目盛位置から逆算した軸範囲
XTICKS = [0.2, 0.4, 0.6, 0.8, 1.0]
GRID = dict(height_ratios=[1.5, 1], hspace=0.21,
            left=0.125, right=0.9923, top=0.8889, bottom=0.1111)
NOTE = 8.0                     # 注記の文字大きさ
NOTE_COLOR = "#333333"
ARROW = dict(arrowstyle="-", color="#555555", lw=0.8, shrinkA=3, shrinkB=4)
LW, MS = 1.4, 5


def _panels(figsize):
    fig, (a, b) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw=GRID)
    for ax in (a, b):
        ax.set_xlim(*XLIM)
        ax.set_xticks(XTICKS)
    return fig, a, b


# ---------------------------------------------------------------- 図5.3
def fig_5_3():
    d = data.s1_sweep()
    W, E, lo, hi = d["W"], d["E"], d["lo"], d["hi"]
    fig, a, b = _panels((5.0, 5.332))

    i = int(np.argmax(np.abs(E)))
    w_star, e_star = float(W[i]), float(E[i])
    near = W[np.abs(np.abs(E) - abs(e_star)) <= 0.001]
    pct = (1 - abs(E[-1]) / abs(e_star)) * 100

    # --- (a) E_rate と95%信頼区間
    a.axvspan(near.min(), near.max(), color=PEAK_FILL, zorder=0)
    a.fill_between(W, lo, hi, color=CI_FILL, lw=0, zorder=1.5, label="95%信頼区間")
    a.plot(W, E, color=COL_E, lw=LW, marker="o", ms=MS, zorder=3,
           label=r"$E_{rate}$ (30シード平均)")
    a.set_ylim(-0.2386, 0.0)
    a.set_yticks([0, -0.05, -0.10, -0.15, -0.20])
    a.set_ylabel(r"$E_{rate}$")
    a.set_title("(a) 介入強度と $E_{rate}$ (初期意見の平均 0.8)", loc="left")
    a.legend(frameon=False, loc="lower left", ncol=2, fontsize=8,
             columnspacing=1.4, handletextpad=0.6)
    a.text(0.55, -0.012, "ピーク帯\n(差0.001以内)", ha="center", va="top",
           fontsize=7.5, color=COL_A, linespacing=1.2)
    a.annotate(rf"$W^* = {w_star:.2f}$ : ${e_star:.3f}$", xy=(w_star, e_star),
               xytext=(0.103, -0.199), ha="left", va="center",
               fontsize=NOTE, color=NOTE_COLOR, arrowprops=ARROW)
    a.annotate(rf"$W = 1.0$ : ${E[-1]:.3f}$" + "\n" + f"(最大より{pct:.1f}%小さい)",
               xy=(float(W[-1]), float(E[-1])), xytext=(0.987, -0.0536),
               ha="right", va="top", fontsize=NOTE, color=NOTE_COLOR,
               arrowprops=ARROW)

    # --- (b) W_eff = 0 の割合と R のクリップ率
    b.plot(W, d["weff0"] * 100, color=COL_G, lw=LW, marker="s", ms=MS,
           label=r"$W_{eff} = 0$ となる参加者の割合")
    b.plot(W, d["clip"] * 100, color=COL_P, lw=LW, marker="^", ms=MS,
           label=r"$R$ のクリップ率")
    b.axhline(5, color=COL_P, lw=0.9, ls=(0, (4, 2.5)))
    b.text(1.0, 5.9, "C2 の基準 (5%)", ha="right", va="bottom",
           fontsize=7.5, color=COL_P)
    b.set_ylim(-2, 52)
    b.set_yticks([0, 10, 20, 30, 40, 50])
    b.set_ylabel("割合 [%]")
    b.set_xlabel(r"介入強度 $W$")
    b.set_title("(b) 実効的な介入強度の消失と $R$ のクリップ", loc="left")
    b.legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, "fig5_3_scenario1_Erate")


# ---------------------------------------------------------------- 図5.7
def fig_5_7():
    d = data.s2_points()
    W, E, lo, hi = d["W"], d["E"], d["lo"], d["hi"]
    fig, a, b = _panels((5.0, 4.935))

    i = int(np.argmax(np.abs(E)))
    w_star, e_star = float(W[i]), float(E[i])

    # --- (a) E_rate と95%信頼区間
    a.fill_between(W, lo, hi, color=CI_FILL, lw=0, zorder=1.5, label="95%信頼区間")
    a.plot(W, E, color=COL_E, lw=LW, marker="o", ms=MS, zorder=3,
           label=r"$E_{rate}$ (30シード平均)")
    a.axhline(e_star, color=COL_A, lw=0.9, ls=(0, (4, 2.5)), zorder=2)
    a.text(0.072, e_star - 0.003, rf"最大 : $W = {w_star:.2f}$ で ${e_star:.3f}$",
           ha="left", va="top", fontsize=NOTE, color=NOTE_COLOR)
    a.annotate(rf"$W = 1.0$ : ${E[-1]:.3f}$", xy=(float(W[-1]), float(E[-1])),
               xytext=(0.918, -0.070), ha="right", va="top",
               fontsize=NOTE, color=NOTE_COLOR, arrowprops=ARROW)
    a.set_ylim(-0.2042, 0.0)
    a.set_yticks([0, -0.05, -0.10, -0.15, -0.20])
    a.set_ylabel(r"$E_{rate}$")
    a.set_title("(a) 介入強度と $E_{rate}$ (初期意見の平均 0.9)", loc="left")
    a.legend(frameon=False, loc="upper right", fontsize=8)

    # --- (b) 可決から否決へ反転したシードの割合（探索シード0〜29）
    b.bar(W, d["flip"] / d["n"], width=0.045, color=BAR, linewidth=0, zorder=2)
    b.set_ylim(0, 1.075)
    b.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    b.set_ylabel(r"$E_{maj}=-1$ のシード割合")
    b.set_xlabel(r"介入強度 $W$")
    b.set_title("(b) 可決から否決へ反転したシードの割合", loc="left")
    save(fig, "fig5_7_scenario2")


# ---------------------------------------------------------------- 図5.8
def fig_5_8():
    d = data.decomposition()
    W, e_tot, e_iso = d["W"], d["E_total"], d["E_iso"]
    s_soc = d["s_soc"]
    fig, a, b = _panels((5.0, 4.935))

    # --- (a) 総効果と孤立効果、その差がネットワーク経由の寄与
    a.fill_between(W, e_tot, e_iso, color=SOC_FILL, lw=0, zorder=1.5,
                   label="ネットワーク経由の寄与 (追加分)")
    a.plot(W, e_tot, color=COL_E, lw=LW, marker="o", ms=MS, zorder=3,
           label=r"$E_{total}$ (総効果)")
    a.plot(W, e_iso, color=ISO, lw=LW, marker="s", ms=MS, zorder=3,
           label=r"$E_{iso}$ (参加者を独立した場合)")
    a.axhline(0, color=REF, lw=0.9, zorder=2)
    a.set_ylim(-0.3088, 0.0139)
    a.set_yticks([0, -0.05, -0.10, -0.15, -0.20, -0.25, -0.30])
    a.set_ylabel(r"$E_{rate}$")
    a.set_title("(a) 総効果と孤立効果 (初期意見の平均 0.8)", loc="left")
    a.legend(frameon=False, loc="lower center", fontsize=8)

    # --- (b) 総効果に占める追加寄与の割合 s_soc = 1 - E_iso / E_total
    b.plot(W, s_soc, color=COL_A, lw=LW, marker="o", ms=MS, zorder=3)
    b.set_ylim(0.80, 1.015)
    b.set_yticks([1.00, 0.95, 0.90, 0.85, 0.80])
    b.set_ylabel("追加寄与割合")
    b.set_xlabel(r"介入強度 $W$")
    b.set_title("(b) 総効果に占める追加寄与の割合", loc="left")
    save(fig, "fig5_8_decomposition")


if __name__ == "__main__":
    data.check()
    fig_5_3()
    fig_5_7()
    fig_5_8()
