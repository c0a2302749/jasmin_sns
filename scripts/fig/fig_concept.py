"""概念図: 図1.1, 図3.1, 図4.1, 図4.2（データ不要・座標の直書き）。

図3.1 の SNS→O 経路の注記は、本文の ablation 条件（ABL-ALPHA は α を切る）に
合わせて「Ablation 対象外」から「ABL-ALPHA」に直してある。
"""
from common import *


# ---------------------------------------------------------------- 図1.1
def fig_1_1():
    fig, ax = canvas(6.3, 3.4, 100, 54)
    ax.plot([48, 48], [1, 50], color="#BBBBBB", lw=0.9, ls=(0, (4, 3)))
    label(ax, 24, 51.5, "(a) 現実の議論の場", fs=9.5, weight="bold")
    label(ax, 74, 51.5, "(b) 本研究：介入の有無のみを変える", fs=9.5, weight="bold")

    box(ax, 2, 35, 17, 10, "同調圧力\n（社会的影響）", fc=C["sns"], fs=8.5)
    box(ax, 2, 19, 17, 10, "制度的介入\n（運営の操作）", fc=C["gov"], fs=8.5)
    box(ax, 29, 24, 17, 15, "観測される\n意見変化", fc=C["par"], weight="bold", fs=8.5)
    arrow(ax, (20, 40), (28.4, 34.5))
    arrow(ax, (20, 24), (28.4, 28.5))
    label(ax, 24, 9.5, "両者が合成された値のみが観測され、\nどこまでが介入の効果かを\n事後には判別できない（交絡）",
          fs=7.8, color=C["abl"])

    box(ax, 53, 38, 44, 8, "同一の世界\nネットワーク・初期意見・性格・更新順序", fc=C["neutral"], fs=7.8)
    box(ax, 52, 22, 20, 9, "介入あり\nW > 0", fc="#DCE8F6", ec=C["treat"], lw=1.4, fs=8.5)
    box(ax, 78, 22, 20, 9, "介入なし\nW = 0", fc="#EDEDED", ec=C["ctrl"], lw=1.4, fs=8.5)
    arrow(ax, (66, 37.3), (62, 31.8))
    arrow(ax, (84, 37.3), (88, 31.8))
    box(ax, 52, 3, 46, 11, "", fc="#FFFFFF")
    label(ax, 75, 10.4, r"$E_{\mathrm{rate}}$ = 賛成率(介入あり) − 賛成率(介入なし)", fs=7.4)
    label(ax, 75, 5.8, "2つの実行の差は介入の有無のみに帰属する", fs=7.6, color=C["grey"])
    arrow(ax, (62, 21.3), (66, 14.8))
    arrow(ax, (88, 21.3), (84, 14.8))
    save(fig, "fig1_1_problem")


# ---------------------------------------------------------------- 図3.1
def fig_3_1():
    fig, ax = canvas(6.6, 5.0, 100, 72)

    # Participant
    box(ax, 46, 12, 53, 51, "", fc=C["par"], lw=1.3, round_=2)
    label(ax, 72.5, 60, "Participant（参加者）", fs=9.5, weight="bold")
    box(ax, 48.5, 38, 48, 14, "", fc="#FFFFFF")
    label(ax, 72.5, 48.8, "リスク認知 R の更新（経路 1・2）", fs=7.8, weight="bold")
    label(ax, 72.5, 43, r"$R_i=\mathrm{Clip}(w_{sys}W_{eff}+w_{sns}S_R+b_i,\,0,\,1)$", fs=7.4)
    box(ax, 48.5, 17, 48, 15, "", fc="#FFFFFF")
    label(ax, 72.5, 28.6, "意見 O の更新（経路 3）", fs=7.8, weight="bold")
    label(ax, 72.5, 22.4, r"$O_i(t{+}1)=f(O_i+\alpha S_O-\beta R_i-\gamma(O_i-O_{0}))$", fs=7.2)
    arrow(ax, (72.5, 37.5), (72.5, 32.5), lw=1.4)
    label(ax, 75, 35, r"新しい $R_i$（係数 $\beta$）", fs=7.3, ha="left")
    label(ax, 72.5, 14.3, r"固定属性：$\alpha,\beta,\gamma,w_{sys},w_{sns},b,\theta_{react}$", fs=7.2, color=C["grey"])

    # Governance
    box(ax, 1, 44, 28, 17, "", fc=C["gov"], lw=1.3)
    label(ax, 15, 57.5, "Governance", fs=9.5, weight="bold")
    label(ax, 15, 52.2, r"$W_{eff}=g(W;\ \theta_{react},k)$", fs=8)
    label(ax, 15, 47, "ABL-REACT：k = 0", fs=7.4, color=C["abl"], weight="bold")
    label(ax, 15, 66.5, "運営が設定する介入強度 W", fs=8.3)
    arrow(ax, (15, 64.2), (15, 61.8), lw=1.4)

    # SNS
    box(ax, 1, 12, 28, 14, "", fc=C["sns"], lw=1.3)
    label(ax, 15, 22.6, "SNS", fs=9.5, weight="bold")
    label(ax, 15, 17.8, r"$S_O=\overline{O_j}-O_i$,  $S_R=\overline{R_j}$", fs=7.8)
    label(ax, 15, 14.2, r"（$j\in N_i$ の平均）", fs=7.0, color=C["grey"])

    # 相互参照なし
    ax.plot([15, 15], [26.8, 43.2], color=C["grey"], lw=1.2, ls=(0, (3, 2)))
    label(ax, 15, 35, "× 相互参照なし", fs=7.8, color=C["grey"], bg="white", weight="bold")

    # Governance -> R
    arrow(ax, (29.8, 53), (48, 47.5), lw=1.6)
    label(ax, 38, 54.8, r"$W_{eff}$", fs=8.4)
    label(ax, 38.5, 44.6, "ABL-SYS\n$w_{sys}=0$", fs=7.1, color=C["abl"], weight="bold")
    # SNS -> R
    arrow(ax, (29.8, 24.5), (48, 40.5), lw=1.6)
    label(ax, 41.5, 29.5, r"$S_R$", fs=8.4)
    label(ax, 34.3, 37.6, "ABL-SNS\n$w_{sns}=0$", fs=7.0, color=C["abl"], weight="bold")
    # SNS -> O（α の経路。本文の ablation 条件では ABL-ALPHA が α を切る）
    arrow(ax, (29.8, 17.8), (48, 21.5), lw=1.2, color="#555555")
    label(ax, 38.5, 24.2, r"$S_O$", fs=8.4)
    label(ax, 38.5, 14, "ABL-ALPHA\n$\\alpha = 0$", fs=7.0, color=C["abl"], weight="bold")

    # 近傍へ戻る（増幅経路）
    ax.plot([72.5, 72.5], [11.8, 5], color=C["accent"], lw=1.3, ls=(0, (4, 2)))
    ax.plot([72.5, 15], [5, 5], color=C["accent"], lw=1.3, ls=(0, (4, 2)))
    arrow(ax, (15, 5), (15, 11.6), color=C["accent"], lw=1.3, ls=(0, (4, 2)))
    label(ax, 52, 8.4, "近傍 $N_i$ の O, R", fs=7.6, color=C["accent"], weight="bold")
    label(ax, 52, 1.4, "近傍の R には $W_{eff}$ の寄与が含まれる ＝ 介入が社会的影響の経路で増幅される", fs=7.0, color=C["accent"])
    save(fig, "fig3_1_modules")


# ---------------------------------------------------------------- 図4.1
def fig_4_1():
    fig, ax = canvas(6.3, 5.6, 100, 100)
    ax.add_patch(FancyBboxPatch((1, 62), 98, 36, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=C["rand"], ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((1, 1), 98, 59, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=C["det"], ec="none", zorder=0))
    ax.plot([1, 99], [61, 61], color=C["abl"], lw=1.6, ls=(0, (5, 3)), zorder=1)

    x0, w = 4, 52
    box(ax, x0, 88.5, w, 7, "① 設定の読込・検査（config.py）", fc="white", fs=8.5)
    box(ax, x0, 75, w, 9, "② 乱数ストリームの生成（rng.py）\nマスターシード → 独立な4本", fc="white", fs=8.3)
    box(ax, x0, 64, w, 8, "③ 世界の生成（world/）\nネットワーク → 初期意見 → 性格 → 更新順序", fc="white", fs=8.0)
    box(ax, x0, 48, w, 9, "④ Ablation 条件の適用（ablation.py）\n固定属性の配列を複製して上書き", fc="white", fs=8.3)

    bw = 24.5
    box(ax, x0, 29, bw, 13, "⑤ 意見更新\n介入あり（W > 0）", fc="#DCE8F6", ec=C["treat"], lw=1.5, fs=8.2)
    box(ax, x0 + w - bw, 29, bw, 13, "⑤ 意見更新\n介入なし（W = 0）", fc="#EDEDED", ec=C["ctrl"], lw=1.5, fs=8.2)
    box(ax, x0, 14.5, w, 9, "⑥ 因果効果・分極化指標の計算\n（metrics.py）", fc="white", fs=8.3)
    box(ax, x0, 3.5, w, 7, "⑦ 不変条件の検査・結果の書き出し", fc="white", fs=8.2)

    mid = x0 + w / 2
    arrow(ax, (mid, 88), (mid, 84.6))
    arrow(ax, (mid, 74.4), (mid, 72.6))
    arrow(ax, (mid, 63.4), (mid, 57.6))
    arrow(ax, (mid - 10, 47.4), (x0 + bw / 2, 42.6))
    arrow(ax, (mid + 10, 47.4), (x0 + w - bw / 2, 42.6))
    arrow(ax, (x0 + bw / 2, 28.4), (mid - 8, 24))
    arrow(ax, (x0 + w - bw / 2, 28.4), (mid + 8, 24))
    arrow(ax, (mid, 13.9), (mid, 11.1))

    cx = 79
    label(ax, cx, 94, "乱数を使う区間", fs=9, weight="bold", color=C["accent"])
    label(ax, cx, 82, "世界は、シードごとに\n1回だけ生成する", fs=7.8)
    label(ax, cx, 67.5, "ここで乱数を\nすべて使い切る", fs=8.2, weight="bold", color=C["abl"])
    label(ax, cx, 54, "乱数を使わない区間\n（決定論的）", fs=8.4, weight="bold", color=C["treat"])
    label(ax, cx, 38, "同一の世界を共有し、\n介入強度 W のみが異なる", fs=7.8)
    label(ax, cx, 20, "評価時刻 $T^{*}$ は両アームが\n収束した最初のターン", fs=7.8)
    label(ax, cx, 7.5, "単調性・1ビット一致\nなどを機械的に確認", fs=7.8)
    save(fig, "fig4_1_flow")


# ---------------------------------------------------------------- 図4.2
def fig_4_2():
    fig, ax = canvas(6.3, 3.6, 100, 62)
    box(ax, 2, 22, 19, 16, "マスター\nシード\n（シードごと）", fc=C["neutral"], weight="bold", fs=8.3)
    label(ax, 33, 58, "SeedSequence.spawn(4)", fs=8.5, weight="bold")
    names = ["ネットワーク生成用", "初期意見生成用", "性格パラメータ生成用", "更新順序生成用"]
    ys = [45, 33, 21, 9]
    for n, y in zip(names, ys):
        box(ax, 36, y, 30, 8.5, n, fc="white", fs=8.3)
        arrow(ax, (22.2, 30), (35.3, y + 4.25), lw=1.1)
        arrow(ax, (66.8, y + 4.25), (76.5, 30), lw=1.1)
    box(ax, 77, 22, 21, 16, "世界 World\n（読み取り専用）", fc=C["par"], weight="bold", fs=8.3)
    label(ax, 50, 1.6, "ある用途の乱数消費量が変わっても、他の3本の乱数列は変化しない\n（例：ネットワーク生成の再試行回数が変動しても他に影響しない）",
          fs=7.4, color=C["grey"])
    save(fig, "fig4_2_rng")


if __name__ == "__main__":
    fig_1_1()
    fig_3_1()
    fig_4_1()
    fig_4_2()
