"""式・設定値から描く図: 図3.2, 図3.3, 図5.1（データ転記なし）。

既存PNGとの版面合わせのため、注記の削除・移動と軸範囲の調整を反映済み。
"""
import numpy as np
import networkx as nx
from scipy.stats import beta as beta_dist
from scipy.optimize import brentq
from common import *

PERSONA = [  # 名称, 色, μ_react
    ("同調型", "#2E7D32", 0.7),
    ("慎重型", "#1F5FA8", 0.6),
    ("独立型", "#8E6BBF", 0.5),
    ("反発型", "#C0602A", 0.2),
]


# ---------------------------------------------------------------- 図3.2
def weff(W, theta, k):
    return np.maximum(0.0, W - (1 + k) * np.maximum(0.0, W - theta))


def fig_3_2():
    theta = 0.5
    W = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    ax.plot(W, W, color="#AAAAAA", lw=1.0, ls=(0, (4, 3)), label=r"$W_{eff}=W$（減衰なし）")
    styles = [(0, "#C0602A", "-", r"$k=0$（ABL-REACT）"),
              (1, "#1F5FA8", "-", r"$k=1$（既定）"),
              (2, "#2E7D32", (0, (6, 2)), r"$k=2$")]
    for k, col, ls, lab in styles:
        ax.plot(W, weff(W, theta, k), color=col, lw=1.9, ls=ls, label=lab)
    ax.axvline(theta, color="#555555", lw=0.9, ls=":")
    ax.text(theta + 0.01, 0.93, r"$\theta_{react}$", fontsize=9, color="#444444", va="top")
    # W_eff = 0 になる点
    for k, col in [(1, "#1F5FA8"), (2, "#2E7D32")]:
        wz = (1 + k) * theta / k
        if wz <= 1.0:
            ax.plot([wz], [0], "o", color=col, ms=5, zorder=5, clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(r"介入強度 $W$")
    ax.set_ylabel(r"実効的な介入強度 $W_{eff}$")
    ax.legend(loc="upper left", frameon=False)
    ax.set_title(r"$\theta_{react}=0.5$ の参加者の例", fontsize=8.5, color="#444444")
    save(fig, "fig3_2_weff")


# ---------------------------------------------------------------- 図3.3
def fig_3_3():
    O = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot(O, O, color="#AAAAAA", lw=1.0, ls=(0, (4, 3)), label=r"$O_{t+1}=O_t$")
    cols = {1.0: "#2E7D32", 2.0: "#1F5FA8", 3.0: "#C0602A"}
    for kap, col in cols.items():
        f = (np.tanh((O - 0.5) * kap) + 1) / 2
        ax.plot(O, f, color=col, lw=1.9, label=rf"$\kappa={kap:g}$（$f'(0.5)={kap/2:g}$）")
    # κ=3 の安定な不動点
    g = lambda x: (np.tanh((x - 0.5) * 3) + 1) / 2 - x
    xs = brentq(g, 0.55, 0.99)
    for x in (xs, 1 - xs):
        ax.plot([x], [x], "o", color=cols[3.0], ms=5, zorder=5)
    ax.plot([0.5], [0.5], "o", mfc="white", mec="#333333", ms=6, zorder=6)
    ax.annotate("中立点 0.5", xy=(0.5, 0.5), xytext=(0.58, 0.28), fontsize=8,
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.8))
    ax.annotate(r"$\kappa=3$：0.5 から離れた安定な不動点", xy=(xs, xs), xytext=(0.30, 0.90),
                fontsize=7.6, color=cols[3.0], arrowprops=dict(arrowstyle="-", color=cols[3.0], lw=0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel(r"現在の意見 $O_t$（無刺激時）")
    ax.set_ylabel(r"次の意見 $O_{t+1}=f(O_t)$")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, "fig3_3_tanh")
    print("κ=3 の安定不動点:", round(1 - xs, 4), round(xs, 4))


# ---------------------------------------------------------------- 図5.1
def fig_5_1():
    nu = 10
    fig = plt.figure(figsize=(6.4, 3.0))
    ax = fig.add_axes([0.07, 0.17, 0.40, 0.70])
    th = np.linspace(0, 1, 500)
    for name, col, mu in PERSONA:
        pdf = beta_dist(mu * nu, (1 - mu) * nu).pdf(th)
        ax.plot(th, pdf, color=col, lw=1.8, label=name + rf"（$\mu$={mu}）")
    ax.axvline(0.5, color="#555555", lw=0.9, ls=":")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 4.5)
    ax.text(0.485, 4.4, r"$W=0.5$", fontsize=8, va="top", ha="right", color="#444444")
    ax.set_xlabel(r"反発閾値 $\theta_{react}$")
    ax.set_ylabel("確率密度")
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")
    ax.set_title(r"(a) 型ごとの $\theta_{react}$ の分布（$\nu=10$）", fontsize=9)

    ax2 = fig.add_axes([0.52, 0.10, 0.46, 0.78])
    n = 100
    G = nx.watts_strogatz_graph(n, 4, 0.15, seed=3)
    rng = np.random.default_rng(3)
    types = np.repeat(np.arange(4), n // 4)
    rng.shuffle(types)
    pos = nx.circular_layout(G)
    nx.draw_networkx_edges(G, pos, ax=ax2, edge_color="#B8B8B8", width=0.6)
    for t, (name, col, _) in enumerate(PERSONA):
        idx = [i for i in range(n) if types[i] == t]
        nx.draw_networkx_nodes(G, pos, nodelist=idx, node_color=col, node_size=22, ax=ax2,
                               edgecolors="white", linewidths=0.4, label=name)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.legend(frameon=False, fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, 0.03),
               ncol=4, handletextpad=0.2, columnspacing=1.0)
    ax2.set_title(r"(b) ネットワークの例（$n=100$, $k_{net}=4$, $p=0.15$）", fontsize=9)
    save(fig, "fig5_1_persona_network")


if __name__ == "__main__":
    fig_3_2()
    fig_3_3()
    fig_5_1()
