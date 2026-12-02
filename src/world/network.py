"""world/network.py — F-03: 連結Watts-Strogatzを生成し、隣接リストを固定する。

設計決定参照:
- F-03: Watts-Strogatz (n, k, p) による情報伝播ネットワーク構築
- A14: 非連結グラフのハンドリング（tries=100 で連結グラフを再生成、失敗時は例外）
"""
from __future__ import annotations

import numpy as np
import networkx as nx


class NetworkGenerationError(RuntimeError):
    """max_tries回試しても連結グラフが得られなかった場合の例外。"""
    pass


def build_neighbors(
    n: int,
    k: int,
    p: float,
    rng: np.random.Generator,
    max_tries: int,
    kind: str,
) -> tuple[np.ndarray, ...]:
    """連結グラフを生成し、ノードごとの隣接インデックス配列リストを返す。

    Generator を seed として直接渡すため NetworkX >= 3.3 が必須。
    max_tries は A14 の tries=100 に対応する。返却する各配列はソート済みかつ
    writeable=False で凍結される。

    kind の意味 (C系 ablation 用):
    - "ws": 連結 Watts-Strogatz (n, k, p)。
    - "er": Erdos-Renyi G(n, p) を max_tries 回まで再生成し連結なものを使う。
    - "ba": Barabasi-Albert (n, m=k//2)。常に連結。
    kind は乱数ストリームの消費量を変えうるため、NFR-2 の cross-ablation
    比較は kind が同一の run 間でのみ保証される。

    Args:
        n (int): ノード数（参加者数）
        k (int): 各ノードの初期近傍数（偶数）
        p (float): 再配線確率 (ws) / エッジ確率 (er)
        rng (np.random.Generator): 'network' 用の乱数ストリーム
        max_tries (int): 連結グラフが得られるまでの最大試行回数
        kind (str): "ws" | "er" | "ba"

    Raises:
        NetworkGenerationError: max_tries 回試行しても連結グラフが生成できなかった場合
            （nx.NetworkXError のみラップする。それ以外の例外はそのまま伝播する）。

    Returns:
        tuple[np.ndarray, ...]: インデックス i の要素がノード i の近傍ノードID配列
            (1D ndarray) であるタプル
    """
    try:
        # ネットワーク生成用の関数に直接 Generator を渡す (NetworkX >= 3.3 で対応)
        if kind == "ws":
            graph = nx.connected_watts_strogatz_graph(
                n=n, k=k, p=p, tries=max_tries, seed=rng
            )
        elif kind == "er":
            graph = None
            for _ in range(max_tries):
                g = nx.gnp_random_graph(n=n, p=p, seed=rng)
                if nx.is_connected(g):
                    graph = g
                    break
            if graph is None:
                raise nx.NetworkXError(
                    f"連結 ER グラフが {max_tries} 回の試行で得られなかった")
        elif kind == "ba":
            graph = nx.barabasi_albert_graph(n=n, m=k // 2, seed=rng)
        else:
            raise ValueError(f"未知のネットワーク種別: {kind!r}")
    except nx.NetworkXError as e:
        raise NetworkGenerationError(
            f"連結 {kind} グラフの生成に失敗しました (n={n}, k={k}, p={p}, tries={max_tries}): {e}"
        ) from e

    neighbors_list: list[np.ndarray] = []
    for i in range(n):
        nbrs = sorted(graph.neighbors(i))
        nbr_arr = np.array(nbrs, dtype=np.int64)
        nbr_arr.flags.writeable = False  # ネットワークのトポロジーを凍結
        neighbors_list.append(nbr_arr)

    return tuple(neighbors_list)
