"""scripts/traj.py — hive run の trajectory Parquet から O を引く共通ヘルパー。

分析スクリプトは summary を正典とするが、連続量の「介入なしの変化 D」は
summary に無いため、介入なしアームの軌跡 (W_0.00) を参照して算出する。
turn は summary の T_star と一致させる（評価時刻の定義 A10）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


def trajectory_path(run_dir: str | Path, seed: int, condition: str, arm: str,
                    W_level: float) -> Path:
    """軌跡 Parquet のパスを返す。"""
    return (Path(run_dir) / "trajectory" / f"W_{W_level:.2f}" / f"seed_{seed}"
            / f"ablation_{condition}" / f"arm_{arm}" / "part.parquet")


def load_O_at_turns(run_dir: str | Path, seed: int, condition: str, arm: str,
                    W_level: float, turns: list[int]) -> dict[int, np.ndarray]:
    """指定ターンにおける全参加者の O 配列を {turn: array} で返す。

    Args:
        run_dir: hive run のディレクトリ。
        seed: マスターシード。
        condition: Ablation 条件名。
        arm: "ctrl" または "treat"。
        W_level: 軌跡の W ディレクトリ（ctrl は 0.0）。
        turns: 読み出したいターン番号のリスト。

    Returns:
        {turn: O 配列 (参加者順)} の辞書。読み出せなかったターンは含まない。
    """
    path = trajectory_path(run_dir, seed, condition, arm, W_level)
    if not path.exists():
        return {}
    df = pl.read_parquet(path, columns=["turn", "participant_id", "O"])
    df = df.filter(pl.col("turn").is_in(turns)).sort(["turn", "participant_id"])
    out: dict[int, np.ndarray] = {}
    for key, sub in df.group_by("turn", maintain_order=True):
        t = int(key[0]) if isinstance(key, tuple) else int(key)
        out[t] = sub["O"].to_numpy()
    return out
