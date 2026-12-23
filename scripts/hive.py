"""scripts/hive.py — hive run (runs/<run_id>) からの summary/manifest 読み込みヘルパー。

分析スクリプトは run の summary parquet を正典として読み、再計算しない
（再現は manifest の config + git commit で担保）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl

from io_.schema import SUMMARY_SCHEMA


def load_manifest(run_dir: str | Path) -> dict:
    """manifest.json を読み込む。"""
    return json.loads((Path(run_dir) / "manifest.json").read_text(encoding="utf-8"))


def load_summary(run_dir: str | Path, conditions: list[str] | None = None,
                 w_min: float | None = None, w_max: float | None = None,
                 w_exact: list[float] | None = None) -> pl.DataFrame:
    """summary/part.parquet を SUMMARY_SCHEMA 準拠で読み込む。

    旧18列 run は新 schema の列が無いため明示的に拒否する。

    Args:
        run_dir: run_id ディレクトリ。
        conditions: ablation_condition でフィルタ (None で全件)。
        w_min/w_max: W の範囲フィルタ (両側含む)。
        w_exact: W の完全一致フィルタ。

    Raises:
        SystemExit: summary が無い、または列が不足している（旧18列 run）場合。
    """
    path = Path(run_dir) / "summary" / "part.parquet"
    if not path.exists():
        print(f"エラー: summary が見つかりません: {path}", file=sys.stderr)
        sys.exit(2)
    df = pl.read_parquet(path)
    missing = [c for c in SUMMARY_SCHEMA if c not in df.columns]
    if missing:
        print(f"エラー: {run_dir} の summary は旧スキーマ（列不足: {missing}）。"
              f"新 schema run を使用してください（18列スキーマの CSV は 2026-12-02 に削除。"
              f"旧 run は git 履歴から復元できます）。",
              file=sys.stderr)
        sys.exit(2)
    df = df.select(list(SUMMARY_SCHEMA))
    if conditions is not None:
        df = df.filter(pl.col("ablation_condition").cast(pl.String).is_in(conditions))
    if w_min is not None:
        df = df.filter(pl.col("W") >= w_min)
    if w_max is not None:
        df = df.filter(pl.col("W") <= w_max)
    if w_exact is not None:
        df = df.filter(pl.col("W").is_in(w_exact))
    return df.sort(["seed", "ablation_condition", "W"])


def add_run_args(ap) -> None:
    """--run (単数, 必須) を argparse に追加する。"""
    ap.add_argument("--run", required=True,
                    help="run_id ディレクトリ (runs/<run_id>)。summary から読み込む。")


def run_label(run_dir: str | Path) -> str:
    """表示用の run_id 名を返す。"""
    return Path(run_dir).name
