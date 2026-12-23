"""tests/test_experiment.py — F-14/F-15: experiment.run と hive 出力の smoke 検証。

manifest 完了状態・summary 行数とスキーマ・log_every 間引き・
write_static の冪等性を、small_config による最小実行で固定する。
"""
from __future__ import annotations

import json
import os
from dataclasses import replace

import polars as pl

from io_.schema import CHECKS_SCHEMA, STATIC_SCHEMA, SUMMARY_SCHEMA, TRAJECTORY_SCHEMA
from run.experiment import run
from world.build import build_world
from io_.writer import write_static


def _expected_turns(t_max: int, log_every: int) -> list[int]:
    turns = [t for t in range(t_max + 1)
             if t == 0 or t == t_max or t % log_every == 0]
    return turns


def test_run_produces_complete_hive(small_config, tmp_path):
    out = run(small_config, tmp_path / "runs")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["failed_pairs"] == []

    seeds = small_config.experiment.n_seeds
    conds = len(small_config.experiment.ablation_conditions)
    ws = len(small_config.experiment.W_values)

    static_files = sorted((out / "static").glob("seed_*.parquet"))
    assert len(static_files) == seeds
    sdf = pl.read_parquet(static_files[0])
    assert sdf.columns == list(STATIC_SCHEMA)
    assert sdf.height == small_config.network.n

    summary = pl.read_parquet(out / "summary" / "part.parquet")
    assert summary.columns == list(SUMMARY_SCHEMA)
    assert summary.height == seeds * conds * ws

    checks = pl.read_parquet(out / "checks" / "part.parquet")
    assert checks.columns == list(CHECKS_SCHEMA)
    check_ids = set(checks["check_id"].to_list())
    assert {"ORDER_VALID", "TURN0_IDENTICAL", "W0_IDENTICAL",
            "ABL_SYS_BITWISE", "MONOTONE_DECREASE"} <= check_ids
    assert checks.filter(~pl.col("passed")).height == 0

    # W=0 では両アーム同一: 絶対水準も一致し、実効強度は 0
    w0 = summary.filter(pl.col("W") == 0.0)
    assert (w0["rate_ctrl"] == w0["rate_treat"]).all()
    assert (w0["E_rate"] == 0.0).all()
    assert (w0["mean_w_eff_treat"] == 0.0).all()
    assert ((w0["rate_init"] >= 0.0) & (w0["rate_init"] <= 1.0)).all()


def test_run_trajectory_log_every_thinning(small_config, tmp_path):
    cfg = replace(small_config,
                  logging=replace(small_config.logging, log_every=7))
    out = run(cfg, tmp_path / "runs")

    traj_dir = next((out / "trajectory").rglob("part.parquet"))
    tdf = pl.read_parquet(traj_dir)
    assert tdf.columns == list(TRAJECTORY_SCHEMA)
    turns = sorted(tdf["turn"].unique().to_list())
    assert turns == _expected_turns(cfg.model.T_max, cfg.logging.log_every)
    assert tdf.height == len(turns) * cfg.network.n


def test_write_static_is_idempotent(small_config, tmp_path):
    world = build_world(small_config, 0)
    out_dir = tmp_path / "static_out"
    write_static(world, out_dir)
    path = out_dir / "static" / "seed_0.parquet"

    old = 10**9  # 過去時刻にずらし、再実行で更新されないことを見る
    os.utime(path, (old, old))
    write_static(world, out_dir)
    assert int(path.stat().st_mtime) == old


def test_run_is_deterministic(small_config, tmp_path):
    out1 = run(small_config, tmp_path / "runs1")
    out2 = run(small_config, tmp_path / "runs2")
    s1 = pl.read_parquet(out1 / "summary" / "part.parquet").sort(
        ["seed", "ablation_condition", "W"])
    s2 = pl.read_parquet(out2 / "summary" / "part.parquet").sort(
        ["seed", "ablation_condition", "W"])
    assert s1.equals(s2)


def test_run_with_clip_R_false(small_config, tmp_path):
    """model.clip_R=false でも hive 出力は完成し、clip 計数は残る (B2)。"""
    cfg = replace(small_config,
                  model=replace(small_config.model, clip_R=False))
    out = run(cfg, tmp_path / "runs")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["config"]["model"]["clip_R"] is False

    summary = pl.read_parquet(out / "summary" / "part.parquet")
    assert summary.columns == list(SUMMARY_SCHEMA)
    assert (summary["n_clipped_R_treat"] >= 0).all()
