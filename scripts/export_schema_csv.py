"""scripts/export_schema_csv.py — hive run の summary をスキーマ準拠 CSV に出力する。

io_/schema.py の SUMMARY_SCHEMA を正典として、run の summary parquet を
sort して CSV 化する（再計算しない。証拠は run が正典）。

出力:
  <out-dir>/schema_summary_seeds{start}-{end}_{config4hex}.csv
  <out-dir>/hashes_{config4hex}_seeds{start}-{end}.json
    (git commit / run_id / configハッシュ / CSV sha256 / 行数)

実行: uv run python scripts/export_schema_csv.py --run runs/<run_id>
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hive import load_manifest, load_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="run summary の CSV 出力 (hive)")
    ap.add_argument("--run", required=True, help="run_id ディレクトリ")
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()

    run_dir = Path(args.run)
    manifest = load_manifest(run_dir)
    config = manifest["config"]
    df = load_summary(run_dir)
    seed_start = int(df["seed"].min())
    n_seeds = df["seed"].n_unique()
    digest = str(manifest["run_id"]).rsplit("_", 1)[-1]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print(f"スキーマCSV出力 (hive): run={manifest['run_id']} "
          f"seeds={seed_start}..{seed_start + n_seeds - 1} ({n_seeds}) config_hash={digest}")
    print("=" * 96)

    csv_path = out_dir / f"schema_summary_seeds{seed_start}-{seed_start + n_seeds - 1}_{digest}.csv"
    df.write_csv(csv_path)

    try:
        root = Path(__file__).resolve().parents[1]
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, cwd=root, timeout=30).stdout.strip() or "unknown"
        dirty = bool(subprocess.run(["git", "status", "--short"], capture_output=True,
                                    text=True, cwd=root, timeout=30).stdout.strip())
    except Exception:
        commit, dirty = "unknown", True

    hashes = {
        "run_id": manifest["run_id"],
        "csv": csv_path.name,
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "rows": df.height,
        "columns": df.columns,
        "config": str(config.get("source_path", "-")),
        "config_hash": digest,
        "seed_start": seed_start,
        "n_seeds": n_seeds,
        "manifest_status": manifest["status"],
        "git_commit": commit,
        "git_dirty": dirty,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / f"hashes_{digest}_seeds{seed_start}-{seed_start + n_seeds - 1}.json").write_text(
        json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"rows={df.height} columns={len(df.columns)}")
    print(f"-> {csv_path}")
    print(json.dumps(hashes, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
