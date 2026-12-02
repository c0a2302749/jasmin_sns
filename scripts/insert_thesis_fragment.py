"""scripts/insert_thesis_fragment.py — 論文 .tex のアンカー行の直後に断片を挿入する。

数値は artifacts/ の CSV から生成した断片（.tex フラグメント）をそのまま挿入し、
チャットやシェルを経由しないことで転記ミスを防ぐ。

実行:
  uv run python scripts/insert_thesis_fragment.py \
      --tex "C:\\Users\\manak\\Downloads\\5_evaluation(1).tex" \
      --fragment artifacts/e3_theta_share_table.tex \
      --anchor "% データ: artifacts/e3_near_threshold{,_confirm}.csv"
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="tex 断片をアンカー行の後に挿入する")
    ap.add_argument("--tex", required=True, help="挿入先の .tex")
    ap.add_argument("--fragment", required=True, help="挿入する .tex 断片")
    ap.add_argument("--anchor", required=True, help="アンカー文字列（1行に1つだけ含まれること）")
    args = ap.parse_args()

    tex = Path(args.tex)
    frag = Path(args.fragment)
    lines = tex.read_text(encoding="utf-8").split("\n")
    hits = [i for i, line in enumerate(lines) if args.anchor in line]
    if len(hits) != 1:
        raise SystemExit(f"エラー: アンカーが {len(hits)} 件ヒット（1件である必要）: {args.anchor}")

    block = frag.read_text(encoding="utf-8").rstrip("\n")
    if block in "\n".join(lines):
        raise SystemExit("エラー: 断片は既に挿入済み")

    lines.insert(hits[0] + 1, block)
    tex.write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {tex} の {hits[0] + 1} 行目の後に {frag.name} を挿入した")


if __name__ == "__main__":
    main()
