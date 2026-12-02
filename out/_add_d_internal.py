"""付録Aの表 tab:d_internal を、本文が約束する「8セル」（$b_i$ × $\\alpha$ × $w_\\mathrm{sns}$）の版に差し替える。

現状の tab:d_internal は 4条件（$w_{\\mathrm{sns}}$ は有効のまま）× 2つの $O_0$ のみで、本文
\\ref{介入なしの変化Dの内訳（結果）}項が言う「8セル」のうち $s_b$ の行が欠けている。
本文が数値を引く「$-$0.312」「$-$0.502」は 8セル版にしか現れない値である。

値は artifacts/e2_decompose_d_ext{,_confirm}.csv から取る（out/_add_missing_tables.py と同じ入力）。
実行: python3 out/_add_d_internal.py   (冪等: 8セル版なら何もしない)
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "latex" / "5a_appendix_eval.tex"
BR = chr(92)
NL = chr(10)

CONDS = [
    ("none", "2経路あり（none）"),
    ("ABL-SNS", "$\\alpha$ のみ（ABL-SNS）"),
    ("ABL-ALPHA", "$w_{\\mathrm{sns}}$ のみ（ABL-ALPHA）"),
    ("ABL-SNS+ALPHA", "2経路なし（ABL-SNS+ALPHA）"),
]


def load(name: str) -> list[dict]:
    with open(ROOT / "artifacts" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f5(x: float) -> str:
    return ("$-$" if x < 0 else "") + f"{abs(x):.5f}"


def cell(exp: float, con: float) -> str:
    return f"{f5(exp)} ({f5(con)})"


def pick(rows: list[dict], lab: str, cond: str) -> dict:
    hits = [r for r in rows if r["label"] == lab and r["cond"] == cond]
    assert len(hits) == 1, (lab, cond, len(hits))
    return hits[0]


def gen_table(exp: list[dict], con: list[dict]) -> str:
    rows = []
    for oi, o0 in enumerate((0.8, 0.5)):
        rows.append(f"        {BR}multicolumn{{5}}{{l}}{{{BR}textbf{{$O_0={o0}$}}}} {BR}{BR}")
        for si, sb in enumerate((1.0, 0.0)):
            lab = f"sb{sb:.1f}_o{o0:.1f}"
            for key, label in CONDS:
                e, c = pick(exp, lab, key), pick(con, lab, key)
                rows.append(
                    f"        {int(sb)} & {label} & {cell(float(e['D_rate']), float(c['D_rate']))}"
                    f" & {cell(float(e['D_cont']), float(c['D_cont']))}"
                    f" & {cell(float(e['rate_init']), float(c['rate_init']))} {BR}{BR}"
                )
            if si == 0:
                rows.append(f"        {BR}midrule")
        if oi == 0:
            rows.append(f"        {BR}midrule")
    head = (
        f"{BR}begin{{table}}[htbp]{NL}"
        f"    {BR}centering{NL}"
        f"    {BR}caption{{介入なしの変化 $D$（$W=0$、探索：シード0〜29。括弧内は確認シード60〜89）}}{NL}"
        f"    {BR}label{{tab:d_internal}}{NL}"
        f"    {BR}small{NL}"
        f"    {BR}resizebox{{{BR}textwidth}}{{!}}{{{NL}"
        f"    {BR}begin{{tabular}}{{llccc}}{NL}"
        f"        {BR}toprule{NL}"
        f"        $s_b$ & 条件 & $D_{{\\mathrm{{rate}}}}$ & $D_{{\\mathrm{{cont}}}}$ & 初期賛成率 {BR}{BR}{NL}"
    )
    tail = (
        f"        {BR}bottomrule{NL}"
        f"    {BR}end{{tabular}}{NL}"
        f"    }}{NL}"
        f"{BR}end{{table}}"
    )
    return head + NL.join(rows) + NL + tail


def main() -> None:
    lines = APP.read_text(encoding="utf-8").split("\n")
    if any("介入なしの変化 $D$ の8セルの値" in l for l in lines):
        print("already 8-cell version; skip")
        return

    hits = [i for i, l in enumerate(lines) if "の4条件の値}" in l]
    assert len(hits) == 1, hits
    i0 = hits[0]
    hits = [i for i, l in enumerate(lines) if "label{tab:d_internal}" in l and i > i0]
    assert len(hits) == 1, hits
    i1 = hits[0]
    j = next(k for k in range(i1, len(lines)) if lines[k].strip() == BR + "end{table}")

    exp, con = load("e2_decompose_d_ext.csv"), load("e2_decompose_d_ext_confirm.csv")
    block = [
        BR + "subsection{介入なしの変化 $D$ の8セルの値}",
        "介入なしの変化 $D$（$W=0$）の8セル（$b_i$：$s_b=0$ と 1.0、$\\alpha$・$w_{\\mathrm{sns}}$"
        "：有効・無効）を表" + BR + "ref{tab:d_internal}に示す。従来の2×2（表" + BR + "ref{tab:d_factorial}）の4条件は、"
        "このうち $b_i$（$s_b$）と $\\alpha$ を動かし $w_{\\mathrm{sns}}$ を有効に保った、"
        "none と ABL-ALPHA（$w_{\\mathrm{sns}}$ のみ）の行である。",
        "% 値は artifacts/e2_decompose_d_ext{,_confirm}.csv から out/_add_d_internal.py で生成。",
        "",
        gen_table(exp, con),
    ]
    lines[i0 : j + 1] = block

    # 付録の対応表（tab:body_app_map の RQ1 行）だけを書き換える。
    # 因子分解の小節にある「4条件の $D$（表\ref{tab:d_internal}）」は、
    # 従来の2×2が参照する4条件を指しているため残す。
    hits = [i for i, l in enumerate(lines) if "app:rq1" in l and "4条件の $D$" in l]
    assert len(hits) == 1, hits
    lines[hits[0]] = lines[hits[0]].replace("4条件の $D$", "8セルの $D$")

    APP.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("replaced tab:d_internal with 8-cell table")


if __name__ == "__main__":
    main()
