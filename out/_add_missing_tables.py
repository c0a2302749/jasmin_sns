"""5章・6章が \\ref するが付録Aに存在しない4表を、artifacts/ の CSV から生成して挿入する。

対象:
  tab:bias_sweep_w060_confirm  <- artifacts/e1_bias_confirm.csv        (W=0.60 の16セル)
  tab:d_factorial3             <- artifacts/e2_decompose_d_ext{,_confirm}.csv
  tab:d_b_decompose            <- artifacts/e2_decompose_d_ext{,_confirm}.csv
  tab:theta_share_near         <- artifacts/e3_threshold{,_confirm}.csv,
                                  artifacts/e3_near_threshold{,_confirm}.csv

実行: python3 out/_add_missing_tables.py   (冪等: 既に label があればスキップ)
生成した表は out/tail/<name>.tex にも保存する。
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "latex" / "5a_appendix_eval.tex"
TAIL = ROOT / "out" / "tail"


def load(name: str) -> list[dict]:
    with open(ROOT / "artifacts" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f5(x: float) -> str:
    return ("$-$" if x < 0 else "") + f"{abs(x):.5f}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def sb_label(sb: float) -> str:
    return str(int(sb)) if float(sb).is_integer() else str(sb)


def paren(exp: float, con: float, fmt=f5) -> str:
    return f"{fmt(exp)} ({fmt(con)})"


# --------------------------------------------------------------- 表1: W=0.60 確認
def gen_bias_sweep_w060_confirm() -> str:
    exp = {r["label"]: r for r in load("e1_bias.csv") if float(r["W"]) == 0.6}
    con = {r["label"]: r for r in load("e1_bias_confirm.csv") if float(r["W"]) == 0.6}
    assert exp.keys() == con.keys() and len(exp) == 16, (len(exp), len(con))

    rows = []
    for si, sb in enumerate((0.0, 0.5, 1.0, 1.5)):
        for o0 in (0.5, 0.7, 0.8, 0.9):
            c = con[f"sb{sb:.1f}_o{o0:.1f}"]
            rows.append(
                "        %s & %s & %s & %s & %s & %s & %s \\\\"
                % (
                    sb_label(sb),
                    f"{o0:.1f}",
                    f5(float(c["E_rate"])),
                    f5(float(c["D_rate"])),
                    f5(float(c["obs_rate"])),
                    f3(float(c["share_rate"])),
                    f5(float(c["D_cont"])),
                )
            )
        if si < 3:
            rows.append("        \\midrule")

    # 本文の記述との照合
    diffs = [
        abs(float(exp[k]["share_rate"]) - float(con[k]["share_rate"])) for k in exp
    ]
    print("  偏り率の探索-確認 差の最大:", f"{max(diffs):.3f}", "(本文 0.015)")
    print(
        "  確認 sb=1,O0=0.8 偏り率:",
        f3(float(con["sb1.0_o0.8"]["share_rate"])),
        "(本文 0.2863)",
    )

    return (
        "\\begin{table}[htbp]\n"
        "    \\centering\n"
        "    \\caption{偏りの仮定依存（$W^*=0.60$、確認：シード60〜89）}\n"
        "    \\label{tab:bias_sweep_w060_confirm}\n"
        "    \\small\n"
        "    \\resizebox{\\textwidth}{!}{\n"
        "    \\begin{tabular}{llccccc}\n"
        "        \\toprule\n"
        "        $s_b$ & $O_0$ & $E_{\\mathrm{rate}}$ & $D_{\\mathrm{rate}}$ & "
        "$\\Delta_{\\mathrm{obs}}$ & 偏り率 & $D_{\\mathrm{cont}}$ \\\\\n"
        "        \\midrule\n" + "\n".join(rows) + "\n"
        "        \\bottomrule\n    \\end{tabular}\n    }\n\\end{table}\n"
    )


# ------------------------------------------------- 表2/3: 2×2×2 と b の経路別内訳
TERMS = [
    ("mu(b0a0s0)", "$\\mu$（内部残余）"),
    ("b主効果", "$\\beta_b$（$b_i$ 主効果）"),
    ("alpha主効果", "$\\beta_\\alpha$（$\\alpha$ 主効果）"),
    ("w_sns主効果", "$\\beta_w$（$w_{\\mathrm{sns}}$ 主効果）"),
    ("b:alpha", "$\\beta_{b\\alpha}$"),
    ("b:w_sns", "$\\beta_{bw}$"),
    ("alpha:w_sns", "$\\beta_{\\alpha w}$"),
    ("b:alpha:w_sns", "$\\beta_{b\\alpha w}$"),
]

PARTS = [
    ("b分解_b効果(孤立条件)", "直接効果（孤立条件）"),
    ("b分解_b効果(基準 a=1,s=1)", "基準条件（両経路有効）"),
    ("b分解_うち S_R 経由 (s で変わる分, a で平均)", "うち $S_R$ 経由"),
    ("b分解_うち alpha 経由 (a で変わる分, s で平均)", "うち $\\alpha$ 経由"),
]


def _cells() -> tuple[dict, dict]:
    exp = {r["label"]: r for r in load("e2_decompose_d_ext.csv")}
    con = {r["label"]: r for r in load("e2_decompose_d_ext_confirm.csv")}
    return exp, con


def _rows(entries: list[tuple[str, str]]) -> list[str]:
    """entries: (csv の label に付く接尾辞, 表示名) を O0 と指標で展開する。"""
    exp, con = _cells()
    rows = []
    for o0 in (0.8, 0.5):
        for metric in ("D_rate", "D_cont"):
            name = "$D_{\\mathrm{rate}}$" if metric == "D_rate" else "$D_{\\mathrm{cont}}$"
            vals = []
            for key, _ in entries:
                lab = f"factor3_o0{o0:.1f}_{key}"
                assert lab in exp and lab in con, lab
                vals.append(paren(float(exp[lab][metric]), float(con[lab][metric])))
            rows.append(f"        {o0:.1f} & {name} & " + " & ".join(vals) + " \\\\")
        if o0 == 0.8:
            rows.append("        \\midrule")
    return rows


def gen_d_factorial3() -> str:
    rows = _rows(TERMS)
    assert rows[0].count("&") == 9, rows[0]  # O0 + 指標 + 8項
    return (
        "\\begin{table}[htbp]\n"
        "    \\centering\n"
        "    \\caption{$D$ の2×2×2因子分解（$b_i$：$s_b=0$ と 1.0、$\\alpha$ と "
        "$w_{\\mathrm{sns}}$：有効・無効。参照水準は孤立条件（$b_i=0$・2経路ともなし）。"
        "探索：シード0〜29、括弧内は確認シード60〜89）}\n"
        "    \\label{tab:d_factorial3}\n"
        "    \\small\n"
        "    \\resizebox{\\textwidth}{!}{\n"
        "    \\begin{tabular}{llcccccccc}\n"
        "        \\toprule\n"
        "        $O_0$ & 指標 & " + " & ".join(t for _, t in TERMS) + " \\\\\n"
        "        \\midrule\n" + "\n".join(rows) + "\n"
        "        \\bottomrule\n    \\end{tabular}\n    }\n\\end{table}\n"
    )


def gen_d_b_decompose() -> str:
    exp, con = _cells()
    rows = _rows(PARTS)
    assert rows[0].count("&") == 5, rows[0]  # O0 + 指標 + 4区分
    # 本文の記述との照合
    r = exp["factor3_o00.8_b分解_b効果(孤立条件)"]["D_rate"]
    print("  O0=0.8 率 直接効果:", f5(float(r)), "(本文 -0.502)")
    r = exp["factor3_o00.8_b分解_b効果(基準 a=1,s=1)"]["D_rate"]
    print("  O0=0.8 率 基準条件:", f5(float(r)), "(本文 -0.509)")
    r = exp["factor3_o00.8_b分解_うち alpha 経由 (a で変わる分, s で平均)"]["D_rate"]
    print("  O0=0.8 率 α 経由:", f5(float(r)), "(本文 +0.094)")
    assert "factor3_o00.8_b分解_b効果(基準 a=1,s=1)" in con
    return (
        "\\begin{table}[htbp]\n"
        "    \\centering\n"
        "    \\caption{$b_i$ の効果の経路別内訳（2×2×2の8セルから。$S_R$ 経由は "
        "$w_{\\mathrm{sns}}$ の有無で変わる分を $\\alpha$ で平均、$\\alpha$ 経由は "
        "$\\alpha$ の有無で変わる分を $w_{\\mathrm{sns}}$ で平均。探索：シード0〜29、"
        "括弧内は確認シード60〜89）}\n"
        "    \\label{tab:d_b_decompose}\n"
        "    \\small\n"
        "    \\resizebox{\\textwidth}{!}{\n"
        "    \\begin{tabular}{llcccc}\n"
        "        \\toprule\n"
        "        $O_0$ & 指標 & " + " & ".join(t for _, t in PARTS) + " \\\\\n"
        "        \\midrule\n" + "\n".join(rows) + "\n"
        "        \\bottomrule\n    \\end{tabular}\n    }\n\\end{table}\n"
    )


# ------------------------------------------------------- 表4: 閾値近傍・switch
def gen_theta_share_near() -> str:
    th_e = {(r["W"], r["theta"]): r for r in load("e3_threshold.csv")}
    th_c = {(r["W"], r["theta"]): r for r in load("e3_threshold_confirm.csv")}

    def near_idx(rows: list[dict]) -> dict[tuple[str, str], dict]:
        """(condition, theta) -> 行（$\\delta$=0.1、$W$=1.0）。
        近傍割合が $W$ に依存せず、switch が $\delta$ に依存しないことを確認する。"""
        out = {}
        for r in rows:
            if r["delta"] != "0.1":
                continue
            for other in rows:
                if other["condition"] == r["condition"] and other["theta"] == r["theta"]:
                    # switch は delta に依存しない（同じ $W$ なら）
                    if other["W"] == r["W"]:
                        assert other["switch_mean"] == r["switch_mean"], r
                    # 近傍割合は同一 delta なら W に依存しない
                    if other["delta"] == r["delta"]:
                        assert other["frac_ctrl_mean"] == r["frac_ctrl_mean"], r
            if r["W"] == "1.0":
                out[(r["condition"], r["theta"])] = r
        return out

    ne = near_idx(load("e3_near_threshold.csv"))
    nc = near_idx(load("e3_near_threshold_confirm.csv"))

    rows = []
    for seed, ths, nr in (("探索", th_e, ne), ("確認", th_c, nc)):
        for theta in ("0.3", "0.4", "0.5", "0.6", "0.7"):
            t06 = float(ths[("0.6", theta)]["amp_share"])
            t10 = float(ths[("1.0", theta)]["amp_share"])
            none, iso = nr[("none", theta)], nr[("ABL-SNS+ALPHA", theta)]
            fc, fi = float(none["frac_ctrl_mean"]), float(iso["frac_ctrl_mean"])
            sw_n, sw_i = float(none["switch_mean"]), float(iso["switch_mean"])
            rows.append(
                "        %s & %s & %.3f & %.3f & %s [%s, %s] & %s [%s, %s] & %s & %s & %s \\\\"
                % (
                    seed,
                    theta,
                    t06,
                    t10,
                    f3(fc),
                    f3(float(none["frac_ctrl_lo"])),
                    f3(float(none["frac_ctrl_hi"])),
                    f3(fi),
                    f3(float(iso["frac_ctrl_lo"])),
                    f3(float(iso["frac_ctrl_hi"])),
                    f2(fc / fi),
                    f3(sw_n),
                    f3(sw_i),
                )
            )
        rows.append("        \\midrule")
    rows.pop()  # 末尾の \midrule

    # 既存の成果物 artifacts/e3_theta_share_table.tex の値と照合
    frag = (ROOT / "artifacts" / "e3_theta_share_table.tex").read_text(encoding="utf-8")
    for line in rows:
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        if cells[0] == "探索":
            probe = cells[1] + " & " + " & ".join(cells[2:7])
            assert probe in frag.replace("  ", " "), (probe,)

    # 本文の記述との照合
    print(
        "  switch θ=0.5 none/孤立 (探索):",
        f3(float(ne[("none", "0.5")]["switch_mean"])),
        f3(float(ne[("ABL-SNS+ALPHA", "0.5")]["switch_mean"])),
        "/ (確認):",
        f3(float(nc[("none", "0.5")]["switch_mean"])),
        f3(float(nc[("ABL-SNS+ALPHA", "0.5")]["switch_mean"])),
        "(本文 0.118/0.005, 0.114/0.007)",
    )

    return (
        "\\begin{table}[htbp]\n"
        "    \\centering\n"
        "    \\caption{二値化閾値ごとの増幅割合と、閾値近傍・閾値またぎの参加者割合"
        "（近傍は $T^{*}$ での $|O-\\theta|<0.10$ の割合、switch は $T^{*}$ で介入あり・"
        "なしが $\\theta$ の反対側にいる割合（$W=1.00$）。併記した区間は95\\%信頼区間。"
        "近傍割合は介入なしの軌跡から数えるため $W$ に依存しない）}\n"
        "    \\label{tab:theta_share_near}\n"
        "    \\small\n"
        "    \\resizebox{\\textwidth}{!}{\n"
        "    \\begin{tabular}{llccccccc}\n"
        "        \\toprule\n"
        "        シード & $\\theta$ & $s_{\\mathrm{soc}}$ ($W=0.60$) & "
        "$s_{\\mathrm{soc}}$ ($W=1.00$) & none 近傍 & 孤立 近傍 & 比（none/孤立） & "
        "switch none & switch 孤立 \\\\\n"
        "        \\midrule\n" + "\n".join(rows) + "\n"
        "        \\bottomrule\n    \\end{tabular}\n    }\n\\end{table}\n"
    )


# ------------------------------------------------------------------ 挿入
def main() -> None:
    text = APP.read_text(encoding="utf-8")
    TAIL.mkdir(parents=True, exist_ok=True)

    def insert(anchor: str, lead: str, body: str) -> None:
        nonlocal text
        assert text.count(anchor) == 1, f"anchor が一意でない: {anchor[:40]}"
        text = text.replace(anchor, lead + body + "\n" + anchor, 1)

    # 1) W=0.60 確認の16セル（tab:bias_sweep の直後）
    if "tab:bias_sweep_w060_confirm" not in text:
        body = gen_bias_sweep_w060_confirm()
        (TAIL / "bias_sweep_w060_confirm.tex").write_text(body, encoding="utf-8")
        insert(
            "表\\ref{tab:bias_sweep}の続きとして",
            "確認シード（60〜89）の $W=0.60$ の16セルを"
            "表\\ref{tab:bias_sweep_w060_confirm}に示す。\n\n",
            body,
        )

    # 2) 2×2×2 の因子分解と b の経路別内訳（従来の2×2の表の前）
    if "tab:d_factorial3" not in text:
        lead = (
            "8セル（$b_i$：$s_b=0$ と 1.0、$\\alpha$・$w_{\\mathrm{sns}}$：有効・無効）の"
            "$D$ から、参照水準を孤立条件（$b_i=0$・2経路ともなし）とした2×2×2の因子分解を"
            "表\\ref{tab:d_factorial3}に、$b_i$ の効果の経路別の内訳を"
            "表\\ref{tab:d_b_decompose}に示す。\n\n"
        )
        body = gen_d_factorial3() + "\n" + gen_d_b_decompose()
        (TAIL / "d_factorial3.tex").write_text(gen_d_factorial3(), encoding="utf-8")
        (TAIL / "d_b_decompose.tex").write_text(gen_d_b_decompose(), encoding="utf-8")
        insert(
            "本文の\\ref{介入なしの変化Dの内訳（結果）}項の数値表である。参照水準は",
            lead,
            body,
        )

    # 3) 閾値ごとの増幅割合・switch・近傍割合（tab:theta_sweep の後、頑健性の節の前）
    if "tab:theta_share_near" not in text:
        body = gen_theta_share_near()
        (TAIL / "theta_share_near.tex").write_text(body, encoding="utf-8")
        insert(
            "\\subsection{分解の頑健性の数値と図}",
            "本文の\\ref{追加寄与割合の閾値依存（結果）}項で用いた、二値化閾値ごとの"
            "増幅割合と、閾値またぎ（switch）、閾値近傍の参加者割合の数値を"
            "表\\ref{tab:theta_share_near}に示す。\n\n",
            body,
        )

    APP.write_text(text, encoding="utf-8", newline="\n")
    print("updated", APP)


if __name__ == "__main__":
    main()
