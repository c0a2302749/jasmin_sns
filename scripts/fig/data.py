"""図5.3・図5.7・図5.8 の数値をリポジトリ内の一次資料から読む。

出所は次の2つだけで、図側で数値を手書きしない（表と図が食い違うのを防ぐ）。

- latex/5a_appendix_eval.tex の表 tab:s1_sweep（図5.3）、tab:s2_points（図5.7）
- logs/21_decomp_main.log の総効果の分解 20 点（図5.8）

表とログは相互に検算する（check()）。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TEX = REPO / "latex" / "5a_appendix_eval.tex"
LOG = REPO / "logs" / "21_decomp_main.log"

_CI = re.compile(r"(-?\d+\.\d+)\s*\[\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*\]")
_LOG_ROW = re.compile(
    r"^\s*(\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
    r"\[\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*\]\s+(-?\d+\.\d+)")


def _num(s: str) -> float:
    """`$-$0.02967` のような表セルを float にする。"""
    return float(s.replace("$", "").replace("−", "-").strip())


def _table_rows(label: str) -> list[list[str]]:
    text = TEX.read_text(encoding="utf-8")
    i = text.index(f"\\label{{{label}}}")
    seg = text[i:text.index("\\end{tabular}", i)]
    rows = []
    for line in seg.splitlines():
        line = line.strip()
        if "&" not in line or line.startswith("%"):
            continue
        rows.append([c.strip() for c in line.rstrip("\\").split("&")])
    return rows


def s1_sweep() -> dict:
    """シナリオ1の W 走査（表 tab:s1_sweep、シード0〜29）。"""
    d = {"W": [], "E": [], "lo": [], "hi": [], "weff0": [], "clip": []}
    for cells in _table_rows("tab:s1_sweep"):
        try:
            w = _num(cells[0])
        except ValueError:
            continue  # 見出し行
        m = re.fullmatch(r"\[([^,]+),\s*([^\]]+)\]", cells[2].replace("$", "").strip())
        if m is None:
            raise ValueError(f"tab:s1_sweep の信頼区間を解釈できません: {cells[2]!r}")
        d["W"].append(w)
        d["E"].append(_num(cells[1]))
        d["lo"].append(_num(m.group(1)))
        d["hi"].append(_num(m.group(2)))
        d["weff0"].append(_num(cells[4]))
        d["clip"].append(_num(cells[5]))
    if len(d["W"]) != 20:
        raise ValueError(f"tab:s1_sweep の行数が20ではありません: {len(d['W'])}")
    return {k: np.asarray(v, float) for k, v in d.items()}


def s2_points() -> dict:
    """シナリオ2の20点走査（表 tab:s2_points）。探索（0〜29）と確認（60〜89）。"""
    d = {"W": [], "E": [], "lo": [], "hi": [],
         "E_conf": [], "lo_conf": [], "hi_conf": [],
         "flip": [], "flip_conf": [], "n": []}
    for cells in _table_rows("tab:s2_points"):
        try:
            w = _num(cells[0])
        except ValueError:
            continue  # 見出し行
        m1 = _CI.search(cells[1].replace("$", ""))
        m2 = _CI.search(cells[2].replace("$", ""))
        if m1 is None or m2 is None:
            raise ValueError(f"tab:s2_points のセルを解釈できません: {cells[1:3]!r}")
        f1, n1 = (int(v) for v in cells[3].split("/"))
        f2, n2 = (int(v) for v in cells[4].split("/"))
        d["W"].append(w)
        d["E"].append(float(m1.group(1)))
        d["lo"].append(float(m1.group(2)))
        d["hi"].append(float(m1.group(3)))
        d["E_conf"].append(float(m2.group(1)))
        d["lo_conf"].append(float(m2.group(2)))
        d["hi_conf"].append(float(m2.group(3)))
        d["flip"].append(f1)
        d["flip_conf"].append(f2)
        d["n"].append(n1)
        if n1 != n2:
            raise ValueError(f"tab:s2_points のシード数が不一致: {cells[3:5]!r}")
    if len(d["W"]) != 20:
        raise ValueError(f"tab:s2_points の行数が20ではありません: {len(d['W'])}")
    return {k: np.asarray(v, float) for k, v in d.items()}


def decomposition() -> dict:
    """総効果の分解 20 点（logs/21_decomp_main.log、シード0〜29）。

    ログの E_direct 列が本文の E_iso（参加者を独立した条件の効果）。
    """
    d = {"W": [], "E_total": [], "E_iso": [], "dE": [], "lo": [], "hi": [],
         "s_soc_log": []}
    for line in LOG.read_text(encoding="utf-8").splitlines():
        m = _LOG_ROW.match(line)
        if m is None:
            continue
        w, et, ei, de, lo, hi, s = (float(g) for g in m.groups())
        d["W"].append(w)
        d["E_total"].append(et)
        d["E_iso"].append(ei)
        d["dE"].append(de)
        d["lo"].append(lo)
        d["hi"].append(hi)
        d["s_soc_log"].append(s)
    if len(d["W"]) != 20:
        raise ValueError(f"logs/21_decomp_main.log の行数が20ではありません: {len(d['W'])}")
    out = {k: np.asarray(v, float) for k, v in d.items()}
    # 追加寄与割合は定義どおり 1 - E_iso/E_total から計算する
    out["s_soc"] = 1.0 - out["E_iso"] / out["E_total"]
    return out


def check() -> None:
    """表とログの整合を検算する（図を描く前に呼ぶ）。"""
    s1, dec = s1_sweep(), decomposition()
    if not np.allclose(s1["W"], dec["W"]):
        raise AssertionError("表 tab:s1_sweep とログの W が一致しません")
    if not np.allclose(s1["E"], dec["E_total"]):
        raise AssertionError("表 tab:s1_sweep の E_rate とログの E_total が一致しません")
    rounded = np.round(dec["s_soc"], 2)
    if not np.allclose(rounded, dec["s_soc_log"]):
        raise AssertionError(
            f"追加寄与割合がログの増幅割合列と一致しません: "
            f"{rounded[rounded != dec['s_soc_log']]}")
    s2 = s2_points()
    if not np.all(np.diff(s2["W"]) > 0):
        raise AssertionError("tab:s2_points の W が単調増加ではありません")


if __name__ == "__main__":
    check()
    a, b, c = s1_sweep(), s2_points(), decomposition()
    print("s1_sweep:", len(a["W"]), "点  E range", a["E"].min(), a["E"].max())
    print("s2_points:", len(b["W"]), "点  反転(探索)", (b["flip"] / b["n"]).round(3))
    print("decomposition: s_soc", c["s_soc"].round(3))
