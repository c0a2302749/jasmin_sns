"""図の共通設定: 日本語フォント・配色・保存先。

scripts/fig/ 以下の再作図スクリプトが共有する。出力先は既定でリポジトリの
latex/img/（環境変数 FIG_OUT で差し替え可能）。PNG(300dpi) を書き出し、
FIG_PDF=1 で PDF も書き出す。

日本語フォントは fc-list にあっても matplotlib のキャッシュに載らないことが
あるので、scripts/fig_sim.py と同じく ~/.fonts の実ファイルを直接登録する。
Regular しか無ければ weight="bold" が通常ウェイトに退化して既存PNGと字形が
揃わないので、Bold の有無も確認する。
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("FIG_OUT") or (REPO / "latex" / "img"))
OUT.mkdir(parents=True, exist_ok=True)

_JP_PREFERRED = ("Noto Sans CJK JP", "Noto Sans JP", "IPAGothic", "IPA Pゴシック")


def _register_jp_font() -> str:
    """日本語フォントを登録し、使いたいファミリ名を返す。"""
    files: list[Path] = []
    home = Path.home() / ".fonts"
    if home.is_dir():
        for pat in ("NotoSansCJK*", "NotoSansJP*", "IPA*Gothic*", "IPA*Gothic*"):
            files += sorted(home.glob(pat))
    try:
        out = subprocess.run(["fc-list", ":lang=ja", "file", "family"],
                             capture_output=True, text=True, timeout=15)
        for line in out.stdout.splitlines():
            parts = [p.strip() for p in line.split(":")]
            if len(parts) < 2 or not parts[0]:
                continue
            rest = " ".join(parts[1:])
            if any(k in rest for k in
                   ("Noto Sans CJK JP", "Noto Sans JP", "IPAGothic", "IPA Pゴシック")):
                files.append(Path(parts[0]))
    except Exception:
        pass

    seen: set[Path] = set()
    for f in files:
        if f in seen or f.suffix.lower() not in {".otf", ".ttf", ".ttc"}:
            continue
        seen.add(f)
        if not f.is_file():
            continue
        try:
            fm.fontManager.addfont(str(f))
        except Exception:
            continue

    for want in _JP_PREFERRED:
        faces = [e for e in fm.fontManager.ttflist if e.name == want]
        if not faces:
            continue
        if not any(e.weight >= 600 for e in faces):
            print(f"[common] 警告: {want} に Bold が無いため、見出しは通常ウェイト"
                  "で描画されます（既存PNGと字形が異なります）")
        return want
    raise RuntimeError(
        "日本語フォントが見つかりません。~/.fonts に NotoSansCJKjp-Regular.otf "
        "を置くか、fc-list :lang=ja file で確認してください。")


JP_FONT = _register_jp_font()

plt.rcParams.update({
    "font.family": JP_FONT,
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# 印刷しても区別できるよう、色相と明度の両方を変えた配色（概念図用）
C = {
    "gov": "#E8EEF7",      # Governance
    "sns": "#E9F3E6",      # SNS
    "par": "#FFF3DC",      # Participant
    "rand": "#FDE9D4",     # 乱数を使う区間
    "det": "#E3EDF8",      # 乱数を使わない区間
    "neutral": "#F2F2F2",
    "edge": "#333333",
    "abl": "#B03A2E",      # Ablation の印
    "grey": "#777777",
    "treat": "#1F5FA8",
    "ctrl": "#7A7A7A",
    "accent": "#C0602A",
}

# 結果図の配色（latex/img の既存PNGから採取した実測色）
COL_E = "#1F5FA8"    # E_rate / E_total（青）
COL_G = "#2E7D32"    # W_eff = 0 となる割合（緑）
COL_P = "#8E6BBF"    # R のクリップ率（紫）
COL_A = "#C0602A"    # 注記・追加寄与の線（橙）
CI_FILL = "#D6E2EF"  # 95%信頼区間の帯
PEAK_FILL = "#F7EBE5"  # ピーク帯
SOC_FILL = "#F5E7DF"   # 追加寄与の塗り
BAR = "#6C8EBF"      # 反転シード割合の棒
ISO = "#555555"      # E_iso（灰）
REF = "#999999"      # 参照線


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    if os.environ.get("FIG_PDF"):
        fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- 概念図用
def box(ax, x, y, w, h, text, fc="#FFFFFF", ec=None, fs=9, lw=1.1, ls="-",
        weight="normal", ha="center", va="center", pad=0.6, round_=1.2, z=2,
        color="black"):
    ec = ec or C["edge"]
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad={pad},rounding_size={round_}",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    if text:
        tx = x + w / 2 if ha == "center" else x + 1.5
        ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, weight=weight,
                zorder=z + 1, color=color, linespacing=1.35)
    return p


def arrow(ax, p0, p1, color=None, lw=1.2, ls="-", style="-|>", rad=0.0, z=4, ms=10):
    color = color or C["edge"]
    ax.annotate("", xy=p1, xytext=p0, zorder=z,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls,
                                connectionstyle=f"arc3,rad={rad}",
                                shrinkA=0, shrinkB=0, mutation_scale=ms))


def label(ax, x, y, text, fs=8.5, color="black", ha="center", va="center",
          weight="normal", bg=None, z=6, style="normal"):
    kw = {}
    if bg:
        kw["bbox"] = dict(fc=bg, ec="none", pad=1.2)
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va=va, weight=weight,
            zorder=z, linespacing=1.35, style=style, **kw)


def canvas(w, h, xmax=100, ymax=60):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax
