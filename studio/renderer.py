"""Safe declarative FigureSpec renderer & dual-auditor for Figure Studio.

Security & hygiene:
- Zero eval()/exec() — only declarative JSON specs and numeric arrays.
- Uses Matplotlib Agg backend + Type-42 editable vector PDF/SVG exports.
- Runs critic/ (compliance) and aesthetic/ (craft + De-AI) strictly separately.
"""

from __future__ import annotations

import base64
import io
import json
import pprint
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from aesthetic import score_aesthetic_image
from aesthetic.deai_features import extract_deai_dict
from templates.topjournal_styles import (
    _ensure_glyph_font,
    _resolve_publication_sans_chain,
    _sanitize_scripts_for_active_font,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_RENDER_LOCK = threading.Lock()
_CRITIC_EVAL_FN = None


def _get_critic_eval():
    global _CRITIC_EVAL_FN
    if _CRITIC_EVAL_FN is None:
        from critic.score_figure import evaluate_figure

        _CRITIC_EVAL_FN = evaluate_figure
    return _CRITIC_EVAL_FN

PALETTES: Dict[str, List[str]] = {
    "focus_grey_blue": ["#0B4F8A", "#D55E00", "#8C98A4", "#A6B0BA", "#C2CAD2", "#D5DBE1"],
    "okabe_ito": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"],
    "nature_muted": ["#3C5488", "#E64B35", "#00A087", "#4DBBD5", "#F39B7F", "#8491B4"],
    "lancet_slate": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#ADB6B6"],
    "copernicus_earth": ["#2B5C8F", "#C85A32", "#4E8D7C", "#B89B5E", "#6F7C8A", "#9EB0C2"],
    "morandi_earth": ["#486E91", "#C06C46", "#6F9280", "#C29E5E", "#8E969E", "#A7BFCF"],
    "rdbu8_slate": ["#2166AC", "#D6604D", "#64748B", "#4393C3", "#B2182B", "#94A3B8"],
    "monochrome_ink": ["#11161C", "#4E5B68", "#7E8B97", "#A3AEB8", "#C1C9D0", "#D9DFE4"],
    "default_mpl_compare": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"],
}

CHART_TYPES: List[str] = [
    "trajectory_focus_grey",
    "bar_dot_delta",
    "dot_ci_forest",
    "grouped_comparison",
    "scatter_ols",
    "shape_for_box_arch",
]

MM_TO_IN = 1.0 / 25.4


def demo_payload() -> Dict[str, Any]:
    """Built-in clearly labeled synthetic demonstration data for instant preview."""
    return {
        "note": "Synthetic demo dataset (replace by uploading any CSV/TSV/JSON file).",
        "spec": {
            "chart_type": "trajectory_focus_grey",
            "title": "Proposed method sustains higher validation accuracy across epochs",
            "subtitle": "Synthetic demo data (n=5 runs per curve; mean shown with direct end labels)",
            "xlabel": "Training epoch",
            "ylabel": "Validation score (%)",
            "source_note": "Demo data — replace with your own CSV via Upload Data.",
            "palette": "focus_grey_blue",
            "hero_index": 0,
            "width_mm": 183,
            "aspect": 1.85,
            "font_pt": 8.0,
            "direct_labels": True,
            "show_grid": True,
            "keep_box_spines": False,
            "show_raw_points": True,
            "grayscale_preview": False,
        },
        "data": {
            "series": [
                {"name": "Proposed", "x": [0, 10, 20, 30, 40, 50], "y": [58.0, 74.2, 83.5, 88.1, 90.4, 91.6]},
                {"name": "Baseline A", "x": [0, 10, 20, 30, 40, 50], "y": [57.5, 69.8, 76.4, 80.2, 82.0, 82.8]},
                {"name": "Baseline B", "x": [0, 10, 20, 30, 40, 50], "y": [56.2, 66.5, 73.1, 76.5, 78.0, 79.1]},
                {"name": "Ablation", "x": [0, 10, 20, 30, 40, 50], "y": [57.8, 71.4, 79.2, 83.1, 85.0, 85.9]},
            ],
            "groups": [
                {"name": "Control", "values": [41.2, 44.5, 39.8, 43.1, 45.0, 42.3]},
                {"name": "Dose Low", "values": [49.4, 52.1, 47.9, 53.5, 50.8, 51.6]},
                {"name": "Dose High", "values": [61.5, 64.2, 59.8, 66.1, 63.4, 62.7]},
                {"name": "Combined", "values": [70.2, 73.8, 69.1, 72.4, 74.5, 71.9]},
            ],
            "scatter": {
                "x": [1.0, 1.8, 2.5, 3.1, 3.9, 4.4, 5.2, 5.8, 6.5, 7.1, 7.8, 8.6],
                "y": [2.1, 2.9, 3.3, 4.2, 4.8, 5.4, 6.1, 6.8, 7.2, 8.1, 8.5, 9.3],
            },
        },
    }


def _build_colors(palette_name: str, n: int, hero_idx: int) -> List[str]:
    pal = PALETTES.get(palette_name, PALETTES["focus_grey_blue"])
    if palette_name == "focus_grey_blue":
        colors = ["#9AA5B1"] * n
        if 0 <= hero_idx < n:
            colors[hero_idx] = "#0B4F8A"
        return colors
    return [pal[i % len(pal)] for i in range(n)]


def _safe_float(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except Exception:
        return default
    if not np.isfinite(v):
        return default
    return float(np.clip(v, lo, hi))


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _has_cjk(*texts: object) -> bool:
    for t in texts:
        if t is None:
            continue
        if isinstance(t, str):
            for ch in t:
                code = ord(ch)
                if 0x2E80 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF or 0xF900 <= code <= 0xFAFF or 0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFFEF:
                    return True
        elif isinstance(t, (list, tuple)):
            if _has_cjk(*t):
                return True
        elif isinstance(t, dict):
            if _has_cjk(*t.values()):
                return True
    return False


def _fmt_num(val: float, span: float, unicode_minus: bool = True) -> str:
    if span < 0.05:
        s = f"{val:.4f}"
    elif span < 1.0:
        s = f"{val:.3f}"
    elif span < 10.0:
        s = f"{val:.2f}"
    else:
        s = f"{val:.1f}"
    if unicode_minus and s.startswith("-"):
        # Avoid "-0.0" displaying with a minus sign
        if float(val) != 0.0 and s.lstrip("-") != "0" and float(s) != 0.0:
            return "\u2212" + s[1:]
        return s[1:]
    return s


def _draw_empty_notice(ax: plt.Axes, message: str = "No finite data points to display", font_pt: float = 8.0) -> None:
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", fontsize=font_pt, color="#616E7C")
    ax.set_xticks([])
    ax.set_yticks([])


def _create_figure(spec: Dict[str, Any], data: Dict[str, Any]) -> plt.Figure:
    spec = spec if isinstance(spec, dict) else {}
    data = data if isinstance(data, dict) else {}
    chart_type = str(spec.get("chart_type", "trajectory_focus_grey"))
    if chart_type not in CHART_TYPES:
        chart_type = "trajectory_focus_grey"

    width_mm = _safe_float(spec.get("width_mm", 183), 183.0, 75.0, 220.0)
    aspect = _safe_float(spec.get("aspect", 1.75), 1.75, 0.9, 2.4)
    w_in = width_mm * MM_TO_IN
    h_in = max(2.2, w_in / aspect)
    font_pt = _safe_float(spec.get("font_pt", 8.0), 8.0, 6.0, 12.0)

    palette_name = str(spec.get("palette", "focus_grey_blue"))
    hero_idx = _safe_int(spec.get("hero_index", 0), 0)
    direct_labels = bool(spec.get("direct_labels", True))
    show_grid = bool(spec.get("show_grid", True))
    keep_box_spines = bool(spec.get("keep_box_spines", False))
    show_raw = bool(spec.get("show_raw_points", True))

    title = str(spec.get("title", "")).strip()
    subtitle = str(spec.get("subtitle", "")).strip()
    xlabel = str(spec.get("xlabel", "X")).strip()
    ylabel = str(spec.get("ylabel", "Y")).strip()
    source_note = str(spec.get("source_note", "")).strip()

    defaults = demo_payload()["data"]
    series = data["series"] if isinstance(data.get("series"), list) else defaults["series"]
    groups = data["groups"] if isinstance(data.get("groups"), list) else defaults["groups"]
    scat = data["scatter"] if isinstance(data.get("scatter"), dict) else defaults["scatter"]

    plt.rcdefaults()
    is_default_cmp = palette_name == "default_mpl_compare"
    base_chain = ["DejaVu Sans"] if is_default_cmp else list(_resolve_publication_sans_chain())
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": base_chain,
            "mathtext.fontset": "stixsans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False if is_default_cmp else True,
            "axes.linewidth": 0.9 if is_default_cmp else 0.8,
            "axes.edgecolor": "#11161C" if is_default_cmp else "#232B33",
        }
    )

    # Promote a glyph-complete CJK/Unicode font to index 0 so PNG, SVG, and Type-42 PDF
    # render Chinese, English, symbols (e.g. +/-, degrees, Greek), and scripts with zero tofu.
    active_names = [s.get("name", "") for s in series if isinstance(s, dict)] + [
        g.get("name", "") for g in groups if isinstance(g, dict)
    ]
    _ensure_glyph_font(title, subtitle, xlabel, ylabel, source_note, active_names)
    title, subtitle, xlabel, ylabel, source_note = _sanitize_scripts_for_active_font(
        title, subtitle, xlabel, ylabel, source_note
    )
    cjk_active = _has_cjk(title, subtitle, xlabel, ylabel, source_note, active_names)

    fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300, facecolor="#FFFFFF")
    left_margin = 0.21 if (chart_type == "dot_ci_forest" and cjk_active) else (0.19 if chart_type == "dot_ci_forest" else 0.14)
    right_margin = (0.80 if cjk_active else 0.83) if (direct_labels and chart_type == "trajectory_focus_grey") else 0.96
    top_margin = 0.80 if (title and subtitle) else (0.86 if title else 0.94)
    fig.subplots_adjust(left=left_margin, right=right_margin, top=top_margin, bottom=0.19)

    title_x = 0.04 if chart_type == "dot_ci_forest" else 0.14
    if title:
        fig.text(title_x, 0.94, title, fontsize=font_pt + 2.0, fontweight="bold", color="#11161C", va="top")
    if subtitle:
        fig.text(title_x, 0.88, subtitle, fontsize=max(6.2, font_pt - 0.9), color="#52606D", va="top")
    if source_note:
        fig.text(title_x, 0.035, source_note, fontsize=max(6.0, font_pt - 1.6), color="#616E7C", va="bottom")

    if chart_type == "shape_for_box_arch":
        from templates.shape_for_box import (
            _draw_corpus_cards,
            _draw_document_script,
            _draw_plot_canvas,
            _draw_radar_pentagon,
            _draw_shield_gate,
            _draw_stacked_files,
            _draw_table,
            _ortho_arrow,
        )
        from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

        plt.close(fig)
        if is_default_cmp:
            # Render intentional legacy uniform 6-box soup for instant live A/B comparison
            fig = plt.figure(figsize=(w_in, max(2.8, w_in * 0.56)), dpi=300, facecolor="#FFFFFF")
            ax = fig.add_axes([0.04, 0.08, 0.92, 0.72])
            ax.set_xlim(0.0, 9.0)
            ax.set_ylim(0.0, 3.6)
            ax.set_aspect("equal")
            ax.axis("off")
            if title:
                fig.text(0.05, 0.94, title, fontsize=font_pt + 2.0, fontweight="bold", color="#11161C", va="top")
            if subtitle:
                fig.text(0.05, 0.87, subtitle, fontsize=max(6.2, font_pt - 0.9), color="#52606D", va="top")
            if source_note:
                fig.text(0.05, 0.03, source_note, fontsize=max(6.0, font_pt - 1.6), color="#616E7C", va="bottom")
            cols_def = [
                ("(a) Intake", [("Data Intake", "CSV / GB18030", "#C6E0F5"), ("Corpus Index", "8,000 CC-BY", "#C6E0F5")]),
                ("(b) Render", [("Matplotlib", "PNG/PDF/SVG", "#C8EAD3"), ("Origin Handoff", "UTF-8-SIG", "#DDD4F0")]),
                ("(c) Audit", [("Critic Gate", "L1+L2", "#FBD9A5"), ("Aesthetic", "5-Axis+DeAI", "#F9CFCB")]),
            ]
            for ci, (hdr, items_c) in enumerate(cols_def):
                bx = 0.35 + ci * 2.95
                ax.text(bx + 1.15, 3.30, hdr, ha="center", va="center", fontsize=font_pt + 0.3, fontweight="bold", color="#232B33")
                for ri, (nt, nd, fc) in enumerate(items_c):
                    by = 2.05 - ri * 1.15
                    ax.add_patch(FancyBboxPatch((bx, by), 2.30, 0.82, boxstyle="round,pad=0.0,rounding_size=0.06", facecolor=fc, edgecolor="#232B33", linewidth=1.1))
                    ax.text(bx + 1.15, by + 0.50, nt, ha="center", va="center", fontsize=font_pt, fontweight="bold", color="#11161C")
                    ax.text(bx + 1.15, by + 0.24, nd, ha="center", va="center", fontsize=max(6.0, font_pt - 1.0), color="#3E4C59")
                if ci < 2:
                    _ortho_arrow(ax, [(bx + 2.36, 1.88), (bx + 2.88, 1.88)], color="#232B33", lw=1.2)
            # Redundant 5-color bottom legend bar
            ax.add_patch(FancyBboxPatch((0.35, 0.12), 8.20, 0.46, boxstyle="round,pad=0.0,rounding_size=0.05", facecolor="#FFFFFF", edgecolor="#232B33", linewidth=1.0))
            for li, (lnm, lfc) in enumerate([("Data", "#C6E0F5"), ("MPL", "#C8EAD3"), ("Origin", "#DDD4F0"), ("Critic", "#FBD9A5"), ("Aesthetic", "#F9CFCB")]):
                lx = 0.65 + li * 1.62
                ax.add_patch(Rectangle((lx, 0.25), 0.22, 0.20, facecolor=lfc, edgecolor="#232B33", linewidth=0.9))
                ax.text(lx + 0.32, 0.35, lnm, ha="left", va="center", fontsize=max(6.0, font_pt - 0.8), color="#232B33")
            return fig

        # Declarative shape-for-box De-AI architecture
        pal_arch = PALETTES.get(palette_name, PALETTES["focus_grey_blue"])
        hero_c = pal_arch[0] if palette_name != "focus_grey_blue" else "#0B4F8A"
        fig = plt.figure(figsize=(w_in, max(2.8, w_in * 0.54)), dpi=300, facecolor="#FFFFFF")
        ax = fig.add_axes([0.02, 0.06, 0.96, 0.74])
        ax.set_xlim(0.0, 8.64)
        ax.set_ylim(0.0, 3.80)
        ax.set_aspect("equal")
        ax.axis("off")
        if title:
            fig.text(0.04, 0.945, title, fontsize=font_pt + 2.0, fontweight="bold", color="#11161C", va="top")
        if subtitle:
            fig.text(0.04, 0.875, subtitle, fontsize=max(6.2, font_pt - 0.9), color="#52606D", va="top")
        if source_note:
            fig.text(0.04, 0.028, source_note, fontsize=max(6.0, font_pt - 1.6), color="#616E7C", va="bottom")

        hdrs = [(0.92, "1. 数据摄入"), (3.16, "2. 双轨渲染"), (5.72, "3. 隔离双审（核心区）"), (7.94, "4. 产物")] if cjk_active else [(0.92, "1. Intake"), (3.16, "2. Render"), (5.72, "3. Isolated Dual Audit"), (7.94, "4. Output")]
        for hx, ht in hdrs:
            ax.text(hx, 3.55, ht, ha="center", va="center", fontsize=max(6.8, font_pt), fontweight="bold", color="#232B33")

        _draw_corpus_cards(ax, 0.92, 2.48)
        ax.text(0.92, 1.98, "8,000 CC-BY 图库" if cjk_active else "8,000 CC-BY Corpus", ha="center", va="center", fontsize=max(6.2, font_pt - 0.9), color="#232B33")
        ax.text(0.92, 1.77, "50 模板 · 质心检索" if cjk_active else "50 templates · centroids", ha="center", va="center", fontsize=max(5.8, font_pt - 1.8), color="#616E7C")
        _draw_table(ax, 0.92, 0.96, tone="sky")
        ax.text(0.92, 0.44, "CSV / TSV / XLSX", ha="center", va="center", fontsize=max(6.2, font_pt - 0.9), fontweight="bold", color="#232B33")
        ax.text(0.92, 0.23, "UTF-8-SIG · GB18030", ha="center", va="center", fontsize=max(5.8, font_pt - 1.8), color="#616E7C")

        _draw_plot_canvas(ax, 3.16, 2.48)
        ax.text(3.16, 1.92, "Matplotlib 主引擎" if cjk_active else "Matplotlib Engine", ha="center", va="center", fontsize=max(6.5, font_pt - 0.6), fontweight="bold", color=hero_c)
        ax.text(3.16, 1.70, "CJK 自动提权 · 真负号" if cjk_active else "Auto CJK · true minus", ha="center", va="center", fontsize=max(5.8, font_pt - 1.8), color="#616E7C")
        _draw_document_script(ax, 3.16, 0.96, tone="lavender")
        ax.text(3.16, 0.44, "Origin 交接包" if cjk_active else "Origin Handoff (opt.)", ha="center", va="center", fontsize=max(6.1, font_pt - 1.0), color="#232B33")
        ax.text(3.16, 0.23, "带单位表头 + LabTalk" if cjk_active else "Units CSV + LabTalk", ha="center", va="center", fontsize=max(5.8, font_pt - 1.8), color="#616E7C")

        ax.add_patch(FancyBboxPatch((4.38, 0.30), 2.68, 2.94, boxstyle="round,pad=0.0,rounding_size=0.07", facecolor="#F4F6F9", edgecolor="#232B33", linewidth=1.15, zorder=1))
        _draw_shield_gate(ax, 4.98, 2.52, tone="amber")
        ax.text(5.46, 2.70, "Critic 合规门控" if cjk_active else "Critic Gate", ha="left", va="center", fontsize=max(6.8, font_pt - 0.2), fontweight="bold", color="#232B33", zorder=5)
        ax.text(5.46, 2.44, "L1 静态 + PDF 碰撞" if cjk_active else "L1 static + PDF OBB", ha="left", va="center", fontsize=max(5.9, font_pt - 1.7), color="#616E7C", zorder=5)
        ax.text(5.46, 2.22, "L2 轻量网络 · PASS/FAIL" if cjk_active else "L2 net · PASS / FAIL", ha="left", va="center", fontsize=max(5.9, font_pt - 1.7), color="#232B33", zorder=5)
        ax.add_patch(Rectangle((5.46, 1.98), 1.32, 0.085, facecolor="#E1E6EC", edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((5.46, 1.98), 1.12, 0.085, facecolor="#E69F00", edgecolor="#232B33", linewidth=0.55, zorder=5))

        iso_txt = "物理隔离 · 零权重共享" if cjk_active else "Physically Isolated"
        ax.plot([4.54, 6.90], [1.66, 1.66], color="#B91C1C", linewidth=1.15, linestyle=(0, (4, 2.5)), zorder=4)
        pw = 1.48 if cjk_active else 1.46
        ax.add_patch(FancyBboxPatch((5.72 - pw / 2, 1.54), pw, 0.24, boxstyle="round,pad=0.0,rounding_size=0.04", facecolor="#FFFFFF", edgecolor="#B91C1C", linewidth=0.75, zorder=5))
        ax.text(5.72, 1.66, iso_txt, ha="center", va="center", fontsize=max(5.8, font_pt - 1.9), fontweight="bold", color="#991B1B", zorder=6)

        _draw_radar_pentagon(ax, 4.98, 0.96, tone="coral")
        ax.text(5.46, 1.14, "Aesthetic + 去 AI" if cjk_active else "Aesthetic + De-AI", ha="left", va="center", fontsize=max(6.8, font_pt - 0.2), fontweight="bold", color="#232B33", zorder=5)
        ax.text(5.46, 0.88, "5 轴构图 (0–10)" if cjk_active else "5-axis craft (0-10)", ha="left", va="center", fontsize=max(5.9, font_pt - 1.7), color="#616E7C", zorder=5)
        ax.text(5.46, 0.66, "12 维特征 · 独立退出码" if cjk_active else "12-d features · isolated", ha="left", va="center", fontsize=max(5.9, font_pt - 1.7), color="#232B33", zorder=5)
        for si, sc in enumerate((hero_c, "#9AA5B1", "#D55E00")):
            ax.add_patch(Circle((5.54 + si * 0.19, 0.44), 0.055, facecolor=sc, edgecolor="#232B33", linewidth=0.6, zorder=5))
        ax.text(6.12, 0.44, "克制色板" if cjk_active else "Restrained", ha="left", va="center", fontsize=max(5.6, font_pt - 2.1), color="#616E7C", zorder=5)

        _draw_stacked_files(ax, 7.94, 2.02, file_labels=["PDF", "PNG", ".py"], tone="mint")
        ax.text(7.94, 1.38, "可编辑矢量 & 脚本" if cjk_active else "Vector & Script", ha="center", va="center", fontsize=max(6.1, font_pt - 1.0), fontweight="bold", color="#232B33")
        ax.text(7.94, 1.16, "子进程真跑校验" if cjk_active else "Subprocess-verified", ha="center", va="center", fontsize=max(5.8, font_pt - 1.8), color="#616E7C")

        _ortho_arrow(ax, [(1.38, 2.58), (2.47, 2.58)], color="#9AA5B1", lw=1.0, ls="--")
        ax.text(1.92, 2.71, "参考" if cjk_active else "Ref", ha="center", va="bottom", fontsize=max(5.8, font_pt - 1.8), color="#616E7C")
        ax.plot([1.40, 2.02], [0.96, 0.96], color="#232B33", linewidth=1.45, zorder=2)
        _ortho_arrow(ax, [(2.02, 0.96), (2.02, 2.34), (2.47, 2.34)], color="#232B33", lw=1.45)
        ax.text(2.11, 1.82, "解码" if cjk_active else "Decode", ha="left", va="center", fontsize=max(5.9, font_pt - 1.7), color="#232B33")
        _ortho_arrow(ax, [(2.02, 0.96), (2.63, 0.96)], color="#6F7C8A", lw=0.95, ls=(0, (3, 2)))
        ax.text(2.32, 1.09, "导出" if cjk_active else "Export", ha="center", va="bottom", fontsize=max(5.8, font_pt - 1.8), color="#616E7C")
        ax.plot([3.83, 4.09], [2.48, 2.48], color="#232B33", linewidth=1.45, zorder=2)
        _ortho_arrow(ax, [(4.09, 2.48), (4.34, 2.48)], color="#232B33", lw=1.45)
        _ortho_arrow(ax, [(4.09, 2.48), (4.09, 0.96), (4.34, 0.96)], color="#232B33", lw=1.15)
        ax.text(4.09, 2.64, "双审" if cjk_active else "Audit", ha="center", va="bottom", fontsize=max(5.9, font_pt - 1.7), color="#232B33")
        _ortho_arrow(ax, [(7.10, 2.02), (7.52, 2.02)], color="#232B33", lw=1.45)
        ax.text(7.31, 2.19, "交付" if cjk_active else "Emit", ha="center", va="bottom", fontsize=max(5.9, font_pt - 1.7), color="#232B33")
        return fig

    if chart_type == "trajectory_focus_grey":
        valid_series = []
        for i, s in enumerate(series):
            if not isinstance(s, dict):
                continue
            xs = np.asarray(s.get("x", []), dtype=float)
            ys = np.asarray(s.get("y", []), dtype=float)
            if len(xs) == 0 or len(xs) != len(ys):
                continue
            mask = np.isfinite(xs) & np.isfinite(ys)
            if not np.any(mask):
                continue
            valid_series.append((i, str(s.get("name", f"S{i+1}")), xs[mask], ys[mask]))
        if not valid_series:
            _draw_empty_notice(ax, font_pt=font_pt)
        else:
            hero_pos = next((j for j, (oi, *_) in enumerate(valid_series) if oi == hero_idx), -1)
            colors = _build_colors(palette_name, len(valid_series), hero_pos)
            all_y = np.concatenate([yv for _, _, _, yv in valid_series])
            y_span = float(np.ptp(all_y)) if len(all_y) else 1.0
            for j, (orig_i, lbl, xs, ys) in enumerate(valid_series):
                lbl = _sanitize_scripts_for_active_font(lbl)[0]
                is_hero = orig_i == hero_idx
                lw = 2.0 if (is_hero and not is_default_cmp) else 1.25
                if palette_name == "morandi_earth":
                    ax.plot(xs, ys, color=colors[j], linewidth=lw, linestyle=("-", "--", "-.", ":")[j % 4], marker="o" if is_hero else None, markersize=3.8, label=lbl, zorder=4 if is_hero else 2)
                else:
                    ax.plot(xs, ys, color=colors[j], linewidth=lw, marker="o" if is_hero else None, markersize=3.8, label=lbl, zorder=4 if is_hero else 2)
                if direct_labels:
                    x_span = float(np.ptp(xs))
                    dx = max(1e-3, x_span * 0.02) if x_span > 0 else 0.1
                    ax.text(
                        float(xs[-1]) + dx,
                        float(ys[-1]),
                        f"{lbl} ({_fmt_num(float(ys[-1]), y_span, unicode_minus=not is_default_cmp)})",
                        va="center",
                        ha="left",
                        fontsize=max(6.1, font_pt - 0.8),
                        fontweight="bold" if is_hero else "normal",
                        color=colors[j] if is_hero else "#52606D",
                    )
            if not direct_labels:
                ax.legend(frameon=True, framealpha=1.0, edgecolor="#CBD5E1", fontsize=max(6.0, font_pt - 0.9))

    elif chart_type == "bar_dot_delta":
        valid_groups = []
        for i, g in enumerate(groups):
            if not isinstance(g, dict):
                continue
            vals = np.asarray(g.get("values", []), dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            valid_groups.append((str(g.get("name", f"G{i+1}")), vals))
        if not valid_groups:
            _draw_empty_notice(ax, font_pt=font_pt)
        else:
            colors = _build_colors(palette_name, len(valid_groups), hero_idx)
            rng = np.random.default_rng(42)
            xpos = np.arange(len(valid_groups))
            means, sds, labels = [], [], []
            for i, (gname, vals) in enumerate(valid_groups):
                gname = _sanitize_scripts_for_active_font(gname)[0]
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                labels.append(gname)
                if show_raw:
                    jit = rng.uniform(-0.14, 0.14, size=len(vals))
                    ax.scatter(xpos[i] + jit, vals, color=colors[i], s=22, alpha=0.88, edgecolor="#FFFFFF", linewidth=0.5, zorder=4)
            ax.bar(
                xpos,
                means,
                color=colors,
                alpha=0.28 if show_raw else 0.88,
                edgecolor=colors if not is_default_cmp else "#232B33",
                linewidth=0.8,
                width=0.56,
                zorder=2,
            )
            ax.errorbar(xpos, means, yerr=sds, fmt="none", ecolor="#232B33", elinewidth=1.0, capsize=2.8, zorder=5)
            ax.set_xticks(xpos)
            ax.set_xticklabels(labels, fontsize=max(6.2, font_pt - 0.4))
            hi = max(m + s for m, s in zip(means, sds))
            lo = min(min(m - s for m, s in zip(means, sds)), 0.0)
            span = max(1e-6, hi - lo)
            top_pad = max(hi * 1.18, hi + span * 0.16) if hi > 0 else max(0.5, span * 0.18)
            bot_pad = 0.0 if lo >= 0 else lo - span * (0.20 if direct_labels else 0.14)
            ax.set_ylim(bottom=bot_pad, top=top_pad)
            if direct_labels:
                for i, (m_v, s_v) in enumerate(zip(means, sds)):
                    if m_v < 0:
                        ax.text(xpos[i], m_v - s_v - span * 0.032, _fmt_num(m_v, span, unicode_minus=not is_default_cmp), ha="center", va="top", fontsize=max(6.0, font_pt - 0.9), color="#11161C")
                    else:
                        ax.text(xpos[i], m_v + s_v + span * 0.028, _fmt_num(m_v, span, unicode_minus=not is_default_cmp), ha="center", va="bottom", fontsize=max(6.0, font_pt - 0.9), color="#11161C")

    elif chart_type == "dot_ci_forest":
        valid_groups = []
        for i, g in enumerate(groups):
            if not isinstance(g, dict):
                continue
            vals = np.asarray(g.get("values", []), dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            mu = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            ci = 1.96 * se
            valid_groups.append((str(g.get("name", f"G{i+1}")), len(vals), mu, ci))
        if not valid_groups:
            _draw_empty_notice(ax, font_pt=font_pt)
        else:
            colors = _build_colors(palette_name, len(valid_groups), hero_idx)
            markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
            ypos = np.arange(len(valid_groups))[::-1]
            lo_all = [mu - ci for _, _, mu, ci in valid_groups]
            hi_all = [mu + ci for _, _, mu, ci in valid_groups]
            span = max(1e-6, max(hi_all) - min(lo_all))
            labels = []
            for i, (gname, n_val, mu, ci) in enumerate(valid_groups):
                gname = _sanitize_scripts_for_active_font(gname)[0]
                labels.append(f"{gname} (n={n_val})")
                is_hero = i == hero_idx
                ax.plot([mu - ci, mu + ci], [ypos[i], ypos[i]], color=colors[i], linewidth=2.2 if is_hero else 1.5, zorder=3)
                ax.scatter([mu], [ypos[i]], color=colors[i], marker=markers[i % len(markers)], s=60 if is_hero else 42, edgecolor="#FFFFFF", linewidth=0.7, zorder=4)
                if direct_labels:
                    um = not is_default_cmp
                    ax.text(
                        mu + ci + span * 0.03,
                        ypos[i],
                        f"{_fmt_num(mu, span, um)} [{_fmt_num(mu - ci, span, um)}, {_fmt_num(mu + ci, span, um)}]",
                        va="center",
                        ha="left",
                        fontsize=max(6.0, font_pt - 0.9),
                        color="#11161C",
                    )
            pad_base = max(span, abs(max(hi_all)) * 0.25, 1e-3) if max(hi_all) == min(lo_all) else span
            ax.set_xlim(min(lo_all) - pad_base * 0.12, max(hi_all) + pad_base * (0.46 if direct_labels else 0.12))
            ax.set_yticks(ypos)
            ax.set_yticklabels(labels, fontsize=max(6.4, font_pt - 0.2))
            # Avoid redundant y-axis label when row names carry group labels + n
            if ylabel.strip().lower() in ("group", "groups", "组别", "分组"):
                ylabel = ""

    elif chart_type == "grouped_comparison":
        valid_groups = []
        for i, g in enumerate(groups):
            if not isinstance(g, dict):
                continue
            vals = np.asarray(g.get("values", []), dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            valid_groups.append((str(g.get("name", f"G{i+1}")), vals))
        if not valid_groups:
            _draw_empty_notice(ax, font_pt=font_pt)
        else:
            colors = _build_colors(palette_name, len(valid_groups), hero_idx)
            xpos = np.arange(len(valid_groups))
            means = [float(np.mean(vals)) for _, vals in valid_groups]
            sds = [float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0 for _, vals in valid_groups]
            labels = [_sanitize_scripts_for_active_font(gn)[0] for gn, _ in valid_groups]
            ax.bar(xpos, means, yerr=sds, capsize=2.8, width=0.58, color=colors, edgecolor="#232B33" if is_default_cmp else "#FFFFFF", linewidth=0.6, zorder=3)
            ax.set_xticks(xpos)
            ax.set_xticklabels(labels, fontsize=max(6.2, font_pt - 0.4))
            hi = max(m + s for m, s in zip(means, sds))
            lo = min(min(m - s for m, s in zip(means, sds)), 0.0)
            span = max(1e-6, hi - lo)
            top_pad = max(hi * 1.18, hi + span * 0.16) if hi > 0 else max(0.5, span * 0.18)
            bot_pad = 0.0 if lo >= 0 else lo - span * (0.20 if direct_labels else 0.14)
            ax.set_ylim(bottom=bot_pad, top=top_pad)
            if direct_labels:
                for i, (m_v, s_v) in enumerate(zip(means, sds)):
                    if m_v < 0:
                        ax.text(xpos[i], m_v - s_v - span * 0.032, _fmt_num(m_v, span, unicode_minus=not is_default_cmp), ha="center", va="top", fontsize=max(6.0, font_pt - 0.9), color="#11161C")
                    else:
                        ax.text(xpos[i], m_v + s_v + span * 0.028, _fmt_num(m_v, span, unicode_minus=not is_default_cmp), ha="center", va="bottom", fontsize=max(6.0, font_pt - 0.9), color="#11161C")

    elif chart_type == "scatter_ols":
        colors = _build_colors(palette_name, 2, 0)
        xs = np.asarray(scat.get("x", []), dtype=float)
        ys = np.asarray(scat.get("y", []), dtype=float)
        if len(xs) == len(ys) and len(xs) > 0:
            mask = np.isfinite(xs) & np.isfinite(ys)
            xs, ys = xs[mask], ys[mask]
        else:
            xs = ys = np.array([], dtype=float)
        if len(xs) == 0:
            _draw_empty_notice(ax, font_pt=font_pt)
        else:
            ax.scatter(xs, ys, color=colors[0], s=36, alpha=0.88, edgecolor="#FFFFFF", linewidth=0.6, zorder=4, label="Observations")
            if len(xs) >= 2 and float(np.ptp(xs)) > 1e-12:
                slope, intercept = np.polyfit(xs, ys, 1)
                xline = np.linspace(float(xs.min()), float(xs.max()), 80)
                yline = slope * xline + intercept
                ax.plot(xline, yline, color="#232B33", linewidth=1.4, linestyle="--", zorder=3, label="OLS fit")
                r = float(np.corrcoef(xs, ys)[0, 1]) if float(np.std(xs)) > 0 and float(np.std(ys)) > 0 else 0.0
                if not np.isfinite(r):
                    r = 0.0
                if direct_labels:
                    um = not is_default_cmp
                    minus = "\u2212" if um else "-"
                    sign_s = "+" if intercept >= 0 else minus
                    sl_s = f"{slope:.2f}".replace("-", minus)
                    r_s = f"{r:.2f}".replace("-", minus)
                    ax.text(0.04, 0.92, f"y = {sl_s}x {sign_s} {abs(intercept):.2f}  (r = {r_s}, n = {len(xs)})", transform=ax.transAxes, fontsize=max(6.2, font_pt - 0.6), color="#11161C", va="top")
                else:
                    ax.legend(frameon=True, framealpha=1.0, edgecolor="#CBD5E1", fontsize=max(6.0, font_pt - 0.9))
            elif direct_labels:
                ax.text(0.04, 0.92, f"n = {len(xs)} (constant or single x; OLS skipped)", transform=ax.transAxes, fontsize=max(6.2, font_pt - 0.6), color="#52606D", va="top")

    ax.set_xlabel(xlabel, fontsize=font_pt, color="#232B33")
    ax.set_ylabel(ylabel, fontsize=font_pt, color="#232B33")
    ax.tick_params(labelsize=max(6.0, font_pt - 0.7), colors="#3E4C59")

    if not keep_box_spines:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if show_grid:
        ax.grid(axis="both" if is_default_cmp else "y", color="#B8C2CC" if is_default_cmp else "#EDF1F5", linewidth=0.75)
        ax.set_axisbelow(True)
    return fig


def generate_reproducible_script(spec: Dict[str, Any], data: Dict[str, Any]) -> str:
    """Emit an executable pure-Python plotting script matching the Studio view."""
    spec_py = pprint.pformat(spec, sort_dicts=False, width=100)
    data_py = pprint.pformat(data, sort_dicts=False, width=100)
    return (
        '"""Auto-exported reproducible plotting script from topjournal-fig-workflow Figure Studio."""\n'
        "from pathlib import Path\n"
        "from studio.renderer import _create_figure\n\n"
        f"SPEC = {spec_py}\n\n"
        f"DATA = {data_py}\n\n"
        "if __name__ == '__main__':\n"
        "    fig = _create_figure(SPEC, DATA)\n"
        "    fig.savefig(Path('figure_out.png'), dpi=300, facecolor='#FFFFFF')\n"
        "    fig.savefig(Path('figure_out.pdf'), facecolor='#FFFFFF')\n"
        "    fig.savefig(Path('figure_out.svg'), facecolor='#FFFFFF')\n"
        "    print('Saved figure_out.{png,pdf,svg}')\n"
    )


def _run_critic_fast(png_path: Path, pdf_path: Path) -> Dict[str, Any]:
    """Call critic.score_figure.evaluate_figure in-process (~30x faster than subprocess)."""
    try:
        ev = _get_critic_eval()
        d = ev(png_path, discipline="multidisciplinary", pdf_path=pdf_path, check_accessibility=True)
        d["_returncode"] = 0 if d.get("verdict") in ("PASS", "WARN") else 1
        return d
    except Exception as exc:
        return {"final_score": None, "verdict": "ERROR", "_returncode": 2, "actionable_fixes": [str(exc)[:180]]}


def render_spec(
    spec: Dict[str, Any],
    data: Dict[str, Any],
    run_audit: bool = True,
    export_format: str | None = None,
) -> Tuple[bytes | Dict[str, Any], str]:
    """Render FigureSpec cleanly; optionally run isolated critic/ + aesthetic/ + De-AI checks."""
    t0 = time.perf_counter()
    with _RENDER_LOCK:
        fig = _create_figure(spec, data)
        try:
            if export_format == "pdf":
                buf = io.BytesIO()
                fig.savefig(buf, format="pdf", facecolor="#FFFFFF")
                return buf.getvalue(), "application/pdf"
            if export_format == "svg":
                buf = io.BytesIO()
                fig.savefig(buf, format="svg", facecolor="#FFFFFF")
                return buf.getvalue(), "image/svg+xml"
            if export_format == "png":
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=300, facecolor="#FFFFFF")
                return buf.getvalue(), "image/png"
            if export_format == "py":
                return generate_reproducible_script(spec, data).encode("utf-8"), "text/x-python; charset=utf-8"

            # Interactive JSON payload with base64 PNG preview (optional grayscale) + dual audit
            with tempfile.TemporaryDirectory(prefix="tj_studio_") as tmp:
                tp = Path(tmp)
                png_p = tp / "preview.png"
                pdf_p = tp / "preview.pdf"
                fig.savefig(png_p, dpi=220, facecolor="#FFFFFF")
                fig.savefig(pdf_p, facecolor="#FFFFFF")

                preview_bytes = png_p.read_bytes()
                if spec.get("grayscale_preview"):
                    with Image.open(io.BytesIO(preview_bytes)) as im:
                        gray_buf = io.BytesIO()
                        im.convert("L").convert("RGB").save(gray_buf, format="PNG")
                        preview_bytes = gray_buf.getvalue()

                result: Dict[str, Any] = {
                    "image_b64": base64.b64encode(preview_bytes).decode("ascii"),
                    "width_mm": float(spec.get("width_mm", 183)),
                    "chart_type": str(spec.get("chart_type", "trajectory_focus_grey")),
                }
                if run_audit:
                    aes = score_aesthetic_image(png_p)
                    deai = extract_deai_dict(png_p, include_diagnostics=True)
                    crit = _run_critic_fast(png_p, pdf_p)
                    result["critic"] = {
                        "score": crit.get("final_score"),
                        "verdict": crit.get("verdict") or ("PASS" if crit.get("_returncode") == 0 else "FAIL"),
                        "returncode": crit.get("_returncode"),
                        "fixes": (crit.get("actionable_fixes") or [])[:4],
                    }
                    result["aesthetic"] = {
                        "score_0_10": aes["score_0_10"],
                        "band": aes["band"],
                        "axes": {k: v["score"] for k, v in aes["axes"].items()},
                        "recommendations": aes["recommendations"],
                    }
                    result["deai"] = deai
                result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                return result, "application/json"
        finally:
            plt.close(fig)
