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
    "monochrome_ink": ["#11161C", "#4E5B68", "#7E8B97", "#A3AEB8", "#C1C9D0", "#D9DFE4"],
    "default_mpl_compare": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"],
}

CHART_TYPES: List[str] = [
    "trajectory_focus_grey",
    "bar_dot_delta",
    "dot_ci_forest",
    "grouped_comparison",
    "scatter_ols",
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
    return float(np.clip(v, lo, hi))


def _create_figure(spec: Dict[str, Any], data: Dict[str, Any]) -> plt.Figure:
    chart_type = str(spec.get("chart_type", "trajectory_focus_grey"))
    if chart_type not in CHART_TYPES:
        chart_type = "trajectory_focus_grey"

    width_mm = _safe_float(spec.get("width_mm", 183), 183.0, 75.0, 220.0)
    aspect = _safe_float(spec.get("aspect", 1.75), 1.75, 0.9, 2.4)
    w_in = width_mm * MM_TO_IN
    h_in = max(2.2, w_in / aspect)
    font_pt = _safe_float(spec.get("font_pt", 8.0), 8.0, 6.0, 12.0)

    palette_name = str(spec.get("palette", "focus_grey_blue"))
    hero_idx = int(spec.get("hero_index", 0) or 0)
    direct_labels = bool(spec.get("direct_labels", True))
    show_grid = bool(spec.get("show_grid", True))
    keep_box_spines = bool(spec.get("keep_box_spines", False))
    show_raw = bool(spec.get("show_raw_points", True))

    title = str(spec.get("title", "")).strip()
    subtitle = str(spec.get("subtitle", "")).strip()
    xlabel = str(spec.get("xlabel", "X")).strip()
    ylabel = str(spec.get("ylabel", "Y")).strip()
    source_note = str(spec.get("source_note", "")).strip()

    plt.rcdefaults()
    is_default_cmp = palette_name == "default_mpl_compare"
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans"] if is_default_cmp else ["Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "axes.linewidth": 0.9 if is_default_cmp else 0.8,
            "axes.edgecolor": "#11161C" if is_default_cmp else "#232B33",
        }
    )

    fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300, facecolor="#FFFFFF")
    left_margin = 0.19 if chart_type == "dot_ci_forest" else 0.14
    right_margin = 0.83 if (direct_labels and chart_type == "trajectory_focus_grey") else 0.96
    top_margin = 0.80 if (title and subtitle) else (0.86 if title else 0.94)
    fig.subplots_adjust(left=left_margin, right=right_margin, top=top_margin, bottom=0.19)

    title_x = 0.04 if chart_type == "dot_ci_forest" else 0.14
    if title:
        fig.text(title_x, 0.94, title, fontsize=font_pt + 2.0, fontweight="bold", color="#11161C", va="top")
    if subtitle:
        fig.text(title_x, 0.88, subtitle, fontsize=max(6.2, font_pt - 0.9), color="#52606D", va="top")
    if source_note:
        fig.text(title_x, 0.035, source_note, fontsize=max(6.0, font_pt - 1.6), color="#616E7C", va="bottom")

    series = data.get("series") or demo_payload()["data"]["series"]
    groups = data.get("groups") or demo_payload()["data"]["groups"]
    scat = data.get("scatter") or demo_payload()["data"]["scatter"]

    if chart_type == "trajectory_focus_grey":
        colors = _build_colors(palette_name, len(series), hero_idx)
        for i, s in enumerate(series):
            xs = np.asarray(s.get("x", []), dtype=float)
            ys = np.asarray(s.get("y", []), dtype=float)
            if len(xs) == 0 or len(xs) != len(ys):
                continue
            is_hero = i == hero_idx
            lw = 2.0 if (is_hero and not is_default_cmp) else 1.25
            lbl = str(s.get("name", f"S{i+1}"))
            ax.plot(xs, ys, color=colors[i], linewidth=lw, marker="o" if is_hero else None, markersize=3.8, label=lbl, zorder=4 if is_hero else 2)
            if direct_labels:
                dx = max(0.3, (float(xs.max()) - float(xs.min())) * 0.02)
                ax.text(
                    float(xs[-1]) + dx,
                    float(ys[-1]),
                    f"{lbl} ({ys[-1]:.1f})",
                    va="center",
                    ha="left",
                    fontsize=max(6.1, font_pt - 0.8),
                    fontweight="bold" if is_hero else "normal",
                    color=colors[i] if is_hero else "#52606D",
                )
        if not direct_labels:
            ax.legend(frameon=True, framealpha=1.0, edgecolor="#CBD5E1", fontsize=max(6.0, font_pt - 0.9))

    elif chart_type == "bar_dot_delta":
        colors = _build_colors(palette_name, len(groups), hero_idx)
        rng = np.random.default_rng(42)
        xpos = np.arange(len(groups))
        means, sds, labels = [], [], []
        for i, g in enumerate(groups):
            vals = np.asarray(g.get("values", []), dtype=float)
            if len(vals) == 0:
                vals = np.array([0.0])
            means.append(float(np.mean(vals)))
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            labels.append(str(g.get("name", f"G{i+1}")))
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
        ax.set_ylim(bottom=0.0, top=max(1.0, max(m + s for m, s in zip(means, sds)) * 1.18))
        if direct_labels:
            for i, (m_v, s_v) in enumerate(zip(means, sds)):
                ax.text(xpos[i], m_v + s_v + max(means) * 0.025, f"{m_v:.1f}", ha="center", va="bottom", fontsize=max(6.0, font_pt - 0.9), color="#11161C")

    elif chart_type == "dot_ci_forest":
        colors = _build_colors(palette_name, len(groups), hero_idx)
        markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
        ypos = np.arange(len(groups))[::-1]
        labels = []
        lo_all, hi_all = [], []
        for i, g in enumerate(groups):
            vals = np.asarray(g.get("values", []), dtype=float)
            if len(vals) == 0:
                vals = np.array([0.0])
            mu = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            ci = 1.96 * se
            lo_all.append(mu - ci)
            hi_all.append(mu + ci)
            labels.append(f"{g.get('name', f'G{i+1}')} (n={len(vals)})")
            is_hero = i == hero_idx
            ax.plot([mu - ci, mu + ci], [ypos[i], ypos[i]], color=colors[i], linewidth=2.2 if is_hero else 1.5, zorder=3)
            ax.scatter([mu], [ypos[i]], color=colors[i], marker=markers[i % len(markers)], s=60 if is_hero else 42, edgecolor="#FFFFFF", linewidth=0.7, zorder=4)
            if direct_labels:
                ax.text(mu + ci + 0.6, ypos[i], f"{mu:.1f} [{mu-ci:.1f}, {mu+ci:.1f}]", va="center", ha="left", fontsize=max(6.0, font_pt - 0.9), color="#11161C")
        span = max(1.0, max(hi_all) - min(lo_all))
        ax.set_xlim(min(lo_all) - span * 0.12, max(hi_all) + span * (0.44 if direct_labels else 0.12))
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=max(6.4, font_pt - 0.2))
        # Redundant y-axis label avoided when row names carry units/n
        if ylabel.lower() == "group":
            ylabel = ""

    elif chart_type == "grouped_comparison":
        colors = _build_colors(palette_name, len(groups), hero_idx)
        xpos = np.arange(len(groups))
        means = [float(np.mean(np.asarray(g.get("values", [0]), dtype=float))) for g in groups]
        sds = [float(np.std(np.asarray(g.get("values", [0]), dtype=float), ddof=1)) if len(g.get("values", [])) > 1 else 0.0 for g in groups]
        ax.bar(xpos, means, yerr=sds, capsize=2.8, width=0.58, color=colors, edgecolor="#232B33" if is_default_cmp else "#FFFFFF", linewidth=0.6, zorder=3)
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(g.get("name", f"G{i+1}")) for i, g in enumerate(groups)], fontsize=max(6.2, font_pt - 0.4))
        ax.set_ylim(bottom=0.0, top=max(1.0, max(m + s for m, s in zip(means, sds)) * 1.18))
        if direct_labels:
            for i, (m_v, s_v) in enumerate(zip(means, sds)):
                ax.text(xpos[i], m_v + s_v + max(means) * 0.025, f"{m_v:.1f}", ha="center", va="bottom", fontsize=max(6.0, font_pt - 0.9), color="#11161C")

    elif chart_type == "scatter_ols":
        colors = _build_colors(palette_name, 2, 0)
        xs = np.asarray(scat.get("x", []), dtype=float)
        ys = np.asarray(scat.get("y", []), dtype=float)
        if len(xs) >= 2 and len(xs) == len(ys):
            ax.scatter(xs, ys, color=colors[0], s=36, alpha=0.88, edgecolor="#FFFFFF", linewidth=0.6, zorder=4, label="Observations")
            slope, intercept = np.polyfit(xs, ys, 1)
            xline = np.linspace(float(xs.min()), float(xs.max()), 80)
            yline = slope * xline + intercept
            ax.plot(xline, yline, color="#232B33", linewidth=1.4, linestyle="--", zorder=3, label="OLS fit")
            r = float(np.corrcoef(xs, ys)[0, 1]) if np.std(xs) > 0 and np.std(ys) > 0 else 0.0
            if direct_labels:
                ax.text(0.04, 0.92, f"y = {slope:.2f}x + {intercept:.2f}  (r = {r:.2f}, n = {len(xs)})", transform=ax.transAxes, fontsize=max(6.2, font_pt - 0.6), color="#11161C", va="top")
            else:
                ax.legend(frameon=True, framealpha=1.0, edgecolor="#CBD5E1", fontsize=max(6.0, font_pt - 0.9))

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
    """Emit a self-contained pure-Python plotting script matching the Studio view."""
    return (
        '"""Auto-exported reproducible plotting script from topjournal-fig-workflow Figure Studio."""\n'
        "from pathlib import Path\n"
        "from studio.renderer import _create_figure\n\n"
        f"SPEC = {json.dumps(spec, ensure_ascii=False, indent=2)}\n\n"
        f"DATA = {json.dumps(data, ensure_ascii=False, indent=2)}\n\n"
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
