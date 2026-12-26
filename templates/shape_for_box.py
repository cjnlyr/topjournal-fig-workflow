"""Declarative 'Shape-for-Box' De-AI architecture diagram template (EN + ZH).

Implements key anti-default schematic principles while preserving publication discipline:
  - Replace uniform text-only boxes with recognizable miniature visual glyphs
    (tables, thumbnail stacks, plot axes, shields, radars, layered nets, databases).
  - Enlarge the primary focus zone (~2x) with an optional dashed isolation barrier.
  - Strictly orthogonal planar connectors with short verb labels placed beside lines.
  - Single charcoal outline (#232B33), muted semantic pastel fills, zero bottom legend clutter.
  - Exact 1:1 equal-aspect canvas, 300 DPI PNG + editable Type-42 PDF (optional SVG).
  - Full English + CJK (Chinese/Japanese/Korean) auto-font promotion with zero tofu boxes.

Legacy `plot_nature_stage_architecture()` in `templates/topjournal_styles.py` remains
untouched for backwards compatibility.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

from .topjournal_styles import (
    CHARCOAL,
    PASTELS,
    _ensure_glyph_font,
    _sanitize_scripts_for_active_font,
    apply_topjournal_rc,
)

ACCENT_BLUE = "#0B4F8A"
MUTED_INK = "#616E7C"
SOFT_LINE = "#9AA5B1"
LIGHT_BG = "#F4F6F9"
ISOLATION_RED = "#B91C1C"
ISOLATION_TEXT = "#991B1B"


def _resolve_tone(tone: str | None) -> str:
    if not tone:
        return "#FFFFFF"
    return PASTELS.get(tone, tone)


def _ortho_arrow(
    ax: plt.Axes,
    pts: Sequence[Tuple[float, float]],
    color: str = CHARCOAL,
    lw: float = 1.25,
    ls: str | Tuple[int, Tuple[int, ...]] = "-",
    arrow: bool = True,
) -> None:
    if len(pts) < 2:
        return
    if len(pts) > 2:
        ax.plot(
            [p[0] for p in pts[:-1]],
            [p[1] for p in pts[:-1]],
            color=color,
            linewidth=lw,
            linestyle=ls,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2,
        )
    if arrow:
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>,head_length=4.6,head_width=2.7",
                linewidth=lw,
                linestyle=ls,
                color=color,
                mutation_scale=1.0,
                shrinkA=0,
                shrinkB=0,
                zorder=2,
            )
        )
    else:
        ax.plot([pts[-2][0], pts[-1][0]], [pts[-2][1], pts[-1][1]], color=color, linewidth=lw, linestyle=ls, zorder=2)


def _draw_table(ax: plt.Axes, cx: float, cy: float, tone: str = "sky", **_: Any) -> None:
    w, h, fold = 0.82, 0.64, 0.14
    x0, y0 = cx - w / 2, cy - h / 2
    poly = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h - fold), (x0 + w - fold, y0 + h), (x0, y0 + h)]
    ax.add_patch(Polygon(poly, closed=True, facecolor="#FFFFFF", edgecolor=CHARCOAL, linewidth=1.05, zorder=3))
    hdr = [(x0, y0 + h - 0.18), (x0 + w, y0 + h - 0.18), (x0 + w, y0 + h - fold), (x0 + w - fold, y0 + h), (x0, y0 + h)]
    ax.add_patch(Polygon(hdr, closed=True, facecolor=_resolve_tone(tone), edgecolor=CHARCOAL, linewidth=0.85, zorder=4))
    ax.add_patch(Polygon([(x0 + w - fold, y0 + h), (x0 + w - fold, y0 + h - fold), (x0 + w, y0 + h - fold)], closed=True, facecolor="#E1E6EC", edgecolor=CHARCOAL, linewidth=0.8, zorder=5))
    for ry in (y0 + 0.16, y0 + 0.31):
        ax.plot([x0 + 0.06, x0 + w - 0.06], [ry, ry], color=SOFT_LINE, linewidth=0.65, zorder=4)
    for rx in (x0 + 0.28, x0 + 0.55):
        ax.plot([rx, rx], [y0 + 0.05, y0 + h - 0.18], color=SOFT_LINE, linewidth=0.65, zorder=4)


def _draw_corpus_cards(ax: plt.Axes, cx: float, cy: float, tone: str = "sky", **_: Any) -> None:
    w, h = 0.78, 0.52
    for dx, dy, fc, z in [(-0.08, 0.08, "#EDF1F5", 2), (-0.04, 0.04, "#F8FAFC", 3), (0.0, 0.0, "#FFFFFF", 4)]:
        ax.add_patch(FancyBboxPatch((cx - w / 2 + dx, cy - h / 2 + dy), w, h, boxstyle="round,pad=0.0,rounding_size=0.04", facecolor=fc, edgecolor=CHARCOAL, linewidth=0.95, zorder=z))
    x0, y0 = cx - w / 2, cy - h / 2
    ax.plot([x0 + 0.11, x0 + 0.11, x0 + w - 0.10], [y0 + h - 0.10, y0 + 0.11, y0 + 0.11], color=CHARCOAL, linewidth=0.75, zorder=5)
    for i, bh in enumerate((0.11, 0.21, 0.16, 0.27)):
        col = ACCENT_BLUE if i == 3 else SOFT_LINE
        ax.add_patch(Rectangle((x0 + 0.17 + i * 0.125, y0 + 0.115), 0.08, bh, facecolor=col, edgecolor="none", zorder=5))


def _draw_plot_canvas(ax: plt.Axes, cx: float, cy: float, **_: Any) -> None:
    w, h = 1.22, 0.76
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.0,rounding_size=0.05", facecolor="#FFFFFF", edgecolor=CHARCOAL, linewidth=1.15, zorder=3))
    ax0, ay0, aw, ah = x0 + 0.16, y0 + 0.14, w - 0.28, h - 0.26
    ax.plot([ax0, ax0, ax0 + aw], [ay0 + ah, ay0, ay0], color=CHARCOAL, linewidth=0.95, zorder=4)
    for f in (0.33, 0.66):
        ax.plot([ax0, ax0 + aw], [ay0 + ah * f, ay0 + ah * f], color="#E5E9F0", linewidth=0.6, zorder=4)
    xs = np.linspace(ax0 + 0.04, ax0 + aw - 0.06, 6)
    ax.plot(xs, ay0 + np.array([0.12, 0.24, 0.31, 0.36, 0.40, 0.43]) * ah, color="#A6B0BA", linewidth=0.9, zorder=4)
    ax.plot(xs, ay0 + np.array([0.10, 0.18, 0.22, 0.27, 0.30, 0.33]) * ah, color="#CBD5E1", linewidth=0.8, zorder=4)
    y_hero = ay0 + np.array([0.15, 0.42, 0.62, 0.76, 0.85, 0.90]) * ah
    ax.plot(xs, y_hero, color=ACCENT_BLUE, linewidth=1.7, zorder=5)
    ax.scatter(xs, y_hero, s=9, color=ACCENT_BLUE, edgecolor="#FFFFFF", linewidth=0.3, zorder=6)


def _draw_document_script(ax: plt.Axes, cx: float, cy: float, tone: str = "lavender", **_: Any) -> None:
    w, h = 0.92, 0.58
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.0,rounding_size=0.045", facecolor=_resolve_tone(tone), edgecolor=CHARCOAL, linewidth=0.95, zorder=3))
    ax.add_patch(Rectangle((x0 + 0.09, y0 + 0.10), 0.30, h - 0.20, facecolor="#FFFFFF", edgecolor=CHARCOAL, linewidth=0.7, zorder=4))
    for ry in (y0 + 0.22, y0 + 0.35):
        ax.plot([x0 + 0.09, x0 + 0.39], [ry, ry], color=SOFT_LINE, linewidth=0.6, zorder=5)
    for i, ln_w in enumerate((0.33, 0.24, 0.30)):
        ry = y0 + h - 0.17 - i * 0.12
        ax.plot([x0 + 0.47, x0 + 0.47 + ln_w], [ry, ry], color=CHARCOAL, linewidth=1.15, solid_capstyle="round", zorder=4)


def _draw_database(ax: plt.Axes, cx: float, cy: float, tone: str = "sky", **_: Any) -> None:
    w, h, ry = 0.72, 0.52, 0.11
    fc = _resolve_tone(tone)
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=fc, edgecolor="none", zorder=3))
    ax.add_patch(Ellipse((cx, cy - h / 2), w, ry * 2, facecolor=fc, edgecolor=CHARCOAL, linewidth=1.0, zorder=3))
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2, cy + h / 2], color=CHARCOAL, linewidth=1.0, zorder=4)
    ax.plot([cx + w / 2, cx + w / 2], [cy - h / 2, cy + h / 2], color=CHARCOAL, linewidth=1.0, zorder=4)
    ax.add_patch(Ellipse((cx, cy + h / 2), w, ry * 2, facecolor="#FFFFFF", edgecolor=CHARCOAL, linewidth=1.0, zorder=5))


def _draw_neural_layers(ax: plt.Axes, cx: float, cy: float, layer_states: Optional[Sequence[str]] = None, **_: Any) -> None:
    """Draw explicit stacked layers (gray = frozen, blue = trainable) instead of text codes."""
    states = list(layer_states or ("frozen", "frozen", "frozen", "active", "active", "active"))
    n = len(states)
    gap = 0.11
    total_w = (n - 1) * gap
    for i, st in enumerate(states):
        x = cx - total_w / 2 + i * gap - 0.032
        bh = 0.48 if st == "active" else 0.38
        fc = ACCENT_BLUE if st == "active" else "#CBD5E1"
        ax.add_patch(FancyBboxPatch((x, cy - bh / 2), 0.064, bh, boxstyle="round,pad=0.0,rounding_size=0.015", facecolor=fc, edgecolor=CHARCOAL, linewidth=0.7, zorder=4))


def _draw_shield_gate(ax: plt.Axes, cx: float, cy: float, tone: str = "amber", scale: float = 1.0, **_: Any) -> None:
    pts = [
        (cx, cy + 0.31 * scale),
        (cx + 0.26 * scale, cy + 0.22 * scale),
        (cx + 0.23 * scale, cy - 0.06 * scale),
        (cx, cy - 0.31 * scale),
        (cx - 0.23 * scale, cy - 0.06 * scale),
        (cx - 0.26 * scale, cy + 0.22 * scale),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=_resolve_tone(tone), edgecolor=CHARCOAL, linewidth=1.1, zorder=4))
    ax.plot(
        [cx - 0.11 * scale, cx - 0.02 * scale, cx + 0.13 * scale],
        [cy - 0.01 * scale, cy - 0.10 * scale, cy + 0.11 * scale],
        color=CHARCOAL,
        linewidth=2.0,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=5,
    )


def _draw_radar_pentagon(ax: plt.Axes, cx: float, cy: float, tone: str = "coral", r: float = 0.31, **_: Any) -> None:
    angs = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 6)[:-1]
    outer = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in angs]
    mid = [(cx + 0.55 * r * np.cos(a), cy + 0.55 * r * np.sin(a)) for a in angs]
    vals = (0.88, 0.78, 0.84, 0.72, 0.82)
    data_pts = [(cx + v * r * np.cos(a), cy + v * r * np.sin(a)) for a, v in zip(angs, vals)]
    ax.add_patch(Polygon(outer, closed=True, facecolor="#FFFFFF", edgecolor=SOFT_LINE, linewidth=0.8, zorder=4))
    ax.add_patch(Polygon(mid, closed=True, facecolor="none", edgecolor="#D5DCE4", linewidth=0.6, zorder=4))
    for ox, oy in outer:
        ax.plot([cx, ox], [cy, oy], color="#D5DCE4", linewidth=0.55, zorder=4)
    ax.add_patch(Polygon(data_pts, closed=True, facecolor=_resolve_tone(tone), edgecolor=CHARCOAL, linewidth=1.05, alpha=0.92, zorder=5))


def _draw_stacked_files(ax: plt.Axes, cx: float, cy: float, file_labels: Optional[Sequence[str]] = None, tone: str = "mint", **_: Any) -> None:
    labels = list(file_labels or ("PDF", "PNG", ".py"))[:3]
    offsets = [(-0.14, 0.24, "#FFFFFF"), (0.0, 0.0, _resolve_tone(tone)), (0.14, -0.24, "#FFFFFF")]
    w, h = 0.58, 0.34
    for (dx, dy, fc), lbl in zip(offsets, labels):
        ax.add_patch(FancyBboxPatch((cx + dx - w / 2, cy + dy - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.04", facecolor=fc, edgecolor=CHARCOAL, linewidth=1.0, zorder=4))
        ax.text(cx + dx, cy + dy, str(lbl), ha="center", va="center", fontsize=6.8, fontweight="bold", color=CHARCOAL, zorder=5)


def _draw_plain_box(ax: plt.Axes, cx: float, cy: float, tone: str = "slate", **_: Any) -> None:
    w, h = 0.86, 0.50
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.05", facecolor=_resolve_tone(tone), edgecolor=CHARCOAL, linewidth=1.0, zorder=3))


GLYPH_DRAWERS = {
    "table": _draw_table,
    "corpus_cards": _draw_corpus_cards,
    "plot_canvas": _draw_plot_canvas,
    "document_script": _draw_document_script,
    "database": _draw_database,
    "neural_layers": _draw_neural_layers,
    "shield_gate": _draw_shield_gate,
    "radar_pentagon": _draw_radar_pentagon,
    "stacked_files": _draw_stacked_files,
    "box": _draw_plain_box,
}


def plot_shape_for_box_architecture(
    nodes: Sequence[Dict[str, Any]],
    edges: Sequence[Dict[str, Any]],
    title: str,
    out_stem: str | Path,
    subtitle: str = "",
    stage_headers: Optional[Sequence[Tuple[float, str]]] = None,
    focus_zone: Optional[Dict[str, Any]] = None,
    figsize_in: Tuple[float, float] = (7.2, 3.9),
    world_xlim: Tuple[float, float] = (0.0, 8.64),
    world_ylim: Tuple[float, float] = (0.0, 3.80),
    save_svg: bool = False,
) -> Tuple[Path, Path]:
    """Render a declarative 'shape-for-box' architecture schematic (PNG + Type-42 PDF).

    Each node dict supports:
      - ``id`` (str): identifier referenced by ``edges``
      - ``x``, ``y`` (float): glyph center in world coordinates
      - ``glyph`` (str): one of ``GLYPH_DRAWERS`` keys
      - ``title`` (str), ``subtitle`` (str, optional), ``detail`` (str, optional)
      - ``tone`` (str, optional): pastel name (``sky``, ``lavender``, ``mint``, ``amber``, ``coral``, ``slate``) or hex
      - ``layout`` (str): ``"stacked"`` (label under glyph, default) or ``"side"`` (text to the right, great inside focus zones)
      - ``title_color`` (str, optional), ``bold`` (bool, default False)
      - ``bar_fill`` (float 0..1, optional): mini progress/threshold bar under side text
      - ``bar_color`` (str, optional)
      - ``swatches`` (list[str], optional) + ``swatch_label`` (str, optional)
      - ``file_labels`` (list[str], optional), ``layer_states`` (list[str], optional)

    Each edge dict supports:
      - ``pts`` (list[[x, y], ...]): orthogonal polyline ending with an arrowhead
      - ``label`` (str, optional), ``label_pos`` ([x, y], optional), ``label_ha``/``label_va``
      - ``style``: ``"primary"`` (solid thick), ``"secondary"`` (solid thin), ``"dashed"`` (support), ``"dotted"`` (optional)
      - ``arrow`` (bool, default True)
    """
    apply_topjournal_rc()
    all_texts: List[Any] = [title, subtitle, stage_headers or [], focus_zone or {}, list(nodes), list(edges)]
    _ensure_glyph_font(*all_texts)
    title, subtitle = _sanitize_scripts_for_active_font(title, subtitle)

    fig = plt.figure(figsize=figsize_in, dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.77])
    ax.set_xlim(*world_xlim)
    ax.set_ylim(*world_ylim)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.text(0.035, 0.945, title, fontsize=10.2, fontweight="bold", color="#11161C", va="top")
    if subtitle:
        fig.text(0.035, 0.875, subtitle, fontsize=7.1, color=MUTED_INK, va="top")

    # Plain typographic stage headers (no unnecessary header boxes)
    for hx, htxt in (stage_headers or []):
        htxt = _sanitize_scripts_for_active_font(str(htxt))[0]
        ax.text(float(hx), world_ylim[1] - 0.25, htxt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=CHARCOAL)

    # Optional enlarged focus zone with horizontal physical isolation wall
    if focus_zone:
        fx, fy, fw, fh = [float(v) for v in focus_zone["rect"]]
        ax.add_patch(
            FancyBboxPatch(
                (fx, fy),
                fw,
                fh,
                boxstyle="round,pad=0.0,rounding_size=0.07",
                facecolor=focus_zone.get("facecolor", LIGHT_BG),
                edgecolor=CHARCOAL,
                linewidth=1.15,
                zorder=1,
            )
        )
        iso_label = str(focus_zone.get("isolation_label", "")).strip()
        if iso_label:
            iso_y = float(focus_zone.get("isolation_y", fy + fh * 0.46))
            iso_color = str(focus_zone.get("isolation_color", ISOLATION_RED))
            ax.plot([fx + 0.16, fx + fw - 0.16], [iso_y, iso_y], color=iso_color, linewidth=1.15, linestyle=(0, (4, 2.5)), zorder=4)
            char_units = sum(1.15 if ord(ch) > 127 else 0.62 for ch in iso_label)
            pill_w = min(fw - 0.68, max(1.10, 0.105 * char_units + 0.28))
            cx_f = fx + fw / 2.0
            ax.add_patch(
                FancyBboxPatch(
                    (cx_f - pill_w / 2, iso_y - 0.12),
                    pill_w,
                    0.24,
                    boxstyle="round,pad=0.0,rounding_size=0.04",
                    facecolor="#FFFFFF",
                    edgecolor=iso_color,
                    linewidth=0.75,
                    zorder=5,
                )
            )
            iso_label = _sanitize_scripts_for_active_font(iso_label)[0]
            ax.text(cx_f, iso_y, iso_label, ha="center", va="center", fontsize=6.0, fontweight="bold", color=ISOLATION_TEXT if iso_color == ISOLATION_RED else iso_color, zorder=6)

    # Render nodes
    for nd in nodes:
        cx, cy = float(nd["x"]), float(nd["y"])
        gname = str(nd.get("glyph", "box"))
        drawer = GLYPH_DRAWERS.get(gname, _draw_plain_box)
        gkw: Dict[str, Any] = {"scale": float(nd.get("scale", 1.0))}
        if nd.get("tone") is not None:
            gkw["tone"] = nd["tone"]
        if nd.get("file_labels") is not None:
            gkw["file_labels"] = nd["file_labels"]
        if nd.get("layer_states") is not None:
            gkw["layer_states"] = nd["layer_states"]
        drawer(ax, cx, cy, **gkw)
        ntitle = _sanitize_scripts_for_active_font(str(nd.get("title", "")))[0]
        nsub = _sanitize_scripts_for_active_font(str(nd.get("subtitle", "")))[0]
        ndet = _sanitize_scripts_for_active_font(str(nd.get("detail", "")))[0]
        tcol = str(nd.get("title_color", CHARCOAL))
        fw = "bold" if nd.get("bold", False) else "normal"

        if nd.get("layout") == "side":
            tx = cx + float(nd.get("text_dx", 0.48))
            if ntitle:
                ax.text(tx, cy + 0.18, ntitle, ha="left", va="center", fontsize=7.9, fontweight="bold", color=tcol, zorder=5)
            if nsub:
                ax.text(tx, cy - 0.08, nsub, ha="left", va="center", fontsize=6.2, color=MUTED_INK, zorder=5)
            if ndet:
                ax.text(tx, cy - 0.30, ndet, ha="left", va="center", fontsize=6.2, color=CHARCOAL, zorder=5)
            if nd.get("bar_fill") is not None:
                bf = float(np.clip(nd["bar_fill"], 0.0, 1.0))
                bw = float(nd.get("bar_width", 1.32))
                by = cy - 0.54
                ax.add_patch(Rectangle((tx, by), bw, 0.085, facecolor="#E1E6EC", edgecolor="none", zorder=4))
                ax.add_patch(Rectangle((tx, by), bw * bf, 0.085, facecolor=str(nd.get("bar_color", "#E69F00")), edgecolor=CHARCOAL, linewidth=0.55, zorder=5))
            if nd.get("swatches"):
                sws = list(nd["swatches"])
                sy = cy - 0.52
                for idx, sc in enumerate(sws):
                    ax.add_patch(Circle((tx + 0.08 + idx * 0.19, sy), 0.055, facecolor=sc, edgecolor=CHARCOAL, linewidth=0.6, zorder=5))
                if nd.get("swatch_label"):
                    ax.text(tx + 0.08 + len(sws) * 0.19 + 0.01, sy, str(nd["swatch_label"]), ha="left", va="center", fontsize=5.8, color=MUTED_INK, zorder=5)
        else:
            y_off = float(nd.get("label_dy", -0.52))
            if ntitle:
                ax.text(cx, cy + y_off, ntitle, ha="center", va="center", fontsize=7.2, fontweight=fw, color=tcol, zorder=5)
            if nsub:
                ax.text(cx, cy + y_off - 0.21, nsub, ha="center", va="center", fontsize=6.0, color=MUTED_INK, zorder=5)

    # Render orthogonal connectors & verb labels
    style_map = {
        "primary": (CHARCOAL, 1.45, "-"),
        "secondary": (CHARCOAL, 1.15, "-"),
        "dashed": (SOFT_LINE, 1.0, "--"),
        "dotted": ("#6F7C8A", 0.95, (0, (3, 2))),
    }
    for ed in edges:
        pts = [(float(p[0]), float(p[1])) for p in ed.get("pts", [])]
        col, lw, ls = style_map.get(str(ed.get("style", "primary")), style_map["primary"])
        _ortho_arrow(ax, pts, color=str(ed.get("color", col)), lw=float(ed.get("lw", lw)), ls=ls, arrow=bool(ed.get("arrow", True)))
        lbl = str(ed.get("label", "")).strip()
        if lbl and ed.get("label_pos") is not None:
            lx, ly = float(ed["label_pos"][0]), float(ed["label_pos"][1])
            lbl = _sanitize_scripts_for_active_font(lbl)[0]
            lcol = MUTED_INK if str(ed.get("style")) in ("dashed", "dotted") else CHARCOAL
            ax.text(lx, ly, lbl, ha=str(ed.get("label_ha", "center")), va=str(ed.get("label_va", "bottom")), fontsize=6.1, color=lcol, zorder=6)

    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, facecolor="#FFFFFF")
    fig.savefig(pdf_path, facecolor="#FFFFFF")
    if save_svg:
        fig.savefig(stem.with_suffix(".svg"), facecolor="#FFFFFF")
    plt.close(fig)
    return png_path, pdf_path
