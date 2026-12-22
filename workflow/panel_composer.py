"""Multi-panel composite figure composer for Nature/Science-style (a)-(f) synthesis plates.

Takes any 2-6 rendered 300-DPI PNG panels (from our 50 built-in templates or custom Python scripts)
and composes them seamlessly onto a pure #FFFFFF canvas with:
  - Uniform bold lowercase `(a)`, `(b)`, `(c)`, ... panel labels (aligned outside image bounds)
  - 5 clean topology presets: `1x2`, `1x3`, `2x2`, `top_hero_bottom_2`, `left_hero_right_2`, `2x3`
  - Crisp optional plate suptitle & footer caption
  - Exports BOTH 300-DPI PNG and editable vector PDF (zero resampling blur)
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from templates.topjournal_styles import CHARCOAL, _ensure_glyph_font, _sanitize_scripts_for_active_font, apply_topjournal_rc

LAYOUT_PRESETS = {
    "1x2": (1, 2, (7.8, 3.6)),
    "1x3": (1, 3, (9.0, 3.2)),
    "2x2": (2, 2, (7.8, 5.8)),
    "2x3": (2, 3, (9.0, 5.7)),
    "top_hero_bottom_2": (2, 2, (7.8, 6.2)),
    "left_hero_right_2": (2, 2, (8.2, 5.1)),
}


def compose_multipanel(
    panels: Sequence[Tuple[str, Path]],
    layout: str = "2x2",
    out_stem: Path = Path("composed_plate"),
    suptitle: Optional[str] = None,
    footnote: Optional[str] = None,
    dpi: int = 300,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[Path, Path]:
    """Compose `(panel_subtitle, png_path)` pairs into a unified publication plate.

    Returns `(png_path, pdf_path)`.
    """
    if layout not in LAYOUT_PRESETS:
        raise ValueError(f"Unknown layout '{layout}'. Choose from: {sorted(LAYOUT_PRESETS)}")
    if not panels:
        raise ValueError("compose_multipanel requires at least 1 panel.")

    apply_topjournal_rc()
    rows, cols, default_sz = LAYOUT_PRESETS[layout]
    fw, fh = figsize or default_sz
    all_texts = [t for t in ([suptitle, footnote] + [s for s, _ in panels]) if t]
    _ensure_glyph_font(*all_texts)
    if suptitle:
        (suptitle,) = _sanitize_scripts_for_active_font(suptitle)
    if footnote:
        (footnote,) = _sanitize_scripts_for_active_font(footnote)

    fig = plt.figure(figsize=(fw, fh), dpi=dpi, facecolor="#FFFFFF")
    gs = fig.add_gridspec(rows, cols, wspace=0.06, hspace=0.14)

    axes_slots: List[plt.Axes] = []
    if layout == "top_hero_bottom_2":
        axes_slots = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    elif layout == "left_hero_right_2":
        axes_slots = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    else:
        for r in range(rows):
            for c in range(cols):
                axes_slots.append(fig.add_subplot(gs[r, c]))
    if len(panels) > len(axes_slots):
        plt.close(fig)
        raise ValueError(
            f"Too many panels ({len(panels)}) for layout '{layout}' (max {len(axes_slots)} slots)."
        )

    letters = "abcdefghi"
    for idx, ax in enumerate(axes_slots):
        if idx >= len(panels):
            ax.axis("off")
            continue
        subtitle, png_p = panels[idx]
        if subtitle:
            (subtitle,) = _sanitize_scripts_for_active_font(subtitle)
        with Image.open(png_p) as raw_im:
            if raw_im.mode in ("RGBA", "LA") or (raw_im.mode == "P" and "transparency" in raw_im.info):
                rgba = raw_im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                im = raw_im.convert("RGB")
        ax.imshow(im, interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        lbl = f"({letters[idx]}) {subtitle}".strip() if subtitle else f"({letters[idx]})"
        ax.set_title(lbl, loc="left", fontsize=8.8, fontweight="bold", color=CHARCOAL, pad=4)

    top_m = 0.90 if suptitle else 0.95
    bot_m = 0.06 if footnote else 0.02
    if suptitle:
        fig.suptitle(suptitle, fontsize=10.5, fontweight="bold", color=CHARCOAL, y=0.975)
    if footnote:
        fig.text(0.02, 0.015, footnote, fontsize=6.6, color="#55616E", ha="left", va="bottom")

    fig.subplots_adjust(left=0.02, right=0.98, top=top_m, bottom=bot_m)
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_out = out_stem.with_suffix(".png")
    pdf_out = out_stem.with_suffix(".pdf")
    fig.savefig(png_out, dpi=dpi, facecolor="#FFFFFF")
    fig.savefig(pdf_out, facecolor="#FFFFFF")
    plt.close(fig)
    return png_out, pdf_out
