"""Optional zero-license OriginLab handoff pack exporter (CSV + JSON styling guide).

OriginPro is commercial Windows-only software, so core automation and CI stay 100%
on cross-platform Python (Matplotlib/SciPy). Researchers who want manual interactive
peak-fitting or GUI tweaks in OriginPro can export any tabular dataset into an
Origin-ready UTF-8 CSV plus a companion publication styling card (palette, fonts,
aspect ratio, and recommended LabTalk import settings).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from templates.topjournal_styles import CHARCOAL, OKABE_ITO, PASTELS


def export_origin_handoff_pack(
    data_path: str | Path,
    out_dir: str | Path,
    discipline: str = "multidisciplinary",
    column_roles: Optional[Dict[str, str]] = None,
    units: Optional[Dict[str, str]] = None,
    palette_hex: Optional[Sequence[str]] = None,
    target_figsize_in: Tuple[float, float] | Sequence[float] = (7.2, 4.4),
) -> Dict[str, Any]:
    """Write `<out_dir>/origin_data.csv` (UTF-8-SIG for clean Excel/Origin import) + `origin_style_guide.json`."""
    from pathlib import Path as _P
    src = _P(data_path)
    out = _P(out_dir)
    if float(target_figsize_in[0]) <= 0 or float(target_figsize_in[1]) <= 0:
        raise ValueError(f"target_figsize_in must be positive, got {target_figsize_in}.")
    sfx = src.suffix.lower()
    if sfx in {".json", ".jsonl"}:
        raise ValueError(f"Origin handoff requires tabular input (.csv/.tsv/.parquet/.xlsx), not {sfx}.")
    out.mkdir(parents=True, exist_ok=True)

    if sfx in {".parquet"}:
        df = pd.read_parquet(src)
    elif sfx in {".xlsx", ".xls"}:
        df = pd.read_excel(src)
    elif sfx in {".tsv"}:
        df = pd.read_csv(src, sep="\t")
    else:
        def _read_delimited(enc: str) -> pd.DataFrame:
            df_i = pd.read_csv(src, encoding=enc)
            if len(df_i.columns) == 1 and any(d in str(df_i.columns[0]) for d in (";", "\t")):
                sep = ";" if ";" in str(df_i.columns[0]) else "\t"
                df_i = pd.read_csv(src, encoding=enc, sep=sep)
            return df_i

        try:
            df = _read_delimited("utf-8-sig")
        except Exception:
            df = _read_delimited("gb18030")

    csv_out = out / "origin_data.csv"
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    roles = column_roles or {
        c: ("X" if i == 0 else "Y") for i, c in enumerate(df.columns.tolist())
    }
    guide = {
        "origin_compatibility": "Origin / OriginPro 2021+ (drag-and-drop UTF-8-SIG CSV)",
        "source_file": src.name,
        "csv_path": csv_out.name,
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
        "column_roles": roles,
        "units": units or {},
        "discipline": discipline,
        "publication_style_lock": {
            "background_color": "#FFFFFF",
            "font_family": "Arial",
            "tick_direction": "out",
            "axis_color": CHARCOAL,
            "axis_linewidth_pt": 0.9,
            "show_top_right_frame": False,
            "primary_palette_hex": list(palette_hex) if palette_hex else list(OKABE_ITO),
            "pastel_fills_hex": dict(PASTELS),
            "page_width_in": float(target_figsize_in[0]),
            "page_height_in": float(target_figsize_in[1]),
            "export_dpi": 300,
            "export_formats": ["PNG (300+ DPI)", "PDF (embedded fonts)"],
        },
        "labtalk_quick_note": (
            "File -> Import -> Single ASCII (origin_data.csv); set Page Width/Height in "
            "Plot Details -> Print/Dimensions, remove Top/Right axes, set Arial 8-9pt, "
            "and export PNG 300 DPI + vector PDF."
        ),
    }
    guide_out = out / "origin_style_guide.json"
    guide_out.write_text(json.dumps(guide, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return guide
