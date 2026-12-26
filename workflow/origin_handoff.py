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


def _has_cjk_in_df(df: pd.DataFrame, units: Optional[Dict[str, str]] = None) -> bool:
    """Detect whether headers, units, or string sample cells contain CJK characters."""
    chunks: List[str] = [str(c) for c in df.columns.tolist()]
    if units:
        chunks.extend(str(v) for v in units.values())
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype).startswith("string"):
            chunks.extend(str(v) for v in df[col].dropna().head(50).tolist())
    for s in chunks:
        for ch in s:
            code = ord(ch)
            if 0x2E80 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFFEF:
                return True
    return False


def _read_delimited_with_fallback(src: Path, fixed_sep: Optional[str] = None) -> pd.DataFrame:
    """Read CSV/TSV robustly across UTF-8-SIG, UTF-8, GB18030, and Latin-1."""
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin1"):
        try:
            df_i = pd.read_csv(src, encoding=enc, sep=fixed_sep if fixed_sep is not None else ",")
            if fixed_sep is None and len(df_i.columns) == 1 and any(d in str(df_i.columns[0]) for d in (";", "\t")):
                sep = ";" if ";" in str(df_i.columns[0]) else "\t"
                df_i = pd.read_csv(src, encoding=enc, sep=sep)
            return df_i
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
    raise ValueError(f"Failed to decode {src.name}: {last_err}")


def export_origin_handoff_pack(
    data_path: str | Path,
    out_dir: str | Path,
    discipline: str = "multidisciplinary",
    column_roles: Optional[Dict[str, str]] = None,
    units: Optional[Dict[str, str]] = None,
    palette_hex: Optional[Sequence[str]] = None,
    target_figsize_in: Tuple[float, float] | Sequence[float] = (7.2, 4.4),
) -> Dict[str, Any]:
    """Write `<out_dir>/origin_data.csv` (UTF-8-SIG for clean Excel/Origin import) + `origin_style_guide.json`.

    When `units` is provided, also writes `<out_dir>/origin_data_with_units.csv` (row 1 = Long Name,
    row 2 = Units) matching OriginPro's CSV Connector multi-header convention.
    """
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
        df = _read_delimited_with_fallback(src, fixed_sep="\t")
    else:
        df = _read_delimited_with_fallback(src, fixed_sep=None)

    csv_out = out / "origin_data.csv"
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    units_csv_name: Optional[str] = None
    if units:
        units_out = out / "origin_data_with_units.csv"
        header_df = pd.DataFrame([[units.get(str(c), "") for c in df.columns]], columns=df.columns)
        combined = pd.concat([header_df, df.astype(object)], ignore_index=True)
        combined.to_csv(units_out, index=False, encoding="utf-8-sig")
        units_csv_name = units_out.name

    cjk_present = _has_cjk_in_df(df, units)
    font_family = "Microsoft YaHei" if cjk_present else "Arial"
    w_in, h_in = float(target_figsize_in[0]), float(target_figsize_in[1])

    roles = column_roles or {
        c: ("X" if i == 0 else "Y") for i, c in enumerate(df.columns.tolist())
    }
    labtalk_lines = [
        f"page.width = {w_in:.2f};",
        f"page.height = {h_in:.2f};",
        "page.unit = 0;  // inch",
        "layer.x.thickness = 0.9;",
        "layer.y.thickness = 0.9;",
        "layer.x2.showAxes = 0;  // hide top spine",
        "layer.y2.showAxes = 0;  // hide right spine",
        "layer.x.ticks = 8;  // major outward ticks",
        "layer.y.ticks = 8;",
    ]
    guide = {
        "origin_compatibility": "Origin / OriginPro 2021+ (drag-and-drop UTF-8-SIG CSV)",
        "source_file": src.name,
        "csv_path": csv_out.name,
        "csv_with_units_path": units_csv_name,
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
        "column_roles": roles,
        "units": units or {},
        "cjk_detected": cjk_present,
        "discipline": discipline,
        "publication_style_lock": {
            "background_color": "#FFFFFF",
            "font_family": font_family,
            "latin_font_family": "Arial",
            "cjk_fallback_font": "Microsoft YaHei",
            "tick_direction": "out",
            "axis_color": CHARCOAL,
            "axis_linewidth_pt": 0.9,
            "show_top_right_frame": False,
            "primary_palette_hex": list(palette_hex) if palette_hex else list(OKABE_ITO),
            "pastel_fills_hex": dict(PASTELS),
            "page_width_in": w_in,
            "page_height_in": h_in,
            "export_dpi": 300,
            "export_formats": ["PNG (300+ DPI)", "PDF (embedded fonts)"],
        },
        "labtalk_style_snippet": "\n".join(labtalk_lines),
        "labtalk_quick_note": (
            f"File -> Import -> Single ASCII ({csv_out.name}); set Page Width/Height in "
            f"Plot Details -> Print/Dimensions, remove Top/Right axes, set {font_family} 8-9pt, "
            "and export PNG 300 DPI + vector PDF."
        ),
    }
    guide_out = out / "origin_style_guide.json"
    guide_out.write_text(json.dumps(guide, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return guide
