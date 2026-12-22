"""Image quality control, perceptual dHash dedup, visual fingerprinting, and heuristic tagging."""
from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = 80_000_000

# Caption-based initial chart taxonomy heuristics (later refined in Colab via SigLIP zero-shot)
CHART_TAXONOMY_RULES: List[Tuple[str, re.Pattern]] = [
    ("architecture_workflow", re.compile(r"\b(workflow|pipeline|architecture|framework|schematic|overview|diagram|flowchart|block diagram|mechanism)\b", re.I)),
    ("heatmap_matrix", re.compile(r"\b(heatmap|heat map|confusion matrix|correlation matrix|clustermap|matrix)\b", re.I)),
    ("scatter_regression", re.compile(r"\b(scatter|regression|correlation|r\s*=|r2|r²|linear fit|trend line)\b", re.I)),
    ("distribution_violin_box", re.compile(r"\b(boxplot|box plot|violin|raincloud|histogram|density|distribution|ridgeline|cdf|pdf)\b", re.I)),
    ("bar_grouped_stacked", re.compile(r"\b(bar chart|bar plot|barplot|stacked bar|grouped bar|ablation|benchmark|comparison across)\b", re.I)),
    ("timeseries_trajectory", re.compile(r"\b(time series|time-series|temporal|trajectory|dynamics|evolution over|epoch|training curve|loss curve)\b", re.I)),
    ("geospatial_map", re.compile(r"\b(spatial map|geographic|latitude|longitude|global map|regional map|catchment|basin|remote sensing|satellite|elevation)\b", re.I)),
    ("omics_volcano_umap", re.compile(r"\b(umap|t-sne|tsne|pca|volcano|manhattan|phylogen|cladogram|single-cell|scrna|enrichment|pathway|circos)\b", re.I)),
    ("survival_forest_clinical", re.compile(r"\b(kaplan-meier|survival|hazard ratio|forest plot|odds ratio|roc curve|auroc|auc|precision-recall)\b", re.I)),
    ("network_graph_sankey", re.compile(r"\b(network|graph|sankey|alluvial|chord diagram|bipartite|interaction network|tree|waterfall)\b", re.I)),
    ("radar_polar_circos", re.compile(r"\b(radar|spider plot|polar plot|circos|radial|sunburst|donut|rose diagram)\b", re.I)),
    ("ternary_contour_phase", re.compile(r"\b(ternary|contour|phase diagram|ashby|pareto frontier|iso-?line|surface plot)\b", re.I)),
    ("microscopy_imaging", re.compile(r"\b(microscopy|immunofluorescence|confocal|sem |tem |cryo-em|histolog|staining|scale bar|tomography|mri)\b", re.I)),
    ("spectra_phase_3d", re.compile(r"\b(spectrum|spectra|spectroscopy|diffraction|xrd|raman|nmr|phase diagram|band structure|surface plot|3d |contour)\b", re.I)),
]

_PANEL_RE = re.compile(
    r"(?:^|[\s.;(])([a-l])\s*[,).:]\s+[A-Z0-9]|"
    r"\(([a-lA-L])\)|"
    r"(?:^|[\s.;])([A-L])\s*[,).:]\s+[A-Z]"
)


def infer_caption_tags(caption: str) -> Tuple[List[str], List[str]]:
    """Return (chart_tags_heuristic, detected_panel_labels)."""
    tags: List[str] = []
    if caption:
        for tag, pat in CHART_TAXONOMY_RULES:
            if pat.search(caption):
                tags.append(tag)
        if not tags:
            tags.append("general_scientific")
    else:
        tags.append("unlabeled")

    panels_seen: List[str] = []
    if caption:
        for m in _PANEL_RE.finditer(caption):
            lbl = (m.group(1) or m.group(2) or m.group(3) or "").lower()
            if lbl and lbl not in panels_seen:
                panels_seen.append(lbl)
    # Require sequential panel letters starting with 'a' and 'b' to avoid false positives
    if not (len(panels_seen) >= 2 and "a" in panels_seen and "b" in panels_seen):
        panels_seen = []
    return tags, sorted(panels_seen)


def compute_dhash64(img: Image.Image) -> str:
    """Compute a 64-bit difference hash as a 16-char hex string."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return f"{bits:016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def extract_visual_fingerprint(img: Image.Image) -> Dict[str, Any]:
    """Fast visual statistics for white canvas ratio, dominant palette, saturation, and edge density."""
    thumb = img.convert("RGB")
    thumb.thumbnail((320, 320), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.uint8)
    h, w, _ = arr.shape

    # Background ratios
    white_mask = (arr[:, :, 0] >= 242) & (arr[:, :, 1] >= 242) & (arr[:, :, 2] >= 242)
    dark_mask = (arr[:, :, 0] <= 25) & (arr[:, :, 1] <= 25) & (arr[:, :, 2] <= 25)
    white_ratio = float(white_mask.mean())
    dark_ratio = float(dark_mask.mean())

    # HSV saturation on non-white pixels
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.float32) / 255.0
    sat = hsv[:, :, 1]
    non_white = ~white_mask
    mean_sat = float(sat[non_white].mean()) if non_white.any() else 0.0

    # Edge density via Sobel-like simple finite differences on grayscale
    gray = np.asarray(thumb.convert("L"), dtype=np.float32) / 255.0
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float(0.5 * (gx.mean() + gy.mean()))

    # Dominant chromatic palette (quantized 16-bin RGB, ignoring near-white and near-black/gray)
    chroma_mask = (~white_mask) & (~dark_mask) & (sat >= 0.16)
    palette: List[str] = []
    if chroma_mask.sum() >= 30:
        px = arr[chroma_mask]
        q = (px // 24) * 24 + 12
        q = np.clip(q, 0, 255).astype(np.uint8)
        codes = (q[:, 0].astype(np.int32) << 16) | (q[:, 1].astype(np.int32) << 8) | q[:, 2].astype(np.int32)
        uniq, counts = np.unique(codes, return_counts=True)
        order = np.argsort(-counts)
        chosen: List[Tuple[int, int, int]] = []
        for idx in order:
            c = int(uniq[idx])
            r, g, b = (c >> 16) & 255, (c >> 8) & 255, c & 255
            # Keep visually distinct swatches (Euclidean RGB distance >= 42)
            if all((r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2 >= 42 ** 2 for cr, cg, cb in chosen):
                chosen.append((r, g, b))
                palette.append(f"#{r:02X}{g:02X}{b:02X}")
                if len(palette) >= 6:
                    break

    return {
        "white_bg_ratio": round(white_ratio, 4),
        "is_dark_bg": bool(dark_ratio > 0.35 and white_ratio < 0.25),
        "dominant_hex_palette": palette,
        "mean_saturation": round(mean_sat, 4),
        "edge_density": round(edge_density, 4),
        "std_luma": round(float(gray.std()), 4),
    }


def validate_and_encode_image(
    raw_bytes: bytes,
    min_long: int = 550,
    min_short: int = 280,
    max_side: int = 1600,
) -> Optional[Tuple[bytes, Dict[str, Any]]]:
    """Validate raw image bytes, reject broken/tiny/blank/banner artifacts, encode clean WebP."""
    if not raw_bytes or len(raw_bytes) < 5_000:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            w, h = im.size
            if max(w, h) < min_long or min(w, h) < min_short:
                return None
            aspect = w / float(h)
            if aspect < 0.28 or aspect > 4.2:
                return None

            # Flatten transparency onto pure white canvas
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = bg
            else:
                rgb = im.convert("RGB")

            fp = extract_visual_fingerprint(rgb)
            # Reject blank/nearly-blank frames or pure solid color bars
            if fp["white_bg_ratio"] > 0.985 or fp["std_luma"] < 0.035:
                return None

            dhash = compute_dhash64(rgb)

            # Cap maximum dimension cleanly while preserving publication crispness
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                nw, nh = int(round(w * scale)), int(round(h * scale))
                rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                w, h = nw, nh

            out = io.BytesIO()
            rgb.save(out, format="WEBP", quality=90, method=4)
            webp_bytes = out.getvalue()

            meta = {
                "width": w,
                "height": h,
                "aspect_ratio": round(w / float(h), 4),
                "file_ext": "webp",
                "file_bytes": len(webp_bytes),
                "dhash_64": dhash,
                "white_bg_ratio": fp["white_bg_ratio"],
                "is_dark_bg": fp["is_dark_bg"],
                "dominant_hex_palette": fp["dominant_hex_palette"],
                "mean_saturation": fp["mean_saturation"],
                "edge_density": fp["edge_density"],
            }
            return webp_bytes, meta
    except Exception:
        return None
