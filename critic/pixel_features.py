"""Fast 48-dimensional OpenCV + NumPy pixel feature extractor for local <50ms Critic inference."""
from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

DISCIPLINES_ORDER = [
    "ai_cs",
    "chemistry_materials",
    "earth_climate",
    "econ_social",
    "engineering_agriculture",
    "life_medicine",
    "multidisciplinary",
    "physics_astronomy",
]

FEATURE_NAMES_48: List[str] = [
    "log_width", "log_height", "aspect_ratio", "aspect_log",
    "white_ratio", "dark_ratio", "border_white_flag", "border_luma_norm",
    "border_tint_dist_norm", "edge_ink_top", "edge_ink_bottom", "edge_ink_left", "edge_ink_right",
    "grid_white_00", "grid_white_01", "grid_white_02",
    "grid_white_10", "grid_white_11", "grid_white_12",
    "grid_white_20", "grid_white_21", "grid_white_22",
    "mean_sat", "p90_sat", "high_sat_ratio", "vivid_hue_bins_norm",
    "lab_a_std", "lab_b_std", "lab_l_mean", "lab_l_std",
    "ink_p05_luma", "ink_p25_luma", "laplacian_var_log", "sobel_mean",
    "sobel_p95", "fft_highfreq_ratio", "canny_density",
    "cc_density_norm", "cc_small_text_ratio", "cc_large_block_ratio",
    "h_line_score", "v_line_score",
    "nonwhite_center_x", "nonwhite_center_y", "nonwhite_spread_x", "nonwhite_spread_y",
    "jpeg_blockiness", "color_entropy_norm",
]


def extract_pixel_48d(img: Image.Image) -> np.ndarray:
    """Extract 48 fast, scale-consistent OpenCV pixel descriptors in ~30-50ms on CPU."""
    w, h = img.size
    ar = w / float(max(1, h))

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        rgb = bg
    elif img.mode.startswith("I;16") or img.mode == "I":
        arr_i = np.asarray(img, dtype=np.float32)
        mx = float(arr_i.max()) if arr_i.size else 1.0
        scale_i = 65535.0 if mx > 255.0 else 255.0
        u8 = np.clip(arr_i * (255.0 / max(scale_i, 1.0)), 0, 255).astype(np.uint8)
        rgb = Image.fromarray(u8, mode="L").convert("RGB")
    elif img.mode == "F":
        arr_f = np.nan_to_num(np.asarray(img, dtype=np.float32), nan=0.0)
        lo_f, hi_f = float(arr_f.min()), float(arr_f.max())
        u8 = np.clip((arr_f - lo_f) / max(1e-6, hi_f - lo_f) * 255.0, 0, 255).astype(np.uint8)
        rgb = Image.fromarray(u8, mode="L").convert("RGB")
    else:
        rgb = img.convert("RGB")

    # Full-res 4-side edge clipping & border color
    arr_full = np.asarray(rgb, dtype=np.uint8)
    top_b = arr_full[:3, :, :].reshape(-1, 3)
    bot_b = arr_full[-3:, :, :].reshape(-1, 3)
    lft_b = arr_full[:, :3, :].reshape(-1, 3)
    rgt_b = arr_full[:, -3:, :].reshape(-1, 3)
    border_all = np.concatenate([top_b, bot_b, lft_b, rgt_b], axis=0)
    b_med = np.median(border_all, axis=0)
    border_white = 1.0 if np.all(b_med >= 245) else 0.0
    border_luma = float(0.299 * b_med[0] + 0.587 * b_med[1] + 0.114 * b_med[2]) / 255.0
    border_tint = float(np.linalg.norm(b_med - np.array([255.0, 255.0, 255.0]))) / 441.67

    edge_ink_top = float(np.mean(np.max(top_b, axis=1) < 200))
    edge_ink_bot = float(np.mean(np.max(bot_b, axis=1) < 200))
    edge_ink_lft = float(np.mean(np.max(lft_b, axis=1) < 200))
    edge_ink_rgt = float(np.mean(np.max(rgt_b, axis=1) < 200))

    # Standardize analysis canvas to max side 512 using OpenCV
    scale = 512.0 / float(max(w, h))
    nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    arr = cv2.resize(arr_full, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray_f = gray.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)

    white_mask = (arr[:, :, 0] >= 242) & (arr[:, :, 1] >= 242) & (arr[:, :, 2] >= 242)
    dark_mask = (arr[:, :, 0] <= 25) & (arr[:, :, 1] <= 25) & (arr[:, :, 2] <= 25)
    white_ratio = float(white_mask.mean())
    dark_ratio = float(dark_mask.mean())

    # 3x3 spatial whitespace balance grid
    grid_white: List[float] = []
    ys = np.linspace(0, nh, 4, dtype=int)
    xs = np.linspace(0, nw, 4, dtype=int)
    for r in range(3):
        for c in range(3):
            patch = white_mask[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            grid_white.append(float(patch.mean()) if patch.size else 1.0)

    non_white = ~white_mask
    sat = hsv[:, :, 1] / 255.0
    hue = hsv[:, :, 0] / 180.0
    val = hsv[:, :, 2] / 255.0

    if non_white.any():
        sat_nw = sat[non_white]
        mean_sat = float(sat_nw.mean())
        p90_sat = float(np.percentile(sat_nw, 90))
        high_sat_ratio = float((sat_nw >= 0.75).mean())
        gray_nw = gray_f[non_white]
        ink_p05 = float(np.percentile(gray_nw, 5))
        ink_p25 = float(np.percentile(gray_nw, 25))
        # Guard against 512px downsampling blurring razor-sharp 300 DPI dark text/strokes over large pastel fills
        nw_full = (arr_full[:, :, 0] < 242) | (arr_full[:, :, 1] < 242) | (arr_full[:, :, 2] < 242)
        if nw_full.any():
            luma_u8 = (
                (77 * arr_full[:, :, 0].astype(np.uint16)
                 + 150 * arr_full[:, :, 1].astype(np.uint16)
                 + 29 * arr_full[:, :, 2].astype(np.uint16)) >> 8
            )[nw_full]
            hist_l = np.bincount(luma_u8, minlength=256)
            cdf_l = np.cumsum(hist_l)
            p05_full = float(np.searchsorted(cdf_l, max(1, int(0.05 * int(cdf_l[-1]))))) / 255.0
            ink_p05 = min(ink_p05, p05_full)
    else:
        mean_sat = p90_sat = high_sat_ratio = 0.0
        ink_p05 = ink_p25 = 1.0

    vivid = (sat >= 0.55) & (val >= 0.35) & non_white
    vivid_bins = 0
    if vivid.sum() >= 80:
        hb = np.floor(hue[vivid] * 6).astype(int) % 6
        cnt = np.bincount(hb, minlength=6) / float(vivid.sum())
        vivid_bins = int(np.sum(cnt >= 0.06))

    lab_l_mean = float(lab[:, :, 0].mean() / 255.0)
    lab_l_std = float(lab[:, :, 0].std() / 128.0)
    lab_a_std = float(lab[:, :, 1].std() / 64.0)
    lab_b_std = float(lab[:, :, 2].std() / 64.0)

    # Sharpness: Laplacian variance + Sobel + FFT high-frequency energy
    lap = cv2.Laplacian(gray_f, cv2.CV_32F)
    lap_var_log = float(np.log1p(max(0.0, float(lap.var())) * 1000.0))
    sx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    smag = np.hypot(sx, sy)
    sobel_mean = float(smag.mean())
    sobel_p95 = float(np.percentile(smag, 95))

    # FFT high-frequency print crispness ratio
    g256 = cv2.resize(gray_f, (256, 256), interpolation=cv2.INTER_AREA)
    fshift = np.fft.fftshift(np.fft.fft2(g256 - g256.mean()))
    mag = np.abs(fshift)
    yy, xx = np.ogrid[:256, :256]
    rad = np.hypot(yy - 128, xx - 128)
    total_e = float(mag.sum()) + 1e-8
    fft_hf = float(mag[rad >= 48].sum() / total_e)

    # Canny edge & connected-component crowding statistics
    edges = cv2.Canny(gray, 60, 160)
    canny_density = float((edges > 0).mean())

    ink_bin = ((gray < 210) & non_white).astype(np.uint8)
    num_lbl, _, stats_cc, _ = cv2.connectedComponentsWithStats(ink_bin, connectivity=8)
    areas = stats_cc[1:, cv2.CC_STAT_AREA] if num_lbl > 1 else np.array([], dtype=np.int32)
    area_tot = float(nw * nh)
    cc_density = float(min(1.0, len(areas) / 1500.0))
    if len(areas) > 0:
        small_text = float(np.mean((areas >= 4) & (areas <= 160)))
        large_blk = float(np.mean(areas >= 0.005 * area_tot))
    else:
        small_text = large_blk = 0.0

    # Horizontal & vertical axis/spine alignment energy
    row_proj = np.mean(ink_bin, axis=1)
    col_proj = np.mean(ink_bin, axis=0)
    h_line_score = float(np.percentile(row_proj, 98))
    v_line_score = float(np.percentile(col_proj, 98))

    # Spatial center-of-mass & spread of non-white ink
    ys_nw, xs_nw = np.nonzero(non_white)
    if len(xs_nw) > 0:
        cx = float(xs_nw.mean() / nw)
        cy = float(ys_nw.mean() / nh)
        sx_nw = float(xs_nw.std() / nw)
        sy_nw = float(ys_nw.std() / nh)
    else:
        cx = cy = 0.5
        sx_nw = sy_nw = 0.0

    # 8x8 JPEG blockiness artifact indicator
    if nh >= 24 and nw >= 24:
        a_b = gray_f[7:-1:8, :]
        b_b = gray_f[8::8, :]
        n_b = min(a_b.shape[0], b_b.shape[0])
        dh_b = float(np.abs(a_b[:n_b, :] - b_b[:n_b, :]).mean()) if n_b > 0 else 0.0
        dh_all = float(np.abs(np.diff(gray_f, axis=0)).mean()) + 1e-6
        jpeg_block = float(min(3.0, dh_b / dh_all))
    else:
        jpeg_block = 1.0

    # Quantized RGB color entropy (4x4x4 = 64 bins)
    q = (arr // 64).astype(np.int32)
    codes = q[:, :, 0] * 16 + q[:, :, 1] * 4 + q[:, :, 2]
    hist = np.bincount(codes.ravel(), minlength=64).astype(np.float64)
    p = hist / (hist.sum() + 1e-8)
    p = p[p > 0]
    color_entropy = float(-(p * np.log2(p)).sum() / 6.0)

    # Piecewise proportional saturation of resolution scale above 2280 px (prevents z > +3.0 log_width OOD penalty
    # on ultra-HD 8.0-10.0 in @ 300-450 DPI figures while preserving exact aspect ratio and low-res penalty)
    if max(w, h) > 2280:
        s_cap = 2280.0 / float(max(w, h))
        eff_w, eff_h = w * s_cap, h * s_cap
    else:
        eff_w, eff_h = float(w), float(h)

    vec = np.array([
        np.log1p(eff_w) / 8.0,
        np.log1p(eff_h) / 8.0,
        min(4.0, ar) / 4.0,
        float(np.clip(np.log(max(0.1, ar)), -2.0, 2.0)),
        white_ratio,
        dark_ratio,
        border_white,
        border_luma,
        border_tint,
        edge_ink_top,
        edge_ink_bot,
        edge_ink_lft,
        edge_ink_rgt,
        *grid_white,
        mean_sat,
        p90_sat,
        high_sat_ratio,
        vivid_bins / 6.0,
        lab_a_std,
        lab_b_std,
        lab_l_mean,
        lab_l_std,
        ink_p05,
        ink_p25,
        lap_var_log / 8.0,
        sobel_mean,
        sobel_p95,
        fft_hf,
        canny_density,
        cc_density,
        small_text,
        large_blk,
        h_line_score,
        v_line_score,
        cx,
        cy,
        sx_nw,
        sy_nw,
        jpeg_block / 3.0,
        color_entropy,
    ], dtype=np.float32)

    return np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=0.0)


def discipline_onehot(discipline: str) -> np.ndarray:
    v = np.zeros(len(DISCIPLINES_ORDER), dtype=np.float32)
    d = (discipline or "").lower()
    if d in DISCIPLINES_ORDER:
        v[DISCIPLINES_ORDER.index(d)] = 1.0
    return v
