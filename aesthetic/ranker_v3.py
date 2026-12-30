"""Optional lazy-loaded inference for Aesthetic Ranker v3 (`SigLIP-SO400M + 0.45*L2(DeAI18)`).

Strict Isolation & Zero-PyTorch Default Contract:
- `torch` and `timm` are NEVER imported at module import time.
- Only loaded when the user explicitly requests `--v3` or calls `score_ranker_v3()`.
- Completely isolated from `critic/` (never changes compliance PASS/FAIL or exit codes).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image

from .composition_scorer import _load_rgb
from .deai_features import compute_box_soup_metrics, extract_deai_vector
from .rule_engine import extract_engine_rule_vector

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "aesthetic_ranker_v3.npz"
DEFAULT_TIMM_MODEL = "vit_so400m_patch14_siglip_384"

_MODEL_CACHE: Dict[Tuple[str, str], Tuple[Any, Any]] = {}


def _extract_deai18_vector(rgb: np.ndarray) -> np.ndarray:
    """Exact 18-dim handcrafted vector used to train `aesthetic_ranker_v3.npz`.

    Layout: `[DeAI_12d, BoxSoup_4d (scaled), squint_hierarchy_ratio, four_side_frame_score]`.
    """
    d12 = extract_deai_vector(rgb)
    bm = compute_box_soup_metrics(rgb)
    b4 = np.array(
        [
            min(float(bm["rect_box_count"]), 30.0) / 10.0,
            min(float(bm["rect_area_cv"]), 2.0),
            min(float(bm["max_equal_cluster"]), 25.0) / 10.0,
            float(bm["box_soup_risk"]),
        ],
        dtype=np.float32,
    )
    e6 = extract_engine_rule_vector(rgb)
    return np.concatenate([d12, b4, e6[:2]]).astype(np.float32)


def _get_timm_model(model_name: str, device: str) -> Tuple[Any, Any]:
    key = (model_name, device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    import timm
    import torch

    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    tfm = timm.data.create_transform(**cfg, is_training=False)
    _MODEL_CACHE[key] = (model, tfm)
    return model, tfm


def score_ranker_v3(
    image_path: Union[str, Path],
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run optional unit-L2 balanced Ranker v3 inference on one image.

    Returns a dictionary with `available=True`, `v3_prob_gold` in [0, 1], and `v3_logit`.
    If `torch`/`timm` or the weights file is missing, returns `available=False` gracefully.
    """
    wpath = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
    if not wpath.is_file():
        return {
            "available": False,
            "error": f"Ranker v3 weights not found: {wpath}",
            "weights_file": str(wpath),
        }

    try:
        import timm  # noqa: F401
        import torch
    except ImportError as exc:
        return {
            "available": False,
            "error": f"Optional dependency missing ({exc}).",
            "install_hint": "pip install torch timm",
        }

    img_path = Path(image_path)
    if not img_path.is_file():
        return {"available": False, "error": f"Image not found: {img_path}"}

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    w = np.load(str(wpath), allow_pickle=False)
    coef = w["coef"].astype(np.float32).reshape(-1)
    intercept = float(w["intercept"].reshape(-1)[0])
    mu = w["scaler_mean"].astype(np.float32).reshape(-1)
    sd_raw = w["scaler_std"].astype(np.float32).reshape(-1)
    sd = np.where(sd_raw < 1e-6, 1.0, sd_raw)
    w_hand = float(w["hand_weight"].reshape(-1)[0]) if "hand_weight" in w.files else 0.45
    use_l2 = bool(int(w["hand_l2_norm"].reshape(-1)[0])) if "hand_l2_norm" in w.files else True

    rgb = _load_rgb(img_path)
    h18 = _extract_deai18_vector(rgb)
    hz = (h18 - mu) / sd
    hz_feat = (hz / (float(np.linalg.norm(hz)) + 1e-8)) if use_l2 else hz

    model, tfm = _get_timm_model(DEFAULT_TIMM_MODEL, dev)
    with Image.open(img_path) as im:
        pil_rgb = im.convert("RGB")
        x = tfm(pil_rgb).unsqueeze(0).to(dev)
    with torch.inference_mode():
        emb = model(x).float().cpu().numpy().reshape(-1)
    emb_unit = emb / (float(np.linalg.norm(emb)) + 1e-8)

    feat = np.concatenate([emb_unit, w_hand * hz_feat]).astype(np.float32)
    logit = float(np.dot(feat, coef) + intercept)
    prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0))))

    return {
        "available": True,
        "isolated_from_critic": True,
        "v3_prob_gold": round(prob, 4),
        "v3_logit": round(logit, 4),
        "w_hand": round(w_hand, 4),
        "model_id": DEFAULT_TIMM_MODEL,
        "device": dev,
        "weights_file": wpath.name,
    }
