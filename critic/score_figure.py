"""Unified Top-Journal Figure Critic CLI (Tier-1 Deterministic/PDF + Tier-2 Trained OpenCV Neural Critic + Optional Visual-Jev Fusion).

Runs 100% locally in <0.25s on CPU (no GPU required) once `topjournal_pixel_critic_v1.pt`
is synced into `critic/weights/` or downloaded from GitHub Release.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from PIL import Image
from scipy.special import erf

from .color_accessibility_audit import audit_image_color_accessibility
from .deterministic_audit import _load_dna, audit_figure
from .pixel_features import DISCIPLINES_ORDER, extract_pixel_48d, discipline_onehot
from .scientific_integrity_audit import audit_script_integrity

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "critic" / "weights" / "topjournal_pixel_critic_v1.pt"
DEFAULT_NPZ_WEIGHTS = ROOT / "critic" / "weights" / "topjournal_pixel_critic_v1.npz"

AXIS_KEYS_NEURAL = [
    "canvas_cleanliness",
    "color_restraint",
    "resolution_crispness",
    "margin_integrity",
    "layout_geometry",
]


def _build_pixel_critic_net(in_dim: int):
    class PixelCriticNet(nn.Module):
        def __init__(self, d_in: int):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(d_in, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(192, 96),
                nn.LayerNorm(96),
                nn.GELU(),
                nn.Dropout(0.10),
            )
            self.head_quality = nn.Linear(96, 1)  # Pairwise-ranked publication score logit -> sigmoid * 100
            self.head_axes = nn.Linear(96, 5)     # 5 visual quality axes -> sigmoid * 100
            self.head_defect = nn.Linear(96, 7)   # 0=clean, 1..6=specific defect classes

        def forward(self, x):
            h = self.trunk(x)
            return self.head_quality(h).squeeze(-1), self.head_axes(h), self.head_defect(h)

    return PixelCriticNet(in_dim)


def _np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _np_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _np_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _np_softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def score_with_neural_pixel_critic(
    image_path: Path,
    discipline: str,
    weights_path: Path = DEFAULT_WEIGHTS,
) -> Optional[Dict[str, Any]]:
    # Prefer zero-PyTorch bit-exact NumPy checkpoint (.npz) whenever available (<10 ms on any CPU)
    npz_candidate = weights_path if weights_path.suffix == ".npz" else weights_path.with_suffix(".npz")
    if not npz_candidate.exists() and weights_path == DEFAULT_WEIGHTS and DEFAULT_NPZ_WEIGHTS.exists():
        npz_candidate = DEFAULT_NPZ_WEIGHTS

    if npz_candidate.exists():
        d = np.load(npz_candidate)
        feat48 = extract_pixel_48d(Image.open(image_path))
        x_raw = np.concatenate([feat48, discipline_onehot(discipline)], axis=0).astype(np.float32)
        mean = d["feat_mean"].astype(np.float32)
        std = d["feat_std"].astype(np.float32)
        x_norm = ((x_raw - mean) / np.where(std < 1e-6, 1.0, std))[None, :]

        h = x_norm @ d["sd__trunk.0.weight"].T + d["sd__trunk.0.bias"]
        h = _np_gelu(_np_layernorm(h, d["sd__trunk.1.weight"], d["sd__trunk.1.bias"]))
        h = h @ d["sd__trunk.4.weight"].T + d["sd__trunk.4.bias"]
        h = _np_gelu(_np_layernorm(h, d["sd__trunk.5.weight"], d["sd__trunk.5.bias"]))

        q_logit = float((h @ d["sd__head_quality.weight"].T + d["sd__head_quality.bias"]).squeeze())
        ax_logits = (h @ d["sd__head_axes.weight"].T + d["sd__head_axes.bias"]).squeeze(0)
        def_logits = (h @ d["sd__head_defect.weight"].T + d["sd__head_defect.bias"]).squeeze(0)

        q_score = float(_np_sigmoid(q_logit) * 100.0)
        ax_scores = (_np_sigmoid(ax_logits) * 100.0).tolist()
        def_probs = _np_softmax(def_logits)
        defect_labels = [str(s) for s in d["defect_labels"].tolist()]
        top_def_idx = int(np.argmax(def_probs))
        return {
            "weights": str(npz_candidate.name),
            "engine": "numpy_exact",
            "neural_overall_score": round(q_score, 1),
            "neural_axis_scores": {k: round(v, 1) for k, v in zip(AXIS_KEYS_NEURAL, ax_scores)},
            "predicted_class": defect_labels[top_def_idx],
            "clean_probability": round(float(def_probs[0]), 4),
            "defect_probabilities": {lbl: round(float(p), 4) for lbl, p in zip(defect_labels, def_probs)},
        }

    if torch is None or not weights_path.exists():
        return None
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    feat48 = extract_pixel_48d(Image.open(image_path))
    x_raw = np.concatenate([feat48, discipline_onehot(discipline)], axis=0).astype(np.float32)
    mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
    std = np.asarray(ckpt["feat_std"], dtype=np.float32)
    x_norm = (x_raw - mean) / np.where(std < 1e-6, 1.0, std)

    net = _build_pixel_critic_net(int(ckpt["in_dim"]))
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    with torch.no_grad():
        xt = torch.tensor(x_norm[None, :], dtype=torch.float32)
        q_logit, ax_logits, def_logits = net(xt)
        q_score = float(torch.sigmoid(q_logit).item() * 100.0)
        ax_scores = (torch.sigmoid(ax_logits).squeeze(0).numpy() * 100.0).tolist()
        def_probs = torch.softmax(def_logits, dim=-1).squeeze(0).numpy()

    defect_labels = ckpt.get("defect_labels", [
        "clean_publication",
        "canvas_tinted_or_dark",
        "color_oversaturated_neon",
        "resolution_blurry_jpeg",
        "margin_clipped_border",
        "aspect_stretched_distortion",
        "contrast_washed_out",
    ])
    top_def_idx = int(np.argmax(def_probs))
    return {
        "weights": str(weights_path.name),
        "engine": "pytorch",
        "neural_overall_score": round(q_score, 1),
        "neural_axis_scores": {k: round(v, 1) for k, v in zip(AXIS_KEYS_NEURAL, ax_scores)},
        "predicted_class": defect_labels[top_def_idx],
        "clean_probability": round(float(def_probs[0]), 4),
        "defect_probabilities": {lbl: round(float(p), 4) for lbl, p in zip(defect_labels, def_probs)},
    }


def evaluate_figure(
    image_path: str | Path,
    discipline: str = "multidisciplinary",
    pdf_path: Optional[str | Path] = None,
    weights_path: Path = DEFAULT_WEIGHTS,
    pass_threshold: float = 85.0,
    script_path: Optional[str | Path] = None,
    check_accessibility: bool = True,
) -> Dict[str, Any]:
    """Run unified Critic evaluation (Tier-1 Deterministic/PDF + V5.1 Integrity/Accessibility + Tier-2 Neural Critic)."""
    img_p = Path(image_path)
    det = audit_figure(img_p, discipline=discipline, pdf_path=pdf_path, pass_threshold=pass_threshold)
    neural = score_with_neural_pixel_critic(img_p, discipline=discipline, weights_path=weights_path)
    a11y = audit_image_color_accessibility(img_p, pdf_path=pdf_path) if check_accessibility else None
    integrity = audit_script_integrity(script_path) if script_path else None

    extra_high: List[Dict[str, Any]] = []
    extra_warn: List[Dict[str, Any]] = []
    if a11y and a11y.get("checked"):
        for d in a11y.get("defects", []):
            (extra_high if d["severity"] == "high" else extra_warn).append(d)
    if integrity:
        for d in integrity.get("defects", []):
            (extra_high if d["severity"] == "high" else extra_warn).append(d)

    if neural is not None:
        # Fuse deterministic physical/PDF audit (60%) + trained neural pairwise quality score (40%)
        # When vector PDF is explicitly verified clean (0 collisions, 0 clipped text, 0 DejaVu/tofu, L1 >= 94)
        # and aspect ratio is within standard multi-panel journal bounds [0.65, 2.75], guard against L2 wide-plot
        # aspect_stretched_distortion over-penalization on scattered/2-panel layouts (while keeping Round-1 wide draft sensitive when L1 < 95 or AR >= 2.0 without multi-panel density).
        n_raw = float(neural["neural_overall_score"])
        n_score = n_raw
        l2_floor_applied = False
        ar = float(det.get("features", {}).get("aspect_ratio", 1.4))
        high_cnt = sum(1 for d in det["defects"] if d["severity"] == "high")
        dna_disc = _load_dna().get(discipline, {})
        q75_ar = float(dna_disc.get("q75_aspect_ratio", 1.50))
        max_clean_ar = min(2.75, max(2.08, q75_ar * 1.38))
        if (
            det.get("pdf_checked")
            and high_cnt == 0
            and det["overall_score"] >= 95.0
            and 0.65 <= ar <= max_clean_ar
            and neural.get("predicted_class") == "aspect_stretched_distortion"
            and float(det.get("features", {}).get("laplacian_sharpness", 0.0)) >= 0.004
        ):
            if n_raw < 78.0:
                n_score = 78.0
                l2_floor_applied = True

        neural["neural_overall_score_raw"] = round(n_raw, 1)
        neural["neural_overall_score_effective"] = round(n_score, 1)
        neural["l2_floor_applied"] = l2_floor_applied

        fused = 0.60 * det["overall_score"] + 0.40 * n_score
        if high_cnt > 0 or len(extra_high) > 0:
            fused = min(fused, 74.0)
        final_score = round(fused, 1)
        all_high_zero = (high_cnt == 0 and len(extra_high) == 0)
        verdict = "PASS" if (final_score >= pass_threshold and all_high_zero and n_score >= 75.0) else (
            "WARN" if final_score >= 72.0 and all_high_zero else "FAIL"
        )
    else:
        final_score = min(det["overall_score"], 74.0) if extra_high else det["overall_score"]
        verdict = "FAIL" if extra_high else det["verdict"]

    all_fixes = [d["fix"] for d in det["defects"]] + [d["fix"] for d in extra_high]
    return {
        "image_path": str(img_p),
        "discipline": discipline,
        "final_score": final_score,
        "verdict": verdict,
        "pass_threshold": pass_threshold,
        "deterministic": det,
        "neural_pixel_critic": neural,
        "color_accessibility": a11y,
        "scientific_integrity": integrity,
        "actionable_fixes": all_fixes,
        "advisory_warnings": extra_warn,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Top-Journal Figure Critic Scorer.")
    ap.add_argument("image_path", type=str)
    ap.add_argument("--discipline", type=str, default="multidisciplinary", choices=DISCIPLINES_ORDER)
    ap.add_argument("--pdf", type=str, default=None)
    ap.add_argument("--script", type=str, default=None, help="Optional Python plotting script (.py) for V5.1 static integrity AST checks.")
    ap.add_argument("--no-a11y", action="store_true", help="Disable V5.1 WCAG/grayscale/CVD/rainbow pixel checks.")
    ap.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--pass-threshold", type=float, default=85.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    import sys as _sys
    try:
        res = evaluate_figure(
            args.image_path,
            discipline=args.discipline,
            pdf_path=args.pdf,
            weights_path=Path(args.weights),
            pass_threshold=args.pass_threshold,
            script_path=args.script,
            check_accessibility=not args.no_a11y,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=_sys.stderr)
        raise SystemExit(2)

    if args.json:
        enc = (getattr(_sys.stdout, "encoding", "") or "").lower()
        print(json.dumps(res, indent=2, ensure_ascii=("utf" not in enc), allow_nan=False))
        if res["verdict"] == "FAIL":
            raise SystemExit(1)
        return

    print(f"[{res['verdict']}] Unified Top-Journal Critic Score: {res['final_score']}/100 (threshold {res['pass_threshold']})")
    print(f"  Tier-1 Deterministic+PDF : {res['deterministic']['overall_score']}/100 (PDF checked={res['deterministic']['pdf_checked']})")
    if res["neural_pixel_critic"]:
        nc = res["neural_pixel_critic"]
        floor_note = ""
        if nc.get("l2_floor_applied"):
            floor_note = f" [effective={nc['neural_overall_score_effective']}/100 after clean-PDF AR guard]"
        print(f"  Tier-2 OpenCV Neural Net : {nc['neural_overall_score']}/100{floor_note} | class={nc['predicted_class']} (p_clean={nc['clean_probability']:.3f})")
    else:
        print("  Tier-2 OpenCV Neural Net : (weights not synced yet; using Tier-1 deterministic score)")
    if res.get("color_accessibility") and res["color_accessibility"].get("checked"):
        ac = res["color_accessibility"]
        print(
            f"  V5.1 Accessibility (cal) : WCAG_min={ac['wcag_min_vs_white']} | gray|dL*|={ac['gray_dl_min']} | "
            f"CVD_dE={ac['cvd_de_min']} | rainbow_bins={ac['rainbow_bins_strong']} | high={ac['n_high']} warn={ac['n_warn']}"
        )
    if res.get("scientific_integrity") and res["scientific_integrity"].get("checked"):
        si = res["scientific_integrity"]
        print(f"  V5.1 Static Integrity    : high={si['n_high']} warn={si['n_warn']}")
    if res["actionable_fixes"]:
        print("Actionable fixes for next Executor round:")
        for i, fx in enumerate(res["actionable_fixes"], 1):
            print(f"  {i}. {fx}")
    else:
        print("Zero high-severity defects detected — ready for publication!")
    if res.get("advisory_warnings"):
        print("Advisory warnings (calibrated against 6,133 white-bg top-journal charts):")
        for w in res["advisory_warnings"]:
            print(f"  - [{w['rule']}] {w['message']}")
    if res["verdict"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
