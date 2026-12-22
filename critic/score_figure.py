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

from .deterministic_audit import audit_figure
from .pixel_features import DISCIPLINES_ORDER, extract_pixel_48d, discipline_onehot

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "critic" / "weights" / "topjournal_pixel_critic_v1.pt"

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


def score_with_neural_pixel_critic(
    image_path: Path,
    discipline: str,
    weights_path: Path = DEFAULT_WEIGHTS,
) -> Optional[Dict[str, Any]]:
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
) -> Dict[str, Any]:
    """Run unified Critic evaluation (Tier-1 Deterministic/PDF + Tier-2 Trained OpenCV Pixel Neural Critic)."""
    img_p = Path(image_path)
    det = audit_figure(img_p, discipline=discipline, pdf_path=pdf_path, pass_threshold=pass_threshold)
    neural = score_with_neural_pixel_critic(img_p, discipline=discipline, weights_path=weights_path)

    if neural is not None:
        # Fuse deterministic physical/PDF audit (60%) + trained neural pairwise quality score (40%)
        # Hard deterministic high-severity defects still cap the score to prevent false passes!
        fused = 0.60 * det["overall_score"] + 0.40 * neural["neural_overall_score"]
        high_cnt = sum(1 for d in det["defects"] if d["severity"] == "high")
        if high_cnt > 0:
            fused = min(fused, 74.0)
        final_score = round(fused, 1)
        verdict = "PASS" if (final_score >= pass_threshold and high_cnt == 0 and neural["neural_overall_score"] >= 75.0) else (
            "WARN" if final_score >= 72.0 and high_cnt == 0 else "FAIL"
        )
    else:
        final_score = det["overall_score"]
        verdict = det["verdict"]

    return {
        "image_path": str(img_p),
        "discipline": discipline,
        "final_score": final_score,
        "verdict": verdict,
        "pass_threshold": pass_threshold,
        "deterministic": det,
        "neural_pixel_critic": neural,
        "actionable_fixes": [d["fix"] for d in det["defects"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Top-Journal Figure Critic Scorer.")
    ap.add_argument("image_path", type=str)
    ap.add_argument("--discipline", type=str, default="multidisciplinary", choices=DISCIPLINES_ORDER)
    ap.add_argument("--pdf", type=str, default=None)
    ap.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--pass-threshold", type=float, default=85.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res = evaluate_figure(
        args.image_path,
        discipline=args.discipline,
        pdf_path=args.pdf,
        weights_path=Path(args.weights),
        pass_threshold=args.pass_threshold,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    print(f"[{res['verdict']}] Unified Top-Journal Critic Score: {res['final_score']}/100 (threshold {res['pass_threshold']})")
    print(f"  Tier-1 Deterministic+PDF : {res['deterministic']['overall_score']}/100 (PDF checked={res['deterministic']['pdf_checked']})")
    if res["neural_pixel_critic"]:
        nc = res["neural_pixel_critic"]
        print(f"  Tier-2 OpenCV Neural Net : {nc['neural_overall_score']}/100 | class={nc['predicted_class']} (p_clean={nc['clean_probability']:.3f})")
    else:
        print("  Tier-2 OpenCV Neural Net : (weights not synced yet; using Tier-1 deterministic score)")
    if res["actionable_fixes"]:
        print("Actionable fixes for next Executor round:")
        for i, fx in enumerate(res["actionable_fixes"], 1):
            print(f"  {i}. {fx}")
    else:
        print("Zero defects detected — ready for publication!")


if __name__ == "__main__":
    main()
