"""Independent Aesthetic & Composition Scoring Module (V6).

Strictly isolated from ``critic/`` compliance gates:
- Zero shared weights, labels, or training data with V5 Clean Critic.
- Pure CPU (numpy + Pillow + OpenCV), zero PyTorch required.
- Never modifies ``critic/score_figure.py`` exit codes or PASS/FAIL decisions.
"""

from .composition_scorer import (
    DEFAULT_WEIGHTS,
    score_aesthetic_array,
    score_aesthetic_image,
)

__all__ = [
    "DEFAULT_WEIGHTS",
    "score_aesthetic_array",
    "score_aesthetic_image",
]
