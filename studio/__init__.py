"""Zero-dependency Local Interactive Figure Studio (V6.2).

Launch with:
    python -m studio.server
"""

from .renderer import PALETTES, CHART_TYPES, demo_payload, render_spec

__all__ = ["PALETTES", "CHART_TYPES", "demo_payload", "render_spec"]
