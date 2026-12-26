# Interactive Figure Studio (`studio/`)

A lightweight, **100% offline, zero-PyTorch** browser studio for interactively editing publication figures with **live dual auditing** (`critic/` compliance gate + `aesthetic/` 5-axis & 12-d De-AI meters).

## Launch

```bash
python -m studio.server
```

Opens `http://127.0.0.1:8765/` automatically (pass `--no-browser` or `--port <N>` if desired).

## What It Includes

1. **Interactive Declarative Editing** (no arbitrary `eval`/`exec`): live chart-type switching (`trajectory_focus_grey`, `bar_dot_delta`, `dot_ci_forest`, `grouped_comparison`, `scatter_ols`), 6 colorblind-safe palettes + a `default_mpl_compare` toggle, exact journal column widths (`89 / 120 / 183 mm`), font-size slider, direct-label vs. legend switch, raw-point overlay, spine/grid toggles, and **Grayscale Print Preview**.
2. **Pre-Plot Data Advisor (`workflow/data_advisor.py`)**: upload any CSV/TSV to inspect group sizes, warn on `n < 10` bar-only traps, show recommended vs. rejected chart types, and view a pre-submission stats/disclosure checklist.
3. **Live Dual Meters**: displays `critic/` `PASS/WARN/FAIL` (`0–100`) separately from `aesthetic/` L1 (`0–10`) and 12-d De-AI features (`tab10_hit`, `long_lines`, `gray_wash`, `white_ratio`, `accent_ratio`, `med_sat`).
4. **Persistent Taste Memory (`aesthetic/taste_memory.py`)**: one-click **Approve** / **Reject + tags** updates `~/.topjournal/LIVING_STYLE_GUIDE.md` outside the git repository.
5. **Camera-Ready Exports**: `300 DPI PNG`, `Type-42 Vector PDF`, editable `SVG`, and a standalone reproducible `.py` script.
