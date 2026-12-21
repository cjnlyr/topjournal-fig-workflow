# Adversarial Figure Critic Rubric (Modex-Style Review Gate)

Every generated scientific figure MUST pass both **Tier 1 (Deterministic Programmatic Audit)** and **Tier 2 (Visual Critic Inspection)** across up to 5 review-fix rounds. Never deliver the first draft without running the loop.

---

## Tier 1 · Deterministic Audit (Hard Pass/Fail)

1. **Resolution & Output Format**:
   - Raster output >= 300 DPI; horizontal figures >= 1600 px wide (single-column >= 1000 px, double-column >= 2100 px).
   - Vector PDF/SVG generated alongside PNG whenever submitted to a journal.
2. **Typography Embedding & Legibility**:
   - No fallback to default `DejaVu Sans` when journal face (`Arial/Helvetica` or `Times New Roman/Tinos`) is specified.
   - Minimum rendered font size >= 6.0 pt (body labels 7–9 pt, panel letters 9–11 pt bold).
   - True Unicode minus (`−`, U+2212) rather than ASCII hyphen (`-`) on negative axes.
3. **Data Integrity & Provenance**:
   - Every plotted number, sample size (`n`), error bar definition (SD vs SEM vs 95% CI), and statistical test matches the user's real data file. Zero fabricated or interpolated points unless explicitly labeled as model fit.
4. **Canvas & Geometry**:
   - Flowcharts / architecture / mind-map diagrams enforce `ax.set_aspect("equal")` with physically matched `figsize_w / x_span == figsize_h / y_span` so rounded corners remain true quarter-circles (`pad=0.0, rounding_size=0.055~0.075`).

---

## Tier 2 · Visual Critic Inspection (Round-by-Round Angle Shift)

### Round 1 — Correctness & Scientific Integrity
- Do axis labels include exact physical/statistical units (e.g., `Temperature (°C)`, `mAP@50 (%)`)?
- Are error bars, shaded confidence bands, significance markers (`*`, `p`-values), and reference baselines (`y = 0`, `y = x`) unambiguously defined in the legend or caption?
- Are all multi-panel labels `(a)`, `(b)`, `(c)` aligned at consistent inch offsets and matching the caption order?

### Round 2 — Visual Clarity & Anti-Clutter
- Pure flat white (`#FFFFFF`) background unless the exemplar discipline genuinely uses dark-field microscopy/astronomy imaging.
- Zero overlapping tick labels, zero clipped annotations, zero legend collisions with data points, zero redundant borders (top/right spines removed on statistical plots).
- Zero decorative AI artifacts: no neon gradients, no drop-shadow KPI cards, no cartoon fills, no unrequested colored outlines on schematic boxes (uniform charcoal `#232B33` borders, `0.95–1.25 pt`, flat semantic pastel fills).

### Round 3 — Top-Journal Exemplar Alignment & Accessibility
- Compare side-by-side against the retrieved top-K real CC-BY exemplars from `registry/figures_metadata.parquet` for the target discipline:
  - Does information density match the top-journal standard (no sparse 3-bar toy charts)?
  - Is the palette colorblind-safe (Okabe–Ito / muted Nature-family / perceptually uniform sequential `Blues`/`viridis`/`cividis` — never rainbow/`jet`)?
  - Could a better chart encoding (e.g., raincloud/strip+box instead of plain bar, small multiples instead of spaghetti lines, marginal histograms on scatter) communicate the finding more faithfully?

### Stopping Rule
- Exit loop only when a full pass finds **zero** Tier-1 or Tier-2 defects.
- Maximum 5 rounds; if unresolved after Round 5, report the exact remaining defect instead of force-delivering.
