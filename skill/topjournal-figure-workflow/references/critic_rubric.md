# Adversarial Figure Critic Rubric (Self-Contained Review Gate)

Every generated scientific figure MUST pass **Tier 1 (Deterministic Programmatic & Vector PDF Audit)**, **Tier 2 (Local CPU 48-dim Pixel Neural Critic, zero PyTorch required)**, and an **optional Vision Review pass** across up to 5 review-fix rounds. Never deliver the first draft without running the loop.

---

## Tier 1 · Deterministic & Vector PDF Audit (Hard Pass/Fail)

1. **Resolution & Output Format**:
   - Raster output >= 300 DPI; horizontal figures >= 1600 px wide (single-column >= 1000 px, double-column >= 2100 px).
   - Editable vector PDF (`pdf.fonttype = 42`) generated alongside PNG whenever submitted to a journal.
2. **Typography Embedding, Glyphs & Legibility**:
   - No fallback to default `DejaVu Sans` when a journal face (`Arial`/`Helvetica`/`Liberation Sans` or `Times New Roman`/`Tinos`) is specified.
   - Zero unmapped/tofu glyphs in embedded PDF fonts (auto-promote glyph-complete CJK font when needed; convert Unicode super/subscripts cleanly to `stixsans` mathtext).
   - Minimum rendered font size >= 6.0 pt (body labels 7–9 pt, panel letters 9–11 pt bold).
   - True Unicode minus (`−`, U+2212) rather than ASCII hyphen (`-`) on negative axes.
3. **Exact 2D Vector Collisions & Box/Bar Border Overflow**:
   - Zero 2D oriented-bounding-box (OBB) text-to-text collisions (handles rotated multi-line tick labels cleanly without false positives).
   - Zero text lines overflowing closed filled-and-stroked node boxes or narrow pastel bars (`box_text_overflow_count == 0`).
   - Zero vector text extending past the PDF page MediaBox (`page_edge_clipped_count == 0`).
4. **Data Integrity & Provenance**:
   - Every plotted number, sample size (`n`), error bar definition (SD vs SEM vs 95% CI), and statistical test matches the real data file. Zero fabricated points; clearly label synthetic demo data in examples.
5. **Canvas, Contrast & Geometry**:
   - Pure flat `#FFFFFF` canvas, restrained saturation, crisp dark-ink contrast evaluated at full resolution (`ink_p05_full`) so thin dark strokes over large pastel fills are never blurred into false low-contrast warnings.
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

### Round 3 — Top-Journal Exemplar Alignment & Optional Vision Review
- Compare side-by-side against the retrieved top-K real CC-BY exemplars from `registry/figures_metadata.parquet` for the target discipline (and, if a vision-capable model is available in your environment, run one additional qualitative visual review pass; otherwise skip it cleanly):
  - Does information density match the top-journal standard (no sparse 3-bar toy charts)?
  - Is the palette colorblind-safe (Okabe–Ito / muted Nature-family / perceptually uniform sequential `Blues`/`viridis`/`cividis` — never rainbow/`jet`)?
  - Could a better chart encoding (e.g., raincloud/strip+box instead of plain bar, small multiples instead of spaghetti lines, marginal histograms on scatter) communicate the finding more faithfully?

### Stopping Rule
- Exit loop only when a full pass finds **zero** Tier-1 or Tier-2 defects.
- Maximum 5 rounds; if unresolved after Round 5, report the exact remaining defect instead of force-delivering.
