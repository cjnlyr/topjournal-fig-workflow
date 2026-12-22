"""Build a zero-dependency, offline-first interactive HTML Explorer for `corpus_library/`.

Outputs:
  - corpus_library/index.html        (editorial pure-English UI; zero external CDNs; works via file:// & GitHub Pages)
  - corpus_library/explorer_data.js  (compact window.TOPJOURNAL_EXPLORER_DATA bundle to avoid file:// CORS errors)

Run:
  python -m corpus_library.build_explorer
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT / "corpus_library"
CATALOG_PATH = LIB_DIR / "catalog_index.json"
TPL_REG_PATH = LIB_DIR / "template_registry.json"
STATS_PATH = ROOT / "registry" / "dataset_stats.json"


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Top-Journal Figure Library Explorer</title>
  <style>
    :root {
      --bg: #FFFFFF;
      --surface: #F7F9FB;
      --surface-alt: #F1F4F8;
      --ink: #1B222A;
      --ink-muted: #55616E;
      --border: #232B33;
      --border-soft: #CFD7DF;
      --sky: #C6E0F5;
      --mint: #C8EAD3;
      --amber: #FBD9A5;
      --lav: #DDD4F0;
      --coral: #F9CFCB;
      --slate: #E1E6EC;
      --accent: #0072B2;
      --accent-green: #009E73;
      --accent-orange: #D55E00;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 13px; line-height: 1.45; }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }
    code, pre, .mono { font-family: var(--mono); }

    .wrap { max-width: 1460px; margin: 0 auto; padding: 18px 22px 110px; }

    /* Header */
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 14px; border-bottom: 1.5px solid var(--border); padding-bottom: 14px; margin-bottom: 16px; }
    .title-block h1 { margin: 0 0 4px; font-size: 21px; font-weight: 700; letter-spacing: -0.02em; color: var(--ink); }
    .title-block p { margin: 0; color: var(--ink-muted); font-size: 12.5px; }
    .stat-strip { display: flex; flex-wrap: wrap; gap: 8px; }
    .stat-pill { border: 1px solid var(--border); border-radius: 5px; padding: 5px 10px; background: var(--bg); display: flex; flex-direction: column; min-width: 90px; }
    .stat-pill .val { font-family: var(--mono); font-size: 14px; font-weight: 700; line-height: 1.15; }
    .stat-pill .lbl { font-size: 10.5px; color: var(--ink-muted); text-transform: uppercase; letter-spacing: 0.03em; }

    /* Indexing Pipeline Diagram */
    .pipeline-card { border: 1px solid var(--border); border-radius: 6px; padding: 12px 14px; background: var(--bg); margin-bottom: 16px; }
    .section-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
    .section-head h2 { margin: 0; font-size: 12.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink); }
    .section-head .hint { font-size: 11.5px; color: var(--ink-muted); }
    .pipeline { display: grid; grid-template-columns: repeat(7, minmax(112px, 1fr)); gap: 16px; align-items: stretch; overflow-x: auto; padding-bottom: 2px; }
    .p-node { position: relative; border: 1px solid var(--border); border-radius: 5px; padding: 8px 9px; display: flex; flex-direction: column; justify-content: space-between; min-height: 76px; }
    .p-node .step { font-family: var(--mono); font-size: 10px; font-weight: 700; color: var(--ink-muted); }
    .p-node .name { font-size: 11.5px; font-weight: 700; margin: 2px 0; color: var(--ink); }
    .p-node .metric { font-family: var(--mono); font-size: 10.5px; color: var(--ink); }
    .p-node .sub { font-size: 10px; color: var(--ink-muted); }
    .p-node::after { content: "\2192"; position: absolute; right: -13px; top: 50%; transform: translateY(-50%); font-size: 12px; font-weight: 700; color: var(--border); line-height: 1; z-index: 2; }
    .p-node:last-child::after { content: ""; display: none; }
    .bg-sky { background: var(--sky); } .bg-mint { background: var(--mint); } .bg-amber { background: var(--amber); }
    .bg-lav { background: var(--lav); } .bg-coral { background: var(--coral); } .bg-slate { background: var(--slate); } .bg-white { background: #FFFFFF; }

    /* Provenance Legend Strip */
    .prov-strip { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; margin-top: 9px; padding-top: 8px; border-top: 1px solid var(--border-soft); font-size: 11.5px; color: var(--ink-muted); }
    .prov-dot { display: inline-block; width: 10px; height: 10px; border: 1px solid var(--border); border-radius: 2px; margin-right: 5px; vertical-align: -1px; }

    /* Gallery preview strip */
    .gallery-strip { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-bottom: 16px; }
    .gal-card { border: 1px solid var(--border); border-radius: 6px; overflow: hidden; background: var(--bg); cursor: pointer; display: flex; align-items: center; gap: 12px; padding: 8px 10px; transition: background 0.12s; }
    .gal-card:hover { background: var(--surface); }
    .gal-card img { width: 128px; height: 74px; object-fit: cover; border: 1px solid var(--border-soft); border-radius: 3px; flex-shrink: 0; background: #fff; }
    .gal-card .g-title { font-weight: 700; font-size: 12px; margin-bottom: 2px; }
    .gal-card .g-sub { font-size: 11px; color: var(--ink-muted); }

    /* Filter Panel */
    .controls { border: 1px solid var(--border); border-radius: 6px; padding: 12px 14px; background: var(--surface); margin-bottom: 14px; }
    .filter-grid { display: grid; grid-template-columns: 2fr 1.2fr 1.2fr 1.1fr 0.9fr; gap: 9px; margin-bottom: 10px; }
    .field label { display: block; font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-muted); margin-bottom: 3px; }
    .field input[type="text"], .field input[type="search"], .field select {
      width: 100%; border: 1px solid var(--border); border-radius: 4px; padding: 6px 8px; background: var(--bg); color: var(--ink); font-size: 12px; font-family: var(--sans);
    }
    .field input:focus, .field select:focus { outline: 2px solid var(--accent); outline-offset: -1px; }

    .chip-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 9px; }
    .chip-row-lbl { font-size: 10.5px; font-weight: 700; text-transform: uppercase; color: var(--ink-muted); margin-right: 4px; }
    .chip { border: 1px solid var(--border); background: var(--bg); color: var(--ink); border-radius: 4px; padding: 3px 8px; font-size: 11.5px; cursor: pointer; display: inline-flex; align-items: center; gap: 5px; user-select: none; }
    .chip:hover { background: var(--slate); }
    .chip.active { background: var(--border); color: #FFFFFF; }
    .chip .cnt { font-family: var(--mono); font-size: 10px; opacity: 0.78; }

    .filter-subrow { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between; padding-top: 8px; border-top: 1px solid var(--border-soft); }
    .toggle-group { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; font-size: 12px; }
    .toggle-group label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; font-weight: 500; }
    .range-wrap { display: inline-flex; align-items: center; gap: 6px; font-size: 11.5px; }
    .range-wrap input[type="range"] { width: 95px; accent-color: var(--accent); }

    .btn { border: 1px solid var(--border); background: var(--bg); color: var(--ink); border-radius: 4px; padding: 5px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer; }
    .btn:hover { background: var(--slate); }
    .btn-primary { background: var(--border); color: #FFFFFF; }
    .btn-primary:hover { background: #36414C; }
    .btn-accent { background: var(--accent); color: #FFFFFF; border-color: var(--accent); }
    .btn-accent:hover { background: #005C91; }

    /* Live CLI Box + Distribution Charts */
    .mid-grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 12px; margin-bottom: 14px; }
    .box { border: 1px solid var(--border); border-radius: 6px; padding: 11px 13px; background: var(--bg); }
    .cli-pre { margin: 6px 0 0; padding: 9px 10px; border: 1px solid var(--border-soft); border-radius: 4px; background: var(--surface); font-family: var(--mono); font-size: 11.5px; overflow-x: auto; white-space: pre-wrap; word-break: break-all; color: var(--ink); }
    .dist-list { display: flex; flex-direction: column; gap: 5px; margin-top: 6px; }
    .dist-item { display: grid; grid-template-columns: minmax(140px, 1.3fr) 2fr 44px; gap: 8px; align-items: center; font-size: 11px; cursor: pointer; }
    .dist-item:hover .d-name { color: var(--accent); text-decoration: underline; }
    .d-name { font-family: var(--mono); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .d-bar-bg { height: 10px; background: var(--surface-alt); border: 1px solid var(--border-soft); border-radius: 2px; overflow: hidden; }
    .d-bar { height: 100%; background: var(--sky); border-right: 1px solid var(--border); }
    .d-cnt { font-family: var(--mono); text-align: right; color: var(--ink-muted); }

    /* Toolbar above results */
    .results-bar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }
    .results-count { font-size: 12.5px; font-weight: 600; }
    .results-actions { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }

    /* Card Grid */
    .card-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 11px; }
    .fig-card { border: 1px solid var(--border); border-radius: 6px; padding: 10px 11px; background: var(--bg); display: flex; flex-direction: column; gap: 7px; transition: border-color 0.1s, background 0.1s; }
    .fig-card.selected { background: #F0F7FC; border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
    .fc-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
    .fc-check { display: flex; align-items: flex-start; gap: 6px; min-width: 0; }
    .fc-check input { margin-top: 2px; accent-color: var(--accent); cursor: pointer; }
    .fc-id { font-family: var(--mono); font-size: 11px; font-weight: 600; word-break: break-all; line-height: 1.25; }
    .star-badge { display: inline-block; font-size: 10px; font-weight: 700; padding: 1px 5px; border: 1px solid var(--border); border-radius: 3px; background: var(--amber); color: var(--ink); flex-shrink: 0; }
    .fc-tags { display: flex; flex-wrap: wrap; gap: 5px; }
    .tag { font-size: 10.5px; padding: 1px 6px; border: 1px solid var(--border); border-radius: 3px; cursor: pointer; white-space: nowrap; }
    .tag-src-seed { background: var(--mint); }
    .tag-src-proto { background: var(--lav); }
    .tag-tpl { background: var(--slate); font-family: var(--mono); font-size: 10px; }
    .fc-meta { display: flex; flex-wrap: wrap; gap: 3px 9px; font-size: 10.8px; color: var(--ink-muted); }
    .fc-meta b { color: var(--ink); font-weight: 600; }
    .fc-cap { font-size: 11px; color: var(--ink-muted); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; min-height: 30px; }
    .fc-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; border-top: 1px solid var(--border-soft); padding-top: 6px; margin-top: auto; }
    .fc-foot-right { display: inline-flex; align-items: center; gap: 6px; }
    .btn-mini { border: 1px solid var(--border); background: var(--bg); color: var(--ink); border-radius: 3px; padding: 1px 6px; font-size: 10px; font-family: var(--mono); cursor: pointer; }
    .btn-mini:hover { background: var(--sky); }
    .swatches { display: flex; align-items: center; gap: 3px; }
    .swatch { width: 13px; height: 13px; border: 1px solid var(--border); border-radius: 2px; display: inline-block; }

    /* Table View */
    .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
    th, td { padding: 6px 8px; border-bottom: 1px solid var(--border-soft); text-align: left; vertical-align: middle; }
    th { background: var(--surface); border-bottom: 1px solid var(--border); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.03em; position: sticky; top: 0; }
    tr.selected td { background: #F0F7FC; }
    tr:hover td { background: var(--surface); }

    /* Pagination */
    .pager { display: flex; justify-content: center; align-items: center; gap: 8px; margin-top: 16px; flex-wrap: wrap; }
    .pager span { font-family: var(--mono); font-size: 11.5px; color: var(--ink-muted); }

    /* Sticky Selection Cart */
    .cart-bar { position: fixed; bottom: 0; left: 0; right: 0; background: #FFFFFF; border-top: 1.5px solid var(--border); box-shadow: 0 -4px 16px rgba(27,34,42,0.08); padding: 10px 22px; z-index: 50; display: none; }
    .cart-bar.open { display: block; }
    .cart-inner { max-width: 1460px; margin: 0 auto; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; }
    .cart-info { font-size: 12.5px; font-weight: 600; }
    .cart-btns { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }

    /* Modal Lightbox */
    .modal-bg { position: fixed; inset: 0; background: rgba(27,34,42,0.72); z-index: 100; display: none; align-items: center; justify-content: center; padding: 20px; }
    .modal-bg.open { display: flex; }
    .modal-card { background: #FFFFFF; border: 1.5px solid var(--border); border-radius: 6px; max-width: 1220px; width: 100%; max-height: 92vh; overflow: auto; padding: 14px; }
    .modal-card img { width: 100%; height: auto; display: block; border: 1px solid var(--border-soft); }

    .toast { position: fixed; top: 16px; right: 16px; background: var(--border); color: #FFFFFF; padding: 8px 14px; border-radius: 5px; font-size: 12px; font-weight: 600; z-index: 120; display: none; }
    .toast.open { display: block; }

    @media (max-width: 1120px) {
      .pipeline { grid-template-columns: repeat(4, minmax(130px, 1fr)); }
      .p-node::after { display: none; }
      .filter-grid { grid-template-columns: repeat(2, 1fr); }
      .mid-grid { grid-template-columns: 1fr; }
      .card-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .gallery-strip { grid-template-columns: 1fr; }
    }
    @media (max-width: 680px) {
      .card-grid { grid-template-columns: 1fr; }
      .filter-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-block">
      <h1>Top-Journal Figure Library Explorer</h1>
      <p id="subtitle">Loading corpus index...</p>
      <p style="margin-top:3px;font-size:11.5px;">
        <a href="README.md">Markdown Index</a> &middot;
        <a href="../README.md">Repository README</a> &middot;
        <a href="template_registry.json">template_registry.json</a>
      </p>
    </div>
    <div class="stat-strip" id="statStrip"></div>
  </header>

  <!-- Visual Indexing Process -->
  <section class="pipeline-card">
    <div class="section-head">
      <h2>How Every Figure Is Indexed &amp; Mapped to Templates</h2>
      <span class="hint">Transparent provenance: zero closed-access figures, zero Git-LFS bloat, on-demand Release pulls.</span>
    </div>
    <div class="pipeline" id="pipelineNodes"></div>
    <div class="prov-strip" id="provStrip"></div>
  </section>

  <!-- Visual Galleries -->
  <section class="gallery-strip">
    <div class="gal-card" data-img="../docs/samples/invented_styles_gallery.jpg" data-title="6 Core Composite Styles (templates/topjournal_styles.py)">
      <img src="../docs/samples/invented_styles_gallery.jpg" alt="6 Core Styles Gallery" loading="lazy" />
      <div>
        <div class="g-title">6 Core Composite Templates</div>
        <div class="g-sub">Raincloud+Delta, Pareto+Lollipop, Polar DNA Ring, Split-Triangle Matrix, 1:1 Stage Architecture, Forest+Waterfall. Click to zoom.</div>
      </div>
    </div>
    <div class="gal-card" data-img="../docs/samples/v4_extended_templates_gallery.jpg" data-title="12 Extended V4.0 Domain Templates (templates/extended_templates.py)">
      <img src="../docs/samples/v4_extended_templates_gallery.jpg" alt="12 Extended V4 Templates Gallery" loading="lazy" />
      <div>
        <div class="g-title">12 V4.0 Domain Templates (18 Total)</div>
        <div class="g-sub">Kaplan-Meier, Clustered Heatmap, Volcano, UMAP, DID Event Study, ROC/PR/Calib, Sankey, Ternary, Ridgeline, Time-Series Zoom, Dumbbell, XPS Deconv. Click to zoom.</div>
      </div>
    </div>
  </section>

  <!-- Faceted Filters -->
  <section class="controls">
    <div class="filter-grid">
      <div class="field">
        <label for="fSearch">Search ID / Caption / Journal / DOI</label>
        <input id="fSearch" type="search" placeholder="e.g. kaplan, sankey, volcano, nature communications, 10.1038/..." />
      </div>
      <div class="field">
        <label for="fTemplate">Built-In Python Template</label>
        <select id="fTemplate"><option value="">All templates</option></select>
      </div>
      <div class="field">
        <label for="fFine">Fine-Grained Archetype</label>
        <select id="fFine"><option value="">All fine archetypes</option></select>
      </div>
      <div class="field">
        <label for="fCoarse">Coarse SigLIP Class</label>
        <select id="fCoarse"><option value="">All coarse classes</option></select>
      </div>
      <div class="field">
        <label for="fSort">Sort Order</label>
        <select id="fSort">
          <option value="canon_conf">Centroids first, Conf &darr;</option>
          <option value="conf_desc">Confidence &darr;</option>
          <option value="year_desc">Newest year &darr;</option>
          <option value="wb_desc">White canvas % &darr;</option>
          <option value="ar_asc">Aspect ratio (portrait &rarr; wide)</option>
          <option value="ar_desc">Aspect ratio (wide &rarr; portrait)</option>
        </select>
      </div>
    </div>

    <div class="chip-row" id="discChips">
      <span class="chip-row-lbl">Discipline:</span>
    </div>

    <div class="filter-subrow">
      <div class="toggle-group">
        <label><input type="checkbox" id="fFineCanon" /> Fine Centroids &#9733; only</label>
        <label><input type="checkbox" id="fCoarseCanon" /> Coarse Centroids only</label>
        <label>Source:
          <select id="fSource" style="width:auto;padding:3px 6px;border:1px solid var(--border);border-radius:4px;font-size:11.5px;">
            <option value="">All</option>
            <option value="seed_caption_siglip">Caption + SigLIP seed</option>
            <option value="siglip_prototype">SigLIP visual prototype</option>
          </select>
        </label>
        <label>AR:
          <select id="fAR" style="width:auto;padding:3px 6px;border:1px solid var(--border);border-radius:4px;font-size:11.5px;">
            <option value="">Any</option>
            <option value="portrait">Portrait (&lt; 0.95)</option>
            <option value="square">Square (0.95–1.25)</option>
            <option value="wide">Wide (1.25–1.75)</option>
            <option value="ultra">Ultra-wide (&ge; 1.75)</option>
          </select>
        </label>
        <span class="range-wrap">
          <label for="fWB">Min White BG:</label>
          <input type="range" id="fWB" min="0" max="90" step="5" value="0" />
          <span class="mono" id="fWBVal">0%</span>
        </span>
        <span class="range-wrap">
          <label for="fLimit">CLI Limit:</label>
          <input type="text" id="fLimit" value="25" style="width:48px;padding:3px 5px;border:1px solid var(--border);border-radius:4px;font-family:var(--mono);font-size:11.5px;" />
        </span>
      </div>
      <div style="display:flex;gap:7px;">
        <button class="btn" id="btnReset">Reset Filters</button>
      </div>
    </div>
  </section>

  <!-- Live Pull Command + Live Distribution -->
  <section class="mid-grid">
    <div class="box">
      <div class="section-head" style="margin-bottom:4px;">
        <h2>Live On-Demand Pull Command (Current Filter)</h2>
        <div style="display:flex;gap:6px;">
          <button class="btn" id="btnDryRunToggle">Mode: Fetch</button>
          <button class="btn btn-accent" id="btnCopyFilterCli">Copy Command</button>
        </div>
      </div>
      <div class="hint" id="shardHint" style="font-size:11px;color:var(--ink-muted);"></div>
      <pre class="cli-pre" id="filterCli"></pre>
    </div>
    <div class="box">
      <div class="section-head" style="margin-bottom:2px;">
        <h2>Top Matching Fine Archetypes (Click to Filter)</h2>
        <span class="hint" id="distHint"></span>
      </div>
      <div class="dist-list" id="distList"></div>
    </div>
  </section>

  <!-- Results Header -->
  <div class="results-bar">
    <div class="results-count" id="resultsCount">0 matching figures</div>
    <div class="results-actions">
      <button class="btn" id="btnSelectPage">Select Page</button>
      <button class="btn" id="btnClearSel">Clear Selection</button>
      <label style="font-size:11.5px;">Per page:
        <select id="fPerPage" style="border:1px solid var(--border);border-radius:4px;padding:3px 6px;font-size:11.5px;">
          <option value="24">24</option>
          <option value="48" selected>48</option>
          <option value="96">96</option>
        </select>
      </label>
      <button class="btn btn-primary" id="btnViewToggle">View: Cards</button>
    </div>
  </div>

  <div id="resultsHost"></div>
  <div class="pager" id="pager"></div>
</div>

<!-- Sticky Selection Cart -->
<div class="cart-bar" id="cartBar">
  <div class="cart-inner">
    <div class="cart-info" id="cartInfo">0 figures selected</div>
    <div class="cart-btns">
      <button class="btn btn-accent" id="btnCopySelectedCli">Copy Exact Pull Command</button>
      <button class="btn" id="btnDlIds">Download selected_ids.txt</button>
      <button class="btn" id="btnDlJson">Export JSON</button>
      <button class="btn" id="btnDlCsv">Export CSV</button>
      <button class="btn" id="btnCartClear">Clear</button>
    </div>
  </div>
</div>

<!-- Lightbox -->
<div class="modal-bg" id="modalBg">
  <div class="modal-card">
    <div class="section-head">
      <h2 id="modalTitle">Preview</h2>
      <button class="btn" id="modalClose">Close</button>
    </div>
    <img id="modalImg" src="" alt="Gallery preview" />
  </div>
</div>

<div class="toast" id="toast">Copied!</div>

<script src="explorer_data.js"></script>
<script>
(function() {
  const DATA = window.TOPJOURNAL_EXPLORER_DATA;
  if (!DATA || !Array.isArray(DATA.figures)) {
    document.getElementById("subtitle").textContent = "Missing explorer_data.js. Run: python -m corpus_library.build_explorer";
    return;
  }

  const DISC_FILL = {
    multidisciplinary: "var(--sky)",
    life_medicine: "var(--mint)",
    ai_cs: "var(--lav)",
    physics_astronomy: "var(--amber)",
    chemistry_materials: "var(--coral)",
    earth_climate: "#D2ECE7",
    engineering_agriculture: "#E6EBD2",
    econ_social: "var(--slate)",
  };

  const state = {
    search: "",
    discipline: "",
    template: "",
    fine: "",
    coarse: "",
    sort: "canon_conf",
    fineCanon: false,
    coarseCanon: false,
    source: "",
    ar: "",
    wbMin: 0,
    limit: "25",
    dryRun: false,
    view: "cards",
    page: 1,
    perPage: 48,
    selected: new Set(),
  };

  const byId = new Map(DATA.figures.map(r => [r.id, r]));

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.classList.add("open");
    clearTimeout(showToast._tid);
    showToast._tid = setTimeout(() => t.classList.remove("open"), 1900);
  }

  function copyText(txt, okMsg) {
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(txt).then(() => showToast(okMsg)).catch(() => fallbackCopy(txt, okMsg));
    } else {
      fallbackCopy(txt, okMsg);
    }
  }
  function fallbackCopy(txt, okMsg) {
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); showToast(okMsg); } catch (e) { showToast("Copy manually from box"); }
    document.body.removeChild(ta);
  }

  function downloadFile(name, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // Render Header Stats & Indexing Pipeline
  const m = DATA.meta;
  document.getElementById("subtitle").textContent =
    `${m.version} · Release ${m.release_tag} · 100% Verified CC-BY / CC0 · Zero-Build Offline Explorer`;

  const statItems = [
    { val: m.total_figures.toLocaleString(), lbl: "Verified Figs" },
    { val: String(m.n_disciplines), lbl: "Disciplines" },
    { val: String(m.n_journals), lbl: "Journals" },
    { val: String(m.n_fine_archetypes), lbl: "Fine Types" },
    { val: String(m.n_fine_canonical), lbl: "Fine Centroids" },
    { val: String(m.n_builtin_templates), lbl: "Py Templates" },
  ];
  document.getElementById("statStrip").innerHTML = statItems.map(s =>
    `<div class="stat-pill"><span class="val">${esc(s.val)}</span><span class="lbl">${esc(s.lbl)}</span></div>`
  ).join("");

  const seedPct = ((m.n_seed_caption / m.total_figures) * 100).toFixed(1);
  const protoPct = ((m.n_siglip_proto / m.total_figures) * 100).toFixed(1);
  const pNodes = [
    { step: "STEP 1", cls: "bg-slate", name: "OA Discovery", metric: `${m.n_journals} journals`, sub: `${m.n_dois.toLocaleString()} unique DOIs` },
    { step: "STEP 2", cls: "bg-mint", name: "License Guard", metric: "100% CC-BY/CC0", sub: "Article + caption check" },
    { step: "STEP 3", cls: "bg-white", name: "QC & Dedup", metric: "dHash-64 <= 4", sub: "0 exact duplicates" },
    { step: "STEP 4", cls: "bg-sky", name: "SigLIP-SO400M", metric: "1,152-d Embed", sub: `${m.n_coarse_archetypes} coarse classes` },
    { step: "STEP 5", cls: "bg-lav", name: "Fine Indexing", metric: `${m.n_fine_archetypes} archetypes`, sub: `${m.n_seed_caption} seed / ${m.n_siglip_proto} proto` },
    { step: "STEP 6", cls: "bg-amber", name: "Centroids", metric: `${m.n_fine_canonical} ★ exemplars`, sub: `${m.n_coarse_canonical} coarse retained` },
    { step: "STEP 7", cls: "bg-coral", name: "Template Map", metric: `${m.n_builtin_templates} Py builders`, sub: `Pull from ${m.release_tag}` },
  ];
  document.getElementById("pipelineNodes").innerHTML = pNodes.map(n =>
    `<div class="p-node ${n.cls}">
       <div class="step">${esc(n.step)}</div>
       <div class="name">${esc(n.name)}</div>
       <div class="metric">${esc(n.metric)}</div>
       <div class="sub">${esc(n.sub)}</div>
     </div>`
  ).join("");

  document.getElementById("provStrip").innerHTML =
    `<span><span class="prov-dot" style="background:var(--mint)"></span><b>seed_caption_siglip</b>: ${m.n_seed_caption.toLocaleString()} figs (${seedPct}%) — matched by both caption/title regex and SigLIP prior</span>` +
    `<span><span class="prov-dot" style="background:var(--lav)"></span><b>siglip_prototype</b>: ${m.n_siglip_proto.toLocaleString()} figs (${protoPct}%) — decomposed via cosine similarity in 1,152-d visual space</span>` +
    `<span><span class="prov-dot" style="background:var(--amber)"></span><b>&#9733; Fine Centroid</b>: closest visual prototype per (discipline &times; fine archetype)</span>`;

  // Populate filter selects
  const tplCounts = new Map();
  const fineCounts = new Map();
  const coarseCounts = new Map();
  const discCounts = new Map();
  for (const r of DATA.figures) {
    tplCounts.set(r.tpl, (tplCounts.get(r.tpl) || 0) + 1);
    fineCounts.set(r.fa, (fineCounts.get(r.fa) || 0) + 1);
    coarseCounts.set(r.ct, (coarseCounts.get(r.ct) || 0) + 1);
    discCounts.set(r.d, (discCounts.get(r.d) || 0) + 1);
  }

  function fillSelect(id, countsMap, allLabel) {
    const sel = document.getElementById(id);
    const items = Array.from(countsMap.entries()).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    sel.innerHTML = `<option value="">${esc(allLabel)}</option>` + items.map(([k, v]) =>
      `<option value="${esc(k)}">${esc(k)} (${v})</option>`
    ).join("");
  }
  fillSelect("fTemplate", tplCounts, `All templates (${tplCounts.size})`);
  fillSelect("fFine", fineCounts, `All fine archetypes (${fineCounts.size})`);
  fillSelect("fCoarse", coarseCounts, `All coarse classes (${coarseCounts.size})`);

  // Discipline chips
  const discChipRow = document.getElementById("discChips");
  const allChip = document.createElement("button");
  allChip.className = "chip active";
  allChip.dataset.disc = "";
  allChip.innerHTML = `All <span class="cnt">${DATA.figures.length}</span>`;
  discChipRow.appendChild(allChip);
  for (const d of DATA.disciplines) {
    const b = document.createElement("button");
    b.className = "chip";
    b.dataset.disc = d;
    b.innerHTML = `${esc(d)} <span class="cnt">${discCounts.get(d) || 0}</span>`;
    discChipRow.appendChild(b);
  }
  discChipRow.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip");
    if (!btn) return;
    state.discipline = btn.dataset.disc || "";
    state.page = 1;
    syncDiscChips();
    render();
  });
  function syncDiscChips() {
    for (const c of discChipRow.querySelectorAll(".chip")) {
      c.classList.toggle("active", (c.dataset.disc || "") === state.discipline);
    }
  }

  function getFiltered() {
    const q = state.search.trim().toLowerCase();
    const out = DATA.figures.filter(r => {
      if (state.discipline && r.d !== state.discipline) return false;
      if (state.template && r.tpl !== state.template) return false;
      if (state.fine && r.fa !== state.fine) return false;
      if (state.coarse && r.ct !== state.coarse) return false;
      if (state.fineCanon && !r.fcanon) return false;
      if (state.coarseCanon && !r.canon) return false;
      if (state.source && r.fsrc !== state.source) return false;
      if (state.wbMin > 0 && (r.wb * 100) < state.wbMin) return false;
      if (state.ar === "portrait" && r.ar >= 0.95) return false;
      if (state.ar === "square" && (r.ar < 0.95 || r.ar > 1.25)) return false;
      if (state.ar === "wide" && (r.ar < 1.25 || r.ar > 1.75)) return false;
      if (state.ar === "ultra" && r.ar < 1.75) return false;
      if (q) {
        const hay = `${r.id} ${r.d} ${r.fa} ${r.ct} ${r.tpl} ${r.j} ${r.doi} ${r.cap}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    out.sort((a, b) => {
      if (state.sort === "canon_conf") {
        if (a.fcanon !== b.fcanon) return a.fcanon ? -1 : 1;
        if ((a.fsrc === "seed_caption_siglip") !== (b.fsrc === "seed_caption_siglip")) return a.fsrc === "seed_caption_siglip" ? -1 : 1;
        return (b.fconf - a.fconf) || a.id.localeCompare(b.id);
      }
      if (state.sort === "conf_desc") return (b.fconf - a.fconf) || a.id.localeCompare(b.id);
      if (state.sort === "year_desc") return (b.y - a.y) || (b.fconf - a.fconf);
      if (state.sort === "wb_desc") return (b.wb - a.wb) || (b.fconf - a.fconf);
      if (state.sort === "ar_asc") return a.ar - b.ar;
      if (state.sort === "ar_desc") return b.ar - a.ar;
      return 0;
    });
    return out;
  }

  function buildFilterCli(filtered) {
    const parts = ["python -m corpus_library.fetch_library"];
    if (state.discipline) parts.push(`--discipline ${state.discipline}`);
    if (state.template) parts.push(`--template ${state.template}`);
    if (state.fine) parts.push(`--fine-archetype ${state.fine}`);
    if (state.coarse) parts.push(`--archetype ${state.coarse}`);
    if (state.fineCanon) parts.push("--fine-canonical-only");
    else if (state.coarseCanon) parts.push("--canonical-only");
    if (state.wbMin > 0) parts.push(`--white-bg-min ${(state.wbMin / 100).toFixed(2)}`);
    if (state.search.trim()) parts.push(`--query "${state.search.trim().replace(/"/g, '\\"')}"`);
    const lim = parseInt(state.limit, 10);
    if (!Number.isNaN(lim) && lim > 0) parts.push(`--limit ${lim}`);
    if (state.dryRun) parts.push("--dry-run");
    parts.push("--out corpus_library/downloaded");
    return parts.join(" ");
  }

  function buildSelectedCli() {
    const ids = Array.from(state.selected);
    if (ids.length === 0) return "";
    if (ids.length <= 15) {
      return `python -m corpus_library.fetch_library --ids "${ids.join(",")}" --out corpus_library/downloaded`;
    }
    return `python -m corpus_library.fetch_library --ids-file selected_ids.txt --out corpus_library/downloaded`;
  }

  function updateCartBar() {
    const bar = document.getElementById("cartBar");
    const n = state.selected.size;
    bar.classList.toggle("open", n > 0);
    if (n === 0) return;
    const shards = new Set();
    for (const id of state.selected) {
      const r = byId.get(id);
      if (r) shards.add(r.sh);
    }
    document.getElementById("cartInfo").textContent =
      `${n} figure${n === 1 ? "" : "s"} selected across ${shards.size} Release shard${shards.size === 1 ? "" : "s"}` +
      (n > 15 ? " (click Download selected_ids.txt for --ids-file)" : "");
  }

  let currentFiltered = [];

  function render() {
    currentFiltered = getFiltered();
    const total = currentFiltered.length;
    const pages = Math.max(1, Math.ceil(total / state.perPage));
    if (state.page > pages) state.page = pages;
    const start = (state.page - 1) * state.perPage;
    const slice = currentFiltered.slice(start, start + state.perPage);

    // Live CLI & shard hint
    const cli = buildFilterCli(currentFiltered);
    document.getElementById("filterCli").textContent = cli;
    const shards = new Set(currentFiltered.map(r => r.sh));
    document.getElementById("shardHint").textContent =
      `Matches ${total.toLocaleString()} figure(s) across ${shards.size} shard(s): ${Array.from(shards).sort().join(", ") || "none"}`;

    // Live top fine-archetype bar chart
    const faCount = new Map();
    for (const r of currentFiltered) faCount.set(r.fa, (faCount.get(r.fa) || 0) + 1);
    const topFa = Array.from(faCount.entries()).sort((a, b) => b[1] - a[1]).slice(0, 6);
    const maxCnt = topFa.length ? topFa[0][1] : 1;
    document.getElementById("distHint").textContent = `${faCount.size} active fine type(s)`;
    document.getElementById("distList").innerHTML = topFa.length ? topFa.map(([fa, cnt]) =>
      `<div class="dist-item" data-fa="${esc(fa)}" title="Filter by ${esc(fa)}">
         <span class="d-name">${esc(fa)}</span>
         <span class="d-bar-bg"><span class="d-bar" style="width:${Math.max(2, (cnt / maxCnt) * 100).toFixed(1)}%"></span></span>
         <span class="d-cnt">${cnt}</span>
       </div>`
    ).join("") : `<div style="color:var(--ink-muted);font-size:11.5px;">No matching figures.</div>`;

    document.getElementById("resultsCount").textContent =
      `Showing ${total ? start + 1 : 0}–${Math.min(start + slice.length, total)} of ${total.toLocaleString()} matching figures`;

    const host = document.getElementById("resultsHost");
    if (state.view === "cards") {
      host.innerHTML = `<div class="card-grid">` + slice.map(r => {
        const sel = state.selected.has(r.id);
        const srcCls = r.fsrc === "seed_caption_siglip" ? "tag-src-seed" : "tag-src-proto";
        const srcShort = r.fsrc === "seed_caption_siglip" ? "seed" : "siglip-proto";
        const dBg = DISC_FILL[r.d] || "var(--slate)";
        const sw = (r.pal || []).slice(0, 5).map(h =>
          `<span class="swatch" style="background:${esc(h)}" title="${esc(h)}"></span>`
        ).join("");
        const dlUrl = `https://github.com/${esc(m.repo_slug)}/releases/download/${esc(m.release_tag)}/${esc(r.sh)}`;
        return `<div class="fig-card${sel ? " selected" : ""}" data-id="${esc(r.id)}">
          <div class="fc-top">
            <label class="fc-check">
              <input type="checkbox" class="sel-cb" data-id="${esc(r.id)}" ${sel ? "checked" : ""} />
              <span class="fc-id"><a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener">${esc(r.id)}</a></span>
            </label>
            ${r.fcanon ? `<span class="star-badge" title="Fine canonical centroid">&#9733; Centroid</span>` : ""}
          </div>
          <div class="fc-tags">
            <span class="tag" style="background:${dBg}" data-set-disc="${esc(r.d)}">${esc(r.d)}</span>
            <span class="tag" style="background:var(--white)" data-set-fine="${esc(r.fa)}">${esc(r.fa)}</span>
            <span class="tag tag-tpl" data-set-tpl="${esc(r.tpl)}">${esc(r.tpl)}</span>
            <span class="tag ${srcCls}" title="Classification source &amp; confidence">${esc(srcShort)} ${Number(r.fconf).toFixed(2)}</span>
          </div>
          <div class="fc-meta">
            <span><b>${esc(r.j)}</b> (${r.y})</span>
            <span>${esc(r.lic)}</span>
            <span>${r.w}&times;${r.h} (AR ${Number(r.ar).toFixed(2)})</span>
            <span>WB ${(r.wb * 100).toFixed(0)}%</span>
          </div>
          <div class="fc-cap" title="${esc(r.cap)}">${esc(r.cap ? (r.cap.length >= 118 ? r.cap.replace(/\s+\S*$/, "") + "..." : r.cap) : "No caption preview available.")}</div>
          <div class="fc-foot">
            <span class="swatches">${sw}</span>
            <span class="fc-foot-right">
              <button class="btn-mini" data-copy-one="${esc(r.id)}" title="Copy CLI command to pull only this figure">pull CLI</button>
              <a href="${dlUrl}" target="_blank" rel="noopener" style="font-size:10px;font-family:var(--mono);">${esc(r.sh)}</a>
            </span>
          </div>
        </div>`;
      }).join("") + `</div>`;
    } else {
      host.innerHTML = `<div class="table-wrap"><table>
        <thead><tr>
          <th style="width:28px;"></th><th>&#9733;</th><th>Figure ID / DOI</th><th>Discipline</th>
          <th>Fine Archetype</th><th>Template</th><th>Source</th><th>Journal (Year)</th><th>Size (AR)</th><th>WB</th><th>Palette</th>
        </tr></thead>
        <tbody>` + slice.map(r => {
          const sel = state.selected.has(r.id);
          const sw = (r.pal || []).slice(0, 4).map(h => `<span class="swatch" style="background:${esc(h)}" title="${esc(h)}"></span>`).join("");
          return `<tr class="${sel ? "selected" : ""}">
            <td><input type="checkbox" class="sel-cb" data-id="${esc(r.id)}" ${sel ? "checked" : ""} /></td>
            <td>${r.fcanon ? "&#9733;" : ""}</td>
            <td class="mono" style="font-size:10.5px;"><a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener">${esc(r.id)}</a></td>
            <td>${esc(r.d)}</td>
            <td class="mono" style="font-size:10.5px;">${esc(r.fa)}</td>
            <td class="mono" style="font-size:10px;">${esc(r.tpl)}</td>
            <td style="font-size:10.5px;">${r.fsrc === "seed_caption_siglip" ? "seed" : "proto"} ${Number(r.fconf).toFixed(2)}</td>
            <td>${esc(r.j)} (${r.y})</td>
            <td class="mono" style="font-size:10.5px;">${r.w}&times;${r.h} (${Number(r.ar).toFixed(2)})</td>
            <td class="mono" style="font-size:10.5px;">${(r.wb * 100).toFixed(0)}%</td>
            <td><span class="swatches">${sw}</span></td>
          </tr>`;
        }).join("") + `</tbody></table></div>`;
    }

    // Pager
    document.getElementById("pager").innerHTML =
      `<button class="btn" id="pgFirst" ${state.page <= 1 ? "disabled" : ""}>&laquo; First</button>` +
      `<button class="btn" id="pgPrev" ${state.page <= 1 ? "disabled" : ""}>&lsaquo; Prev</button>` +
      `<span>Page ${state.page} / ${pages}</span>` +
      `<button class="btn" id="pgNext" ${state.page >= pages ? "disabled" : ""}>Next &rsaquo;</button>` +
      `<button class="btn" id="pgLast" ${state.page >= pages ? "disabled" : ""}>Last &raquo;</button>`;
    document.getElementById("pgFirst").onclick = () => { state.page = 1; render(); window.scrollTo(0, 320); };
    document.getElementById("pgPrev").onclick = () => { state.page = Math.max(1, state.page - 1); render(); window.scrollTo(0, 320); };
    document.getElementById("pgNext").onclick = () => { state.page = Math.min(pages, state.page + 1); render(); window.scrollTo(0, 320); };
    document.getElementById("pgLast").onclick = () => { state.page = pages; render(); window.scrollTo(0, 320); };

    updateCartBar();
  }

  // Wire events
  let searchTimer = null;
  document.getElementById("fSearch").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { state.search = e.target.value; state.page = 1; render(); }, 110);
  });
  document.getElementById("fTemplate").addEventListener("change", (e) => { state.template = e.target.value; state.page = 1; render(); });
  document.getElementById("fFine").addEventListener("change", (e) => { state.fine = e.target.value; state.page = 1; render(); });
  document.getElementById("fCoarse").addEventListener("change", (e) => { state.coarse = e.target.value; state.page = 1; render(); });
  document.getElementById("fSort").addEventListener("change", (e) => { state.sort = e.target.value; state.page = 1; render(); });
  document.getElementById("fFineCanon").addEventListener("change", (e) => { state.fineCanon = e.target.checked; state.page = 1; render(); });
  document.getElementById("fCoarseCanon").addEventListener("change", (e) => { state.coarseCanon = e.target.checked; state.page = 1; render(); });
  document.getElementById("fSource").addEventListener("change", (e) => { state.source = e.target.value; state.page = 1; render(); });
  document.getElementById("fAR").addEventListener("change", (e) => { state.ar = e.target.value; state.page = 1; render(); });
  document.getElementById("fWB").addEventListener("input", (e) => {
    state.wbMin = parseInt(e.target.value, 10) || 0;
    document.getElementById("fWBVal").textContent = `${state.wbMin}%`;
    state.page = 1;
    render();
  });
  document.getElementById("fLimit").addEventListener("input", (e) => { state.limit = e.target.value; document.getElementById("filterCli").textContent = buildFilterCli(currentFiltered); });
  document.getElementById("fPerPage").addEventListener("change", (e) => { state.perPage = parseInt(e.target.value, 10) || 48; state.page = 1; render(); });

  document.getElementById("btnDryRunToggle").onclick = (e) => {
    state.dryRun = !state.dryRun;
    e.target.textContent = state.dryRun ? "Mode: Dry-Run" : "Mode: Fetch";
    document.getElementById("filterCli").textContent = buildFilterCli(currentFiltered);
  };
  document.getElementById("btnCopyFilterCli").onclick = () => copyText(document.getElementById("filterCli").textContent, "Filter CLI copied!");

  document.getElementById("btnViewToggle").onclick = (e) => {
    state.view = state.view === "cards" ? "table" : "cards";
    e.target.textContent = state.view === "cards" ? "View: Cards" : "View: Table";
    render();
  };

  document.getElementById("btnReset").onclick = () => {
    Object.assign(state, { search: "", discipline: "", template: "", fine: "", coarse: "", sort: "canon_conf", fineCanon: false, coarseCanon: false, source: "", ar: "", wbMin: 0, page: 1 });
    document.getElementById("fSearch").value = "";
    document.getElementById("fTemplate").value = "";
    document.getElementById("fFine").value = "";
    document.getElementById("fCoarse").value = "";
    document.getElementById("fSort").value = "canon_conf";
    document.getElementById("fFineCanon").checked = false;
    document.getElementById("fCoarseCanon").checked = false;
    document.getElementById("fSource").value = "";
    document.getElementById("fAR").value = "";
    document.getElementById("fWB").value = "0";
    document.getElementById("fWBVal").textContent = "0%";
    syncDiscChips();
    render();
  };

  document.getElementById("distList").addEventListener("click", (e) => {
    const it = e.target.closest(".dist-item");
    if (!it) return;
    state.fine = it.dataset.fa;
    document.getElementById("fFine").value = state.fine;
    state.page = 1;
    render();
  });

  document.getElementById("resultsHost").addEventListener("click", (e) => {
    const cb = e.target.closest(".sel-cb");
    if (cb) {
      const id = cb.dataset.id;
      if (cb.checked) state.selected.add(id); else state.selected.delete(id);
      const card = cb.closest(".fig-card, tr");
      if (card) card.classList.toggle("selected", cb.checked);
      updateCartBar();
      return;
    }
    const cp = e.target.closest("[data-copy-one]");
    if (cp) {
      const id = cp.dataset.copyOne;
      copyText(`python -m corpus_library.fetch_library --ids "${id}" --out corpus_library/downloaded`, `Copied pull CLI for 1 figure!`);
      return;
    }
    const td = e.target.closest("[data-set-disc]");
    if (td) { state.discipline = td.dataset.setDisc; syncDiscChips(); state.page = 1; render(); return; }
    const tf = e.target.closest("[data-set-fine]");
    if (tf) { state.fine = tf.dataset.setFine; document.getElementById("fFine").value = state.fine; state.page = 1; render(); return; }
    const tt = e.target.closest("[data-set-tpl]");
    if (tt) { state.template = tt.dataset.setTpl; document.getElementById("fTemplate").value = state.template; state.page = 1; render(); }
  });

  document.getElementById("btnSelectPage").onclick = () => {
    const start = (state.page - 1) * state.perPage;
    for (const r of currentFiltered.slice(start, start + state.perPage)) state.selected.add(r.id);
    render();
  };
  document.getElementById("btnClearSel").onclick = () => { state.selected.clear(); render(); };
  document.getElementById("btnCartClear").onclick = () => { state.selected.clear(); render(); };
  document.getElementById("btnCopySelectedCli").onclick = () => copyText(buildSelectedCli(), "Exact pull command copied!");
  document.getElementById("btnDlIds").onclick = () => downloadFile("selected_ids.txt", Array.from(state.selected).join("\n") + "\n", "text/plain;charset=utf-8");
  document.getElementById("btnDlJson").onclick = () => {
    const rows = Array.from(state.selected).map(id => byId.get(id)).filter(Boolean);
    downloadFile("selected_manifest.json", JSON.stringify({ release_tag: m.release_tag, count: rows.length, figures: rows }, null, 2), "application/json;charset=utf-8");
  };
  document.getElementById("btnDlCsv").onclick = () => {
    const cols = ["id", "d", "fa", "tpl", "fsrc", "fconf", "fcanon", "j", "y", "lic", "w", "h", "ar", "wb", "doi", "sh", "mp"];
    const escCsv = v => `"${String(v == null ? "" : v).replace(/"/g, '""')}"`;
    const rows = Array.from(state.selected).map(id => byId.get(id)).filter(Boolean);
    const csv = [cols.join(","), ...rows.map(r => cols.map(c => escCsv(r[c])).join(","))].join("\n");
    downloadFile("selected_figures.csv", "\ufeff" + csv, "text/csv;charset=utf-8");
  };

  // Lightbox
  for (const gc of document.querySelectorAll(".gal-card")) {
    gc.addEventListener("click", () => {
      document.getElementById("modalTitle").textContent = gc.dataset.title || "Gallery";
      document.getElementById("modalImg").src = gc.dataset.img;
      document.getElementById("modalBg").classList.add("open");
    });
  }
  document.getElementById("modalClose").onclick = () => document.getElementById("modalBg").classList.remove("open");
  document.getElementById("modalBg").addEventListener("click", (e) => {
    if (e.target.id === "modalBg") document.getElementById("modalBg").classList.remove("open");
  });

  render();
})();
</script>
</body>
</html>
"""


def build_explorer() -> Dict[str, Any]:
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    tpl_reg = json.loads(TPL_REG_PATH.read_text(encoding="utf-8")) if TPL_REG_PATH.exists() else {}
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8")) if STATS_PATH.exists() else {}

    figs: List[Dict[str, Any]] = cat["figures"]
    src_counts = Counter(r.get("fsrc", "coarse_only") for r in figs)
    journals = {r["j"] for r in figs}
    dois = {r["doi"] for r in figs}

    slim_figs = [
        {
            "id": r["id"],
            "d": r["d"],
            "ct": r["ct"],
            "fa": r.get("fa", r["ct"]),
            "fconf": r.get("fconf", r.get("conf", 0.0)),
            "fsrc": r.get("fsrc", "coarse_only"),
            "canon": bool(r.get("canon", False)),
            "fcanon": bool(r.get("fcanon", r.get("canon", False))),
            "tpl": r.get("tpl", ""),
            "j": r["j"],
            "y": r["y"],
            "doi": r["doi"],
            "lic": r["lic"],
            "w": r["w"],
            "h": r["h"],
            "ar": r["ar"],
            "wb": r["wb"],
            "pal": r.get("pal", [])[:5],
            "sh": r["sh"],
            "mp": r["mp"],
            "cap": r.get("cap", ""),
        }
        for r in figs
    ]

    payload = {
        "meta": {
            "version": cat.get("version", "V4.0"),
            "release_tag": cat["release_tag"],
            "repo_slug": cat["repo_slug"],
            "total_figures": len(slim_figs),
            "n_disciplines": len(cat["disciplines"]),
            "n_journals": len(journals),
            "n_dois": len(dois),
            "n_coarse_archetypes": len(cat["archetypes"]),
            "n_fine_archetypes": len(cat.get("fine_archetypes", cat["archetypes"])),
            "n_builtin_templates": len(cat.get("builtin_templates", [])),
            "n_coarse_canonical": int(cat.get("n_canonical_centroids", 0)),
            "n_fine_canonical": int(cat.get("n_fine_canonical_centroids", 0)),
            "n_seed_caption": int(src_counts.get("seed_caption_siglip", 0)),
            "n_siglip_proto": int(src_counts.get("siglip_prototype", 0)),
            "total_shards_mb": stats.get("total_shards_mb", 0),
        },
        "disciplines": cat["disciplines"],
        "builtin_templates": cat.get("builtin_templates", []),
        "archetype_meta": {
            k: {
                "recommended_template": v.get("recommended_template", ""),
                "match_quality": v.get("match_quality", ""),
                "description": v.get("description", ""),
            }
            for k, v in tpl_reg.get("archetypes", {}).items()
        },
        "figures": slim_figs,
    }

    data_js = LIB_DIR / "explorer_data.js"
    html_p = LIB_DIR / "index.html"
    data_js.write_text(
        "window.TOPJOURNAL_EXPLORER_DATA = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    html_p.write_text(HTML_TEMPLATE, encoding="utf-8")

    print(
        f"[EXPLORER] Built {html_p.name} ({html_p.stat().st_size/1024:.1f} KB) + "
        f"{data_js.name} ({data_js.stat().st_size/(1024*1024):.2f} MiB) for {len(slim_figs)} figures."
    )
    return payload


if __name__ == "__main__":
    build_explorer()
