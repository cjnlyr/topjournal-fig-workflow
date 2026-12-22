"""Build a zero-dependency, thumbnail-first interactive HTML Explorer for `corpus_library/` (V4.1).

Layout prioritizes visual selection (per researcher UX feedback):
  1. Actual figure thumbnail FIRST (fast 300px WebP from `thumbs/<disc>/<id>.webp` on GitHub Pages,
     with graceful fallback to lightweight publisher OA preview URL `thumb_url`).
  2. Clear human-readable Discipline name + Fine Archetype + 1-line explanation + Mapped Python Template.
  3. Secondary provenance (Journal, Year, License, WxH/AR, WB%, DOI, figure_id, pull CLI, shard) below.

Outputs:
  - corpus_library/index.html        (zero external CDN, works offline via file:// and on GitHub Pages)
  - corpus_library/explorer_data.js  (compact window.TOPJOURNAL_EXPLORER_DATA avoiding file:// CORS)
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT / "corpus_library"
CATALOG_PATH = LIB_DIR / "catalog_index.json"
TPL_REG_PATH = LIB_DIR / "template_registry.json"
STATS_PATH = ROOT / "registry" / "dataset_stats.json"


def _make_oa_thumb_url(url: str) -> str:
    s = str(url or "").strip()
    if not s:
        return ""
    if "media.springernature.com" in s:
        return re.sub(r"/(?:lw\d+|m\d+|full)/", "/m312/", s)
    return s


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
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 13px; line-height: 1.42; }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }
    code, pre, .mono { font-family: var(--mono); }

    .wrap { max-width: 1480px; margin: 0 auto; padding: 18px 22px 110px; }

    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 14px; border-bottom: 1.5px solid var(--border); padding-bottom: 14px; margin-bottom: 15px; }
    .title-block h1 { margin: 0 0 4px; font-size: 21px; font-weight: 700; letter-spacing: -0.02em; }
    .title-block p { margin: 0; color: var(--ink-muted); font-size: 12.5px; }
    .stat-strip { display: flex; flex-wrap: wrap; gap: 8px; }
    .stat-pill { border: 1px solid var(--border); border-radius: 5px; padding: 5px 10px; background: var(--bg); display: flex; flex-direction: column; min-width: 86px; }
    .stat-pill .val { font-family: var(--mono); font-size: 14px; font-weight: 700; line-height: 1.15; }
    .stat-pill .lbl { font-size: 10px; color: var(--ink-muted); text-transform: uppercase; letter-spacing: 0.03em; }

    /* Indexing Pipeline Diagram */
    .pipeline-card { border: 1px solid var(--border); border-radius: 6px; padding: 11px 13px; background: var(--bg); margin-bottom: 14px; }
    .section-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 9px; }
    .section-head h2 { margin: 0; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; }
    .section-head .hint { font-size: 11px; color: var(--ink-muted); }
    .pipeline { display: grid; grid-template-columns: repeat(7, minmax(110px, 1fr)); gap: 16px; align-items: stretch; overflow-x: auto; }
    .p-node { position: relative; border: 1px solid var(--border); border-radius: 5px; padding: 7px 8px; display: flex; flex-direction: column; justify-content: space-between; min-height: 70px; }
    .p-node .step { font-family: var(--mono); font-size: 9.5px; font-weight: 700; color: var(--ink-muted); }
    .p-node .name { font-size: 11.5px; font-weight: 700; margin: 2px 0; }
    .p-node .metric { font-family: var(--mono); font-size: 10.5px; }
    .p-node .sub { font-size: 10px; color: var(--ink-muted); }
    .p-node::after { content: "\2192"; position: absolute; right: -13px; top: 50%; transform: translateY(-50%); font-size: 12px; font-weight: 700; color: var(--border); line-height: 1; }
    .p-node:last-child::after { content: ""; display: none; }
    .bg-sky { background: var(--sky); } .bg-mint { background: var(--mint); } .bg-amber { background: var(--amber); }
    .bg-lav { background: var(--lav); } .bg-coral { background: var(--coral); } .bg-slate { background: var(--slate); } .bg-white { background: #FFFFFF; }
    .prov-strip { display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 8px; padding-top: 7px; border-top: 1px solid var(--border-soft); font-size: 11px; color: var(--ink-muted); }
    .prov-dot { display: inline-block; width: 9px; height: 9px; border: 1px solid var(--border); border-radius: 2px; margin-right: 5px; vertical-align: -1px; }

    /* Galleries */
    .gallery-strip { display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; margin-bottom: 14px; }
    .gal-card { border: 1px solid var(--border); border-radius: 6px; background: var(--bg); cursor: pointer; display: flex; align-items: center; gap: 10px; padding: 7px 9px; }
    .gal-card:hover { background: var(--surface); }
    .gal-card img { width: 108px; height: 64px; object-fit: cover; border: 1px solid var(--border-soft); border-radius: 3px; flex-shrink: 0; background: #fff; }
    .gal-card .g-title { font-weight: 700; font-size: 11.5px; margin-bottom: 2px; }
    .gal-card .g-sub { font-size: 10.5px; color: var(--ink-muted); line-height: 1.3; }

    /* Controls */
    .controls { border: 1px solid var(--border); border-radius: 6px; padding: 11px 13px; background: var(--surface); margin-bottom: 13px; }
    .filter-grid { display: grid; grid-template-columns: 1.8fr 1.25fr 1.25fr 1fr 0.9fr; gap: 8px; margin-bottom: 9px; }
    .field label { display: block; font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-muted); margin-bottom: 3px; }
    .field input, .field select { width: 100%; border: 1px solid var(--border); border-radius: 4px; padding: 5.5px 8px; background: var(--bg); color: var(--ink); font-size: 12px; font-family: var(--sans); }
    .field input:focus, .field select:focus { outline: 2px solid var(--accent); outline-offset: -1px; }

    .chip-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 8px; }
    .chip-row-lbl { font-size: 10px; font-weight: 700; text-transform: uppercase; color: var(--ink-muted); margin-right: 4px; }
    .chip { border: 1px solid var(--border); background: var(--bg); color: var(--ink); border-radius: 4px; padding: 2.5px 7px; font-size: 11px; cursor: pointer; display: inline-flex; align-items: center; gap: 4px; user-select: none; }
    .chip:hover { background: var(--slate); }
    .chip.active { background: var(--border); color: #FFFFFF; }
    .chip .cnt { font-family: var(--mono); font-size: 10px; opacity: 0.8; }

    .disc-explainer { border: 1px solid var(--border-soft); border-radius: 4px; padding: 6px 10px; background: var(--bg); font-size: 11.5px; color: var(--ink); margin-bottom: 8px; display: none; }
    .disc-explainer.open { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }

    .filter-subrow { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; padding-top: 7px; border-top: 1px solid var(--border-soft); }
    .toggle-group { display: flex; flex-wrap: wrap; gap: 11px; align-items: center; font-size: 11.5px; }
    .toggle-group label { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }
    .range-wrap { display: inline-flex; align-items: center; gap: 5px; font-size: 11.5px; }
    .range-wrap input[type="range"] { width: 88px; accent-color: var(--accent); }

    .btn { border: 1px solid var(--border); background: var(--bg); color: var(--ink); border-radius: 4px; padding: 5px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer; }
    .btn:hover { background: var(--slate); }
    .btn-primary { background: var(--border); color: #FFFFFF; }
    .btn-accent { background: var(--accent); color: #FFFFFF; border-color: var(--accent); }
    .btn-mini { border: 1px solid var(--border); background: var(--bg); color: var(--ink); border-radius: 3px; padding: 1.5px 6px; font-size: 10px; font-family: var(--mono); cursor: pointer; }
    .btn-mini:hover { background: var(--sky); }

    /* Mid grid */
    .mid-grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 12px; margin-bottom: 13px; }
    .box { border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; background: var(--bg); }
    .cli-pre { margin: 5px 0 0; padding: 8px 10px; border: 1px solid var(--border-soft); border-radius: 4px; background: var(--surface); font-family: var(--mono); font-size: 11px; overflow-x: auto; white-space: pre-wrap; word-break: break-all; }
    .dist-list { display: flex; flex-direction: column; gap: 4.5px; margin-top: 5px; }
    .dist-item { display: grid; grid-template-columns: minmax(140px, 1.3fr) 2fr 42px; gap: 8px; align-items: center; font-size: 11px; cursor: pointer; }
    .dist-item:hover .d-name { color: var(--accent); text-decoration: underline; }
    .d-name { font-family: var(--mono); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .d-bar-bg { height: 9px; background: var(--surface-alt); border: 1px solid var(--border-soft); border-radius: 2px; overflow: hidden; }
    .d-bar { height: 100%; background: var(--sky); border-right: 1px solid var(--border); }
    .d-cnt { font-family: var(--mono); text-align: right; color: var(--ink-muted); }

    /* Results bar */
    .results-bar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }
    .results-count { font-size: 12.5px; font-weight: 700; }
    .results-actions { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }

    /* THUMBNAIL-FIRST + DISCIPLINE-FIRST VISUAL CARDS */
    .card-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 13px; }
    .fig-card { border: 1px solid var(--border); border-radius: 6px; background: var(--bg); display: flex; flex-direction: column; overflow: hidden; transition: border-color 0.1s; }
    .fig-card.selected { border-color: var(--accent); box-shadow: 0 0 0 1.5px var(--accent); }

    .fc-thumb-wrap { position: relative; background: #FFFFFF; border-bottom: 1px solid var(--border-soft); aspect-ratio: 4 / 3; display: flex; align-items: center; justify-content: center; overflow: hidden; cursor: zoom-in; padding: 6px; }
    .fc-thumb-wrap img { max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; display: block; }
    .fc-thumb-fallback { font-size: 11px; color: var(--ink-muted); text-align: center; padding: 12px; }
    .fc-pick-float { position: absolute; top: 7px; left: 7px; background: rgba(255,255,255,0.92); border: 1px solid var(--border); border-radius: 4px; padding: 2px 6px; display: inline-flex; align-items: center; gap: 4px; font-size: 10.5px; font-weight: 600; cursor: pointer; }
    .fc-pick-float input { margin: 0; accent-color: var(--accent); cursor: pointer; }
    .fc-star-float { position: absolute; top: 7px; right: 7px; font-size: 10px; font-weight: 700; padding: 2px 6px; border: 1px solid var(--border); border-radius: 4px; background: var(--amber); color: var(--ink); }
    .fc-ar-float { position: absolute; bottom: 6px; right: 6px; font-family: var(--mono); font-size: 9.5px; padding: 1px 5px; border: 1px solid var(--border-soft); border-radius: 3px; background: rgba(255,255,255,0.92); color: var(--ink); }

    .fc-body { padding: 9px 11px 10px; display: flex; flex-direction: column; gap: 6px; flex: 1; }
    /* Step 1: Discipline & Archetype Clearly Stated First */
    .fc-disc-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
    .fc-disc-pill { font-size: 11.5px; font-weight: 700; padding: 2px 8px; border: 1px solid var(--border); border-radius: 4px; cursor: pointer; }
    .fc-src-pill { font-size: 9.5px; padding: 1.5px 5px; border: 1px solid var(--border); border-radius: 3px; font-family: var(--mono); white-space: nowrap; }
    .tag-src-seed { background: var(--mint); }
    .tag-src-proto { background: var(--lav); }
    .fc-arch-title { font-size: 13px; font-weight: 700; color: var(--ink); line-height: 1.25; cursor: pointer; }
    .fc-arch-title:hover { color: var(--accent); }
    .fc-arch-desc { font-size: 11px; color: var(--ink-muted); line-height: 1.32; }
    .fc-tpl-row { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
    .tag-tpl { background: var(--slate); border: 1px solid var(--border); border-radius: 3px; padding: 1.5px 6px; font-family: var(--mono); font-size: 10px; cursor: pointer; }
    .tag-tpl:hover { background: var(--sky); }
    .fc-cap { font-size: 11px; color: #3D4752; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }

    /* Step 2: Source / Provenance Tucked Quietly Below */
    .fc-source-box { border-top: 1px solid var(--border-soft); padding-top: 6px; margin-top: auto; font-size: 10.5px; color: var(--ink-muted); display: flex; flex-direction: column; gap: 4px; }
    .fc-source-line { display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }
    .fc-source-line b { color: var(--ink); font-weight: 600; }
    .fc-foot { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
    .swatches { display: flex; align-items: center; gap: 3px; }
    .swatch { width: 12px; height: 12px; border: 1px solid var(--border); border-radius: 2px; display: inline-block; }

    /* Table view */
    .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
    th, td { padding: 6px 8px; border-bottom: 1px solid var(--border-soft); text-align: left; vertical-align: middle; }
    th { background: var(--surface); border-bottom: 1px solid var(--border); font-size: 10px; text-transform: uppercase; letter-spacing: 0.03em; }
    tr.selected td { background: #F0F7FC; }
    td img.t-thumb { width: 88px; height: 60px; object-fit: contain; border: 1px solid var(--border-soft); background: #fff; border-radius: 2px; cursor: zoom-in; display: block; }

    /* Pager & Cart & Modal */
    .pager { display: flex; justify-content: center; align-items: center; gap: 8px; margin-top: 16px; flex-wrap: wrap; }
    .pager span { font-family: var(--mono); font-size: 11.5px; color: var(--ink-muted); }
    .cart-bar { position: fixed; bottom: 0; left: 0; right: 0; background: #FFFFFF; border-top: 1.5px solid var(--border); box-shadow: 0 -4px 16px rgba(27,34,42,0.08); padding: 10px 22px; z-index: 50; display: none; }
    .cart-bar.open { display: block; }
    .cart-inner { max-width: 1480px; margin: 0 auto; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; }
    .cart-info { font-size: 12.5px; font-weight: 600; }
    .cart-btns { display: flex; flex-wrap: wrap; gap: 7px; }

    .modal-bg { position: fixed; inset: 0; background: rgba(27,34,42,0.75); z-index: 100; display: none; align-items: center; justify-content: center; padding: 20px; }
    .modal-bg.open { display: flex; }
    .modal-card { background: #FFFFFF; border: 1.5px solid var(--border); border-radius: 6px; max-width: 1180px; width: 100%; max-height: 92vh; overflow: auto; padding: 14px; }
    .modal-card img { max-width: 100%; max-height: 70vh; width: auto; height: auto; display: block; margin: 0 auto; border: 1px solid var(--border-soft); background: #fff; }
    .modal-meta { margin-top: 10px; font-size: 12px; color: var(--ink-muted); border-top: 1px solid var(--border-soft); padding-top: 8px; }
    .toast { position: fixed; top: 16px; right: 16px; background: var(--border); color: #FFFFFF; padding: 8px 14px; border-radius: 5px; font-size: 12px; font-weight: 600; z-index: 120; display: none; }
    .toast.open { display: block; }

    @media (max-width: 1120px) {
      .pipeline { grid-template-columns: repeat(4, minmax(130px, 1fr)); }
      .p-node::after { display: none; }
      .gallery-strip { grid-template-columns: 1fr; }
      .filter-grid { grid-template-columns: repeat(2, 1fr); }
      .mid-grid { grid-template-columns: 1fr; }
      .card-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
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

  <section class="pipeline-card">
    <div class="section-head">
      <h2>How Every Figure Is Indexed &amp; Mapped to Templates</h2>
      <span class="hint">Thumbnails shown first, grouped clearly by discipline &amp; visual type — full citation/DOI below each image.</span>
    </div>
    <div class="pipeline" id="pipelineNodes"></div>
    <div class="prov-strip" id="provStrip"></div>
  </section>

  <section class="gallery-strip">
    <div class="gal-card" data-img="../docs/samples/invented_styles_gallery.jpg" data-title="6 Core Composite Templates (#1–#6)">
      <img src="../docs/samples/invented_styles_gallery.jpg" alt="Core 6" loading="lazy" />
      <div>
        <div class="g-title">Core 6 Composite Templates</div>
        <div class="g-sub">Raincloud, Pareto, Polar DNA, Split-Triangle, 1:1 Stage, Forest+Waterfall.</div>
      </div>
    </div>
    <div class="gal-card" data-img="../docs/samples/v4_extended_templates_gallery.jpg" data-title="12 Extended V4.0 Domain Templates (#7–#18)">
      <img src="../docs/samples/v4_extended_templates_gallery.jpg" alt="V4 12" loading="lazy" />
      <div>
        <div class="g-title">12 Domain Templates (#7–#18)</div>
        <div class="g-sub">KM Survival, Heatmap, Volcano, UMAP, DID, ROC/PR, Sankey, Ternary, Ridgeline, XPS.</div>
      </div>
    </div>
    <div class="gal-card" data-img="../docs/samples/v4b_extended_templates_gallery.jpg" data-title="12 New V4.1 Templates (#19–#30)">
      <img src="../docs/samples/v4b_extended_templates_gallery.jpg" alt="V4.1 12" loading="lazy" onerror="this.closest('.gal-card').style.display='none'" />
      <div>
        <div class="g-title">Domain V4.1 (#19–#30)</div>
        <div class="g-sub">Confusion, Radar, Area, Ashby, UpSet, Bland-Altman, SHAP, ECDF/QQ, Phylo, Taylor.</div>
      </div>
    </div>
    <div class="gal-card" data-img="../docs/samples/v5_extended_templates_gallery.jpg" data-title="20 Orthogonal V5.0 Templates (#31–#50 · 50 Total + Panel Composer)">
      <img src="../docs/samples/v5_extended_templates_gallery.jpg" alt="V5 20" loading="lazy" onerror="this.closest('.gal-card').style.display='none'" />
      <div>
        <div class="g-title">V5.0 Orthogonal (#31–#50)</div>
        <div class="g-sub">GO, GWAS, IC50, scRNA, Spec Curve, RDD, Gini, Scaling, Attention, Wind Rose, Gantt, Forest.</div>
      </div>
    </div>
  </section>

  <section class="controls">
    <div class="filter-grid">
      <div class="field">
        <label for="fSearch">Search Visual Type / Caption / Journal / DOI</label>
        <input id="fSearch" type="search" placeholder="e.g. kaplan, sankey, confusion, taylor, radar, volcano..." />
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
    <div class="disc-explainer" id="discExplainer"></div>

    <div class="filter-subrow">
      <div class="toggle-group">
        <label><input type="checkbox" id="fFineCanon" /> Fine Centroids &#9733; only</label>
        <label><input type="checkbox" id="fCoarseCanon" /> Coarse Centroids only</label>
        <label>Source:
          <select id="fSource" style="width:auto;padding:3px 6px;border:1px solid var(--border);border-radius:4px;font-size:11.5px;">
            <option value="">All</option>
            <option value="seed_caption_siglip">Caption + SigLIP seed</option>
            <option value="siglip_prototype">SigLIP visual prototype</option>
            <option value="seed_caption_clean_refill">Caption seed (clean refill)</option>
            <option value="heuristic_clean_refill">Heuristic (clean refill)</option>
            <option value="composite_dashboard">Composite fallback</option>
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
      <button class="btn" id="btnReset">Reset Filters</button>
    </div>
  </section>

  <section class="mid-grid">
    <div class="box">
      <div class="section-head" style="margin-bottom:3px;">
        <h2>Live On-Demand Pull Command</h2>
        <div style="display:flex;gap:6px;">
          <button class="btn" id="btnDryRunToggle">Mode: Fetch</button>
          <button class="btn btn-accent" id="btnCopyFilterCli">Copy Command</button>
        </div>
      </div>
      <div class="hint" id="shardHint" style="font-size:10.5px;color:var(--ink-muted);"></div>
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

  <div class="results-bar">
    <div class="results-count" id="resultsCount">0 matching figures</div>
    <div class="results-actions">
      <button class="btn" id="btnSelectPage">Select Page</button>
      <button class="btn" id="btnClearSel">Clear Selection</button>
      <label style="font-size:11.5px;">Per page:
        <select id="fPerPage" style="border:1px solid var(--border);border-radius:4px;padding:3px 6px;font-size:11.5px;">
          <option value="24" selected>24</option>
          <option value="48">48</option>
          <option value="96">96</option>
        </select>
      </label>
      <button class="btn btn-primary" id="btnViewToggle">View: Visual Cards</button>
    </div>
  </div>

  <div id="resultsHost"></div>
  <div class="pager" id="pager"></div>
  <footer style="margin-top:26px;padding-top:12px;border-top:1px solid var(--border-soft);font-size:11px;color:var(--ink-muted);display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;">
    <span><b>CC-BY-4.0 &sect;3 Modification Notice:</b> Preview thumbnails are resized (&le;300&times;225 px) WebP derivatives created for visual browsing only. Original figures, authors, and license terms reside at each linked DOI.</span>
    <span><a href="../NOTICE.md">NOTICE &amp; Attribution</a> &middot; <a href="../DATA_CARD.md">Data Card</a> &middot; <a href="https://github.com/cjnlyr/topjournal-fig-workflow/issues" target="_blank" rel="noopener">Takedown / Corrections</a></span>
  </footer>
</div>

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

<div class="modal-bg" id="modalBg">
  <div class="modal-card">
    <div class="section-head">
      <h2 id="modalTitle">Preview</h2>
      <button class="btn" id="modalClose">Close</button>
    </div>
    <img id="modalImg" src="" alt="Preview" referrerpolicy="no-referrer" />
    <div class="modal-meta" id="modalMeta"></div>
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

  const DISC_INFO = {
    multidisciplinary: { label: "Multidisciplinary", color: "var(--sky)", desc: "Cross-domain flagship synthesis panels (Nature, Nature Communications, Scientific Reports): workflows, multi-panel (a)–(f) stories, Pareto & benchmarks." },
    life_medicine: { label: "Life & Medicine", color: "var(--mint)", desc: "Biomedical, genomics, clinical trials & microscopy (Nature Medicine/Methods, Comm Biol): Kaplan-Meier, volcano, UMAP, UpSet, Bland-Altman, forest plots." },
    ai_cs: { label: "AI & Computer Science", color: "var(--lav)", desc: "ML, digital medicine & computational science (npj Digital Med, Nat Mach Intell, arXiv): architectures, confusion matrices, ROC/PR/calibration, SHAP waterfalls." },
    physics_astronomy: { label: "Physics & Astronomy", color: "var(--amber)", desc: "Quantum, photonics, condensed matter & optics (Comm Physics, Nat Physics, npj Quantum Inf): phase diagrams, contours, spectra, polar & schematic diagrams." },
    chemistry_materials: { label: "Chemistry & Materials", color: "var(--coral)", desc: "Catalysis, crystals, batteries & alloys (Comm Chem/Mater, npj Comput Mater): XPS/XRD spectra, ternary simplex, Ashby bubbles, clustered heatmaps." },
    earth_climate: { label: "Earth & Climate", color: "#D2ECE7", desc: "Climate, hydrology & Earth systems (Comm Earth Env, Copernicus ESSD/HESS/ACP/GMD): geospatial maps, Taylor diagrams, stacked areas, lag CCF, Sankey flows." },
    engineering_agriculture: { label: "Engineering & Agriculture", color: "#E6EBD2", desc: "Energy, robotics, water, food & crops (Comm Eng, Nat Food, npj Clean Water): Pareto frontiers, radar trade-offs, system flows, benchmarks." },
    econ_social: { label: "Economics & Social", color: "var(--slate)", desc: "Policy, causal inference, psychology & cities (Nat Human Behav, Comm Psychol, HSSC): DID event studies, coefficient forests, ridgelines, ECDF/Q-Q, high whitespace." },
  };

  function humanArchetype(fa) {
    const exact = {
      polar_radar_circos: "Polar / Radar / Rose Chart",
      umap_tsne_embedding: "UMAP / t-SNE Embedding",
      event_study_did_trajectory: "DID Event-Study Trajectory",
      roc_pr_calibration_curve: "ROC / PR & Calibration Curve",
      spectra_xrd_ftir_waveform: "XRD / FTIR / XPS Spectra",
      ridgeline_density_ecdf: "Ridgeline / ECDF Distribution",
    };
    if (exact[fa]) return exact[fa];
    const map = {
      umap: "UMAP", tsne: "t-SNE", did: "DID", roc: "ROC", pr: "PR",
      xrd: "XRD", ftir: "FTIR", ecdf: "ECDF", ols: "OLS", "3d": "3D",
    };
    return String(fa || "").split("_").map(w => map[w.toLowerCase()] || (w.charAt(0).toUpperCase() + w.slice(1))).join(" ");
  }

  const state = {
    search: "", discipline: "", template: "", fine: "", coarse: "", sort: "canon_conf",
    fineCanon: false, coarseCanon: false, source: "", ar: "", wbMin: 0, limit: "25",
    dryRun: false, view: "cards", page: 1, perPage: 24, selected: new Set(),
  };

  const byId = new Map(DATA.figures.map(r => [r.id, r]));
  const archMeta = DATA.archetype_meta || {};

  function esc(s) {
    return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function showToast(msg) {
    const t = document.getElementById("toast"); t.textContent = msg; t.classList.add("open");
    clearTimeout(showToast._tid); showToast._tid = setTimeout(() => t.classList.remove("open"), 1800);
  }
  function copyText(txt, okMsg) {
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(txt).then(() => showToast(okMsg)).catch(() => fallbackCopy(txt, okMsg));
    } else fallbackCopy(txt, okMsg);
  }
  function fallbackCopy(txt, okMsg) {
    const ta = document.createElement("textarea"); ta.value = txt; ta.style.position = "fixed"; ta.style.left = "-9999px";
    document.body.appendChild(ta); ta.select();
    try { document.execCommand("copy"); showToast(okMsg); } catch (e) { showToast("Copy manually"); }
    document.body.removeChild(ta);
  }
  function downloadFile(name, content, mime) {
    const blob = new Blob([content], { type: mime }); const url = URL.createObjectURL(blob);
    const a = document.createElement("a"); a.href = url; a.download = name; document.body.appendChild(a); a.click();
    document.body.removeChild(a); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // Expose fallback helper for inline onerror
  window.__tjThumbFallback = function(img) {
    const fb = img.dataset.fb || "";
    if (fb && img.src !== fb && !img.dataset.triedFb) {
      img.dataset.triedFb = "1";
      img.src = fb;
      return;
    }
    const wrap = img.parentElement;
    img.style.display = "none";
    if (wrap && !wrap.querySelector(".fc-thumb-fallback")) {
      const div = document.createElement("div");
      div.className = "fc-thumb-fallback";
      div.textContent = "Preview unavailable offline — pull via CLI or click Source DOI below.";
      wrap.appendChild(div);
    }
  };

  // Header stats
  const m = DATA.meta;
  document.getElementById("subtitle").textContent =
    `${m.version} · Release ${m.release_tag} · ${m.total_figures.toLocaleString()} CC-BY/CC0 Figures · Thumbnails First, Discipline Clearly Labeled, Source Below`;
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

  const seedPct = ((m.n_seed_caption / Math.max(m.total_figures, 1)) * 100).toFixed(1);
  const protoPct = ((m.n_siglip_proto / Math.max(m.total_figures, 1)) * 100).toFixed(1);
  const refillN = m.n_clean_refill || 0;
  const pNodes = [
    { step: "STEP 1", cls: "bg-slate", name: "OA Discovery", metric: `${m.n_journals} journals`, sub: `${m.n_dois.toLocaleString()} unique DOIs` },
    { step: "STEP 2", cls: "bg-mint", name: "License Guard", metric: "100% CC-BY/CC0", sub: "Article + caption check" },
    { step: "STEP 3", cls: "bg-white", name: "QC & Dedup", metric: "dHash-64 <= 4", sub: "0 flagged sub-assets" },
    { step: "STEP 4", cls: "bg-sky", name: "SigLIP-SO400M", metric: "1,152-d Embed", sub: `${m.n_coarse_archetypes} coarse classes` },
    { step: "STEP 5", cls: "bg-lav", name: "Fine Indexing", metric: `${m.n_fine_archetypes} archetypes`, sub: `${m.n_seed_caption} seed / ${m.n_siglip_proto} proto` },
    { step: "STEP 6", cls: "bg-amber", name: "Centroids", metric: `${m.n_fine_canonical} ★ exemplars`, sub: `${m.n_coarse_canonical} coarse retained` },
    { step: "STEP 7", cls: "bg-coral", name: "Template Map", metric: `${m.n_builtin_templates} Py builders`, sub: `v0.3 shard + OA URL` },
  ];
  document.getElementById("pipelineNodes").innerHTML = pNodes.map(n =>
    `<div class="p-node ${n.cls}"><div class="step">${esc(n.step)}</div><div class="name">${esc(n.name)}</div><div class="metric">${esc(n.metric)}</div><div class="sub">${esc(n.sub)}</div></div>`
  ).join("");
  document.getElementById("provStrip").innerHTML =
    `<span><span class="prov-dot" style="background:var(--mint)"></span><b>seed_caption_siglip</b>: ${m.n_seed_caption.toLocaleString()} (${seedPct}%) — caption + SigLIP prior</span>` +
    `<span><span class="prov-dot" style="background:var(--lav)"></span><b>siglip_prototype</b>: ${m.n_siglip_proto.toLocaleString()} (${protoPct}%) — visual cosine similarity</span>` +
    (refillN ? `<span><span class="prov-dot" style="background:var(--sky)"></span><b>clean_refill</b>: ${refillN.toLocaleString()} — freshly audited OA replacements (caption/heuristic)</span>` : "") +
    `<span><span class="prov-dot" style="background:var(--amber)"></span><b>&#9733; Fine Centroid</b>: closest prototype per (discipline &times; fine archetype)</span>`;

  // Populate selects
  const tplCounts = new Map(), fineCounts = new Map(), coarseCounts = new Map(), discCounts = new Map();
  for (const r of DATA.figures) {
    tplCounts.set(r.tpl, (tplCounts.get(r.tpl) || 0) + 1);
    fineCounts.set(r.fa, (fineCounts.get(r.fa) || 0) + 1);
    coarseCounts.set(r.ct, (coarseCounts.get(r.ct) || 0) + 1);
    discCounts.set(r.d, (discCounts.get(r.d) || 0) + 1);
  }
  function fillSelect(id, map, allLbl) {
    const items = Array.from(map.entries()).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    document.getElementById(id).innerHTML = `<option value="">${esc(allLbl)}</option>` +
      items.map(([k, v]) => `<option value="${esc(k)}">${esc(k)} (${v})</option>`).join("");
  }
  fillSelect("fTemplate", tplCounts, `All templates (${tplCounts.size})`);
  fillSelect("fFine", fineCounts, `All fine archetypes (${fineCounts.size})`);
  fillSelect("fCoarse", coarseCounts, `All coarse classes (${coarseCounts.size})`);

  // Discipline chips (clear human names!)
  const discChipRow = document.getElementById("discChips");
  const allChip = document.createElement("button");
  allChip.className = "chip active"; allChip.dataset.disc = "";
  allChip.innerHTML = `All Disciplines <span class="cnt">${DATA.figures.length}</span>`;
  discChipRow.appendChild(allChip);
  for (const d of DATA.disciplines) {
    const di = DISC_INFO[d] || { label: d, color: "var(--slate)" };
    const b = document.createElement("button");
    b.className = "chip"; b.dataset.disc = d;
    b.innerHTML = `<span class="prov-dot" style="background:${di.color};margin-right:2px;"></span>${esc(di.label)} <span class="cnt">${discCounts.get(d) || 0}</span>`;
    discChipRow.appendChild(b);
  }
  discChipRow.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip"); if (!btn) return;
    state.discipline = btn.dataset.disc || ""; state.page = 1;
    syncDiscChips(); render();
  });
  function syncDiscChips() {
    for (const c of discChipRow.querySelectorAll(".chip")) c.classList.toggle("active", (c.dataset.disc || "") === state.discipline);
    const box = document.getElementById("discExplainer");
    if (state.discipline && DISC_INFO[state.discipline]) {
      const di = DISC_INFO[state.discipline];
      box.classList.add("open");
      box.innerHTML = `<span><b>${esc(di.label)}</b> — ${esc(di.desc)}</span><button class="btn-mini" onclick="document.getElementById('btnReset').click()">Show all</button>`;
    } else {
      box.classList.remove("open"); box.innerHTML = "";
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
        const di = (DISC_INFO[r.d] && DISC_INFO[r.d].label) || "";
        const hay = `${r.id} ${r.d} ${di} ${r.fa} ${r.ct} ${r.tpl} ${r.j} ${r.doi} ${r.cap}`.toLowerCase();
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

  function buildFilterCli() {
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
    if (!ids.length) return "";
    return ids.length <= 15
      ? `python -m corpus_library.fetch_library --ids "${ids.join(",")}" --out corpus_library/downloaded`
      : `python -m corpus_library.fetch_library --ids-file selected_ids.txt --out corpus_library/downloaded`;
  }

  function updateCartBar() {
    const bar = document.getElementById("cartBar"), n = state.selected.size;
    bar.classList.toggle("open", n > 0);
    if (!n) return;
    const shards = new Set(); let oaCnt = 0;
    for (const id of state.selected) { const r = byId.get(id); if (r) { if (r.sr) shards.add(r.sh); else oaCnt++; } }
    document.getElementById("cartInfo").textContent =
      `${n} figure${n === 1 ? "" : "s"} selected (${shards.size} Release shard${shards.size === 1 ? "" : "s"}${oaCnt ? ` + ${oaCnt} direct OA` : ""})` +
      (n > 15 ? " (download selected_ids.txt)" : "");
  }

  let currentFiltered = [];

  function openFigModal(r) {
    const di = DISC_INFO[r.d] || { label: r.d };
    const am = archMeta[r.fa] || {};
    document.getElementById("modalTitle").textContent = `${di.label} · ${humanArchetype(r.fa)}`;
    const imgEl = document.getElementById("modalImg");
    imgEl.src = r.url || `thumbs/${r.d}/${r.id}.webp`;
    imgEl.onerror = function() { this.onerror = null; this.src = `thumbs/${r.d}/${r.id}.webp`; };
    document.getElementById("modalMeta").innerHTML =
      `<div><b>Mapped Python Template:</b> <code>${esc(r.tpl)}</code> &nbsp;|&nbsp; <b>Source:</b> ${esc(r.fsrc)} (${Number(r.fconf).toFixed(2)})</div>` +
      `<div style="margin-top:4px;">${esc(am.description || "")}</div>` +
      `<div style="margin-top:4px;"><b>Caption:</b> ${esc(r.cap || "")}</div>` +
      `<div style="margin-top:6px;"><b>Citation / Origin:</b> ${esc(r.j)} (${r.y}) &middot; ${esc(r.lic)} &middot; <a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener">doi:${esc(r.doi)}</a> &middot; <code>${esc(r.id)}</code></div>`;
    document.getElementById("modalBg").classList.add("open");
  }

  function render() {
    currentFiltered = getFiltered();
    const total = currentFiltered.length;
    const pages = Math.max(1, Math.ceil(total / state.perPage));
    if (state.page > pages) state.page = pages;
    const start = (state.page - 1) * state.perPage;
    const slice = currentFiltered.slice(start, start + state.perPage);

    document.getElementById("filterCli").textContent = buildFilterCli();
    const shards = new Set(currentFiltered.filter(r => r.sr).map(r => r.sh));
    const nOa = currentFiltered.filter(r => !r.sr).length;
    document.getElementById("shardHint").textContent =
      `Matches ${total.toLocaleString()} figure(s) (${shards.size} v0.3 Release shard(s) + ${nOa.toLocaleString()} direct OA URL(s))`;

    const faCount = new Map();
    for (const r of currentFiltered) faCount.set(r.fa, (faCount.get(r.fa) || 0) + 1);
    const topFa = Array.from(faCount.entries()).sort((a, b) => b[1] - a[1]).slice(0, 6);
    const maxCnt = topFa.length ? topFa[0][1] : 1;
    document.getElementById("distHint").textContent = `${faCount.size} active fine type(s)`;
    document.getElementById("distList").innerHTML = topFa.length ? topFa.map(([fa, cnt]) =>
      `<div class="dist-item" data-fa="${esc(fa)}"><span class="d-name">${esc(fa)}</span><span class="d-bar-bg"><span class="d-bar" style="width:${Math.max(2, (cnt / maxCnt) * 100).toFixed(1)}%"></span></span><span class="d-cnt">${cnt}</span></div>`
    ).join("") : `<div style="color:var(--ink-muted);font-size:11.5px;">No matching figures.</div>`;

    document.getElementById("resultsCount").textContent =
      `Showing ${total ? start + 1 : 0}–${Math.min(start + slice.length, total)} of ${total.toLocaleString()} matching figures`;

    const host = document.getElementById("resultsHost");
    if (state.view === "cards") {
      host.innerHTML = `<div class="card-grid">` + slice.map(r => {
        const sel = state.selected.has(r.id);
        const di = DISC_INFO[r.d] || { label: r.d, color: "var(--slate)" };
        const am = archMeta[r.fa] || {};
        const isSeed = r.fsrc === "seed_caption_siglip" || r.fsrc === "seed_caption_clean_refill";
        const srcCls = isSeed ? "tag-src-seed" : "tag-src-proto";
        const srcShort = r.fsrc === "seed_caption_siglip" ? "seed" : (r.fsrc === "seed_caption_clean_refill" ? "refill" : (r.fsrc === "heuristic_clean_refill" ? "heur" : (r.fsrc === "composite_dashboard" ? "comp" : "proto")));
        const sw = (r.pal || []).slice(0, 5).map(h => `<span class="swatch" style="background:${esc(h)}" title="${esc(h)}"></span>`).join("");
        const dlUrl = r.sr
          ? `https://github.com/${esc(m.repo_slug)}/releases/download/${esc(r.sr)}/${esc(r.sh)}`
          : esc(r.url || `https://doi.org/${r.doi}`);
        const dlLbl = r.sr ? esc(r.sh.replace("shard_","").replace(".tar.gz","")) : "OA image";
        const thumbPrimary = `thumbs/${esc(r.d)}/${esc(r.id)}.webp`;
        const thumbFallback = esc(r.turl || r.url || "");
        const capClean = r.cap ? (r.cap.length >= 118 ? r.cap.replace(/\s+\S*$/, "") + "..." : r.cap) : "";
        return `<div class="fig-card${sel ? " selected" : ""}" data-id="${esc(r.id)}">
          <div class="fc-thumb-wrap" data-zoom-id="${esc(r.id)}">
            <img src="${thumbPrimary}" data-fb="${thumbFallback}" referrerpolicy="no-referrer" loading="lazy" alt="${esc(di.label)} - ${esc(r.fa)}" onerror="window.__tjThumbFallback(this)" />
            <label class="fc-pick-float" onclick="event.stopPropagation()">
              <input type="checkbox" class="sel-cb" data-id="${esc(r.id)}" ${sel ? "checked" : ""} /> Pick
            </label>
            ${r.fcanon ? `<span class="fc-star-float" title="Fine canonical centroid">&#9733; Centroid</span>` : ""}
            <span class="fc-ar-float">AR ${Number(r.ar).toFixed(2)} &middot; WB ${(r.wb * 100).toFixed(0)}%</span>
          </div>
          <div class="fc-body">
            <div class="fc-disc-row">
              <span class="fc-disc-pill" style="background:${di.color}" data-set-disc="${esc(r.d)}" title="Filter by ${esc(di.label)}">${esc(di.label)}</span>
              <span class="fc-src-pill ${srcCls}">${esc(srcShort)} ${Number(r.fconf).toFixed(2)}</span>
            </div>
            <div class="fc-arch-title" data-set-fine="${esc(r.fa)}" title="Filter by ${esc(r.fa)}">${esc(humanArchetype(r.fa))}</div>
            ${am.description ? `<div class="fc-arch-desc">${esc(am.description)}</div>` : ""}
            <div class="fc-tpl-row">
              <span style="font-size:10px;color:var(--ink-muted);">Template:</span>
              <span class="tag-tpl" data-set-tpl="${esc(r.tpl)}">${esc(r.tpl)}</span>
            </div>
            ${capClean ? `<div class="fc-cap" title="${esc(r.cap)}">${esc(capClean)}</div>` : ""}
            <div class="fc-source-box">
              <div class="fc-source-line">
                <span><b>${esc(r.j)}</b> (${r.y}) &middot; ${esc(r.lic)}</span>
                <a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener">DOI &nearr;</a>
              </div>
              <div class="fc-foot">
                <span class="swatches">${sw}</span>
                <span style="display:inline-flex;align-items:center;gap:5px;">
                  <button class="btn-mini" data-copy-one="${esc(r.id)}" title="Copy CLI to pull only this figure">pull CLI</button>
                  <a href="${dlUrl}" target="_blank" rel="noopener" class="mono" style="font-size:9.5px;">${dlLbl}</a>
                </span>
              </div>
            </div>
          </div>
        </div>`;
      }).join("") + `</div>`;
    } else {
      host.innerHTML = `<div class="table-wrap"><table>
        <thead><tr>
          <th style="width:28px;"></th><th>Preview</th><th>Discipline</th><th>Fine Archetype</th>
          <th>Template</th><th>Src</th><th>Source Journal (Year)</th><th>Size (AR)</th><th>WB</th><th>Palette</th><th>DOI</th>
        </tr></thead><tbody>` + slice.map(r => {
          const sel = state.selected.has(r.id);
          const di = DISC_INFO[r.d] || { label: r.d };
          const sw = (r.pal || []).slice(0, 4).map(h => `<span class="swatch" style="background:${esc(h)}"></span>`).join("");
          return `<tr class="${sel ? "selected" : ""}">
            <td><input type="checkbox" class="sel-cb" data-id="${esc(r.id)}" ${sel ? "checked" : ""} /></td>
            <td><img class="t-thumb" data-zoom-id="${esc(r.id)}" src="thumbs/${esc(r.d)}/${esc(r.id)}.webp" data-fb="${esc(r.turl || r.url || "")}" referrerpolicy="no-referrer" loading="lazy" onerror="window.__tjThumbFallback(this)" /></td>
            <td><b>${esc(di.label)}</b></td>
            <td style="font-size:10.5px;">${r.fcanon ? "&#9733; " : ""}${esc(humanArchetype(r.fa))}</td>
            <td class="mono" style="font-size:10px;">${esc(r.tpl)}</td>
            <td style="font-size:10px;">${r.fsrc === "seed_caption_siglip" ? "seed" : (r.fsrc === "seed_caption_clean_refill" ? "refill" : (r.fsrc === "heuristic_clean_refill" ? "heur" : "proto"))} ${Number(r.fconf).toFixed(2)}</td>
            <td>${esc(r.j)} (${r.y})</td>
            <td class="mono" style="font-size:10px;">${r.w}&times;${r.h} (${Number(r.ar).toFixed(2)})</td>
            <td class="mono" style="font-size:10px;">${(r.wb * 100).toFixed(0)}%</td>
            <td><span class="swatches">${sw}</span></td>
            <td><a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener">DOI</a></td>
          </tr>`;
        }).join("") + `</tbody></table></div>`;
    }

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

  let searchTimer = null;
  document.getElementById("fSearch").addEventListener("input", (e) => {
    clearTimeout(searchTimer); searchTimer = setTimeout(() => { state.search = e.target.value; state.page = 1; render(); }, 110);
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
    document.getElementById("fWBVal").textContent = `${state.wbMin}%`; state.page = 1; render();
  });
  document.getElementById("fLimit").addEventListener("input", (e) => { state.limit = e.target.value; document.getElementById("filterCli").textContent = buildFilterCli(); });
  document.getElementById("fPerPage").addEventListener("change", (e) => { state.perPage = parseInt(e.target.value, 10) || 24; state.page = 1; render(); });
  document.getElementById("btnDryRunToggle").onclick = (e) => {
    state.dryRun = !state.dryRun; e.target.textContent = state.dryRun ? "Mode: Dry-Run" : "Mode: Fetch";
    document.getElementById("filterCli").textContent = buildFilterCli();
  };
  document.getElementById("btnCopyFilterCli").onclick = () => copyText(document.getElementById("filterCli").textContent, "Filter CLI copied!");
  document.getElementById("btnViewToggle").onclick = (e) => {
    state.view = state.view === "cards" ? "table" : "cards";
    e.target.textContent = state.view === "cards" ? "View: Visual Cards" : "View: Table"; render();
  };
  document.getElementById("btnReset").onclick = () => {
    Object.assign(state, { search: "", discipline: "", template: "", fine: "", coarse: "", sort: "canon_conf", fineCanon: false, coarseCanon: false, source: "", ar: "", wbMin: 0, page: 1 });
    document.getElementById("fSearch").value = ""; document.getElementById("fTemplate").value = "";
    document.getElementById("fFine").value = ""; document.getElementById("fCoarse").value = "";
    document.getElementById("fSort").value = "canon_conf"; document.getElementById("fFineCanon").checked = false;
    document.getElementById("fCoarseCanon").checked = false; document.getElementById("fSource").value = "";
    document.getElementById("fAR").value = ""; document.getElementById("fWB").value = "0";
    document.getElementById("fWBVal").textContent = "0%"; syncDiscChips(); render();
  };
  document.getElementById("distList").addEventListener("click", (e) => {
    const it = e.target.closest(".dist-item"); if (!it) return;
    state.fine = it.dataset.fa; document.getElementById("fFine").value = state.fine; state.page = 1; render();
  });
  document.getElementById("resultsHost").addEventListener("click", (e) => {
    const cb = e.target.closest(".sel-cb");
    if (cb) {
      const id = cb.dataset.id; if (cb.checked) state.selected.add(id); else state.selected.delete(id);
      const card = cb.closest(".fig-card, tr"); if (card) card.classList.toggle("selected", cb.checked);
      updateCartBar(); return;
    }
    const zm = e.target.closest("[data-zoom-id]");
    if (zm) { const r = byId.get(zm.dataset.zoomId); if (r) openFigModal(r); return; }
    const cp = e.target.closest("[data-copy-one]");
    if (cp) { copyText(`python -m corpus_library.fetch_library --ids "${cp.dataset.copyOne}" --out corpus_library/downloaded`, "Copied pull CLI for 1 figure!"); return; }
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

  for (const gc of document.querySelectorAll(".gal-card")) {
    gc.addEventListener("click", () => {
      document.getElementById("modalTitle").textContent = gc.dataset.title || "Gallery";
      const im = document.getElementById("modalImg"); im.onerror = null; im.src = gc.dataset.img;
      document.getElementById("modalMeta").innerHTML = "";
      document.getElementById("modalBg").classList.add("open");
    });
  }
  document.getElementById("modalClose").onclick = () => document.getElementById("modalBg").classList.remove("open");
  document.getElementById("modalBg").addEventListener("click", (e) => { if (e.target.id === "modalBg") document.getElementById("modalBg").classList.remove("open"); });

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
            "sr": r.get("sr", ""),
            "mp": r["mp"],
            "url": r.get("url", ""),
            "turl": _make_oa_thumb_url(r.get("url", "")),
            "cap": r.get("cap", ""),
        }
        for r in figs
    ]

    payload = {
        "meta": {
            "version": cat.get("version", "V4.1"),
            "release_tag": cat["release_tag"],
            "repo_slug": cat["repo_slug"],
            "total_figures": len(slim_figs),
            "n_disciplines": len(cat["disciplines"]),
            "n_journals": len(journals),
            "n_dois": len(dois),
            "n_coarse_archetypes": len(cat["archetypes"]),
            "n_fine_archetypes": len(cat.get("fine_archetypes", cat["archetypes"])),
            "n_builtin_templates": int(tpl_reg.get("n_builtin_templates", len(cat.get("builtin_templates", [])))),
            "n_coarse_canonical": int(cat.get("n_canonical_centroids", 0)),
            "n_fine_canonical": int(cat.get("n_fine_canonical_centroids", 0)),
            "n_seed_caption": int(src_counts.get("seed_caption_siglip", 0)),
            "n_siglip_proto": int(src_counts.get("siglip_prototype", 0)),
            "n_clean_refill": int(src_counts.get("seed_caption_clean_refill", 0) + src_counts.get("heuristic_clean_refill", 0)),
            "n_in_v03_shards": int(cat.get("n_in_v03_shards", 0)),
            "n_direct_oa_only": int(cat.get("n_direct_oa_only", 0)),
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
        f"[EXPLORER V5.0] Built {html_p.name} ({html_p.stat().st_size/1024:.1f} KB) + "
        f"{data_js.name} ({data_js.stat().st_size/(1024*1024):.2f} MiB) for {len(slim_figs)} figures."
    )
    return payload


if __name__ == "__main__":
    build_explorer()
