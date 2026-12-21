"""Retrieve top-K real CC-BY top-journal figure exemplars by discipline, chart type, and query.

Supports both offline TF-IDF retrieval over figure metadata/captions and optional
canonical-exemplar filtering (`--canonical-only`) once Colab's `enriched_metadata.parquet`
is synced into `registry/`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[3]
PARQUET_PATH = ROOT / "registry" / "figures_metadata.parquet"
ENRICHED_PATH = ROOT / "registry" / "enriched_metadata.parquet"


def load_corpus() -> pd.DataFrame:
    if ENRICHED_PATH.exists():
        return pd.read_parquet(ENRICHED_PATH)
    if PARQUET_PATH.exists():
        return pd.read_parquet(PARQUET_PATH)
    raise FileNotFoundError(f"Corpus metadata not found at {PARQUET_PATH}")


def retrieve(
    query: str,
    discipline: Optional[str] = None,
    chart_tag: Optional[str] = None,
    white_bg_only: bool = False,
    canonical_only: bool = False,
    top_k: int = 5,
) -> List[dict]:
    df = load_corpus().copy()
    if discipline:
        df = df[df["discipline"].str.lower() == discipline.lower()]
    if white_bg_only and "is_dark_bg" in df.columns:
        df = df[~df["is_dark_bg"]]
    if canonical_only and "is_canonical_exemplar" in df.columns:
        sub = df[df["is_canonical_exemplar"] == True]  # noqa: E712
        if not sub.empty:
            df = sub
    if chart_tag:
        col = "chart_type_siglip" if "chart_type_siglip" in df.columns else "chart_tags_heuristic"
        mask = df[col].apply(
            lambda v: chart_tag.lower() in (v.lower() if isinstance(v, str) else " ".join(list(v)).lower())
        )
        if mask.any():
            df = df[mask]
    if df.empty:
        return []

    def _row_text(row) -> str:
        tags = row.get("chart_tags_heuristic", [])
        if not isinstance(tags, str):
            tags = " ".join(list(tags))
        siglip_t = row.get("chart_type_siglip", "") or ""
        siglip_t2 = row.get("chart_type_siglip_top2", "") or ""
        return f"{row.get('discipline','')} {row.get('journal','')} {tags} {siglip_t} {siglip_t2} {row.get('article_title','')} {row.get('caption','')}"

    corpus_text = df.apply(_row_text, axis=1).tolist()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=25000)
    X = vec.fit_transform(corpus_text)
    qv = vec.transform([query])
    scores = cosine_similarity(qv, X).ravel()

    # Slight boost for clean white-canvas figures and canonical centroid exemplars
    bonus = np.where(df["white_bg_ratio"].fillna(0) >= 0.45, 0.025, 0.0)
    if "is_canonical_exemplar" in df.columns:
        bonus = bonus + np.where(df["is_canonical_exemplar"].fillna(False), 0.04, 0.0)
    final = scores + bonus
    top_idx = np.argsort(-final)[:top_k]

    out = []
    for i in top_idx:
        row = df.iloc[int(i)]
        pal = row.get("dominant_hex_palette", [])
        if not isinstance(pal, list):
            pal = list(pal)
        tags = row.get("chart_tags_heuristic", [])
        if not isinstance(tags, list):
            tags = list(tags)
        out.append({
            "score": round(float(final[i]), 4),
            "figure_id": row["figure_id"],
            "discipline": row["discipline"],
            "journal": row["journal"],
            "year": int(row["year"]),
            "doi": row["doi"],
            "license_spdx": row["license_spdx"],
            "fig_label": row["fig_label"],
            "width_x_height": f"{int(row['width'])}x{int(row['height'])}",
            "aspect_ratio": float(row["aspect_ratio"]),
            "white_bg_ratio": float(row["white_bg_ratio"]),
            "dominant_hex_palette": pal,
            "chart_tags": tags,
            "chart_type_siglip": row.get("chart_type_siglip", None),
            "is_canonical_exemplar": bool(row.get("is_canonical_exemplar", False)),
            "caption_preview": str(row["caption"])[:280],
            "image_source_url": row["image_source_url"],
            "release_download_url": row["release_download_url"],
            "member_path": row["member_path"],
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrieve real CC-BY top-journal figure exemplars.")
    ap.add_argument("query", type=str, help="Natural language description of your figure")
    ap.add_argument("--discipline", type=str, default=None)
    ap.add_argument("--chart-tag", type=str, default=None)
    ap.add_argument("--white-bg-only", action="store_true")
    ap.add_argument("--canonical-only", action="store_true")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    hits = retrieve(args.query, args.discipline, args.chart_tag, args.white_bg_only, args.canonical_only, args.top_k)
    if args.json:
        print(json.dumps(hits, indent=2, ensure_ascii=False))
        return
    for rank, h in enumerate(hits, 1):
        star = " ★CANONICAL" if h["is_canonical_exemplar"] else ""
        print(f"#{rank} [{h['score']}]{star} {h['journal']} ({h['year']}) · {h['discipline']} · {h['license_spdx']}")
        print(f"   ID: {h['figure_id']} | Size: {h['width_x_height']} (AR {h['aspect_ratio']}) | WhiteBG: {h['white_bg_ratio']:.2f}")
        print(f"   Palette: {', '.join(h['dominant_hex_palette'][:5])}")
        print(f"   Tags: {', '.join(h['chart_tags'])} | SigLIP: {h['chart_type_siglip']}")
        print(f"   Caption: {h['caption_preview']}...")
        print(f"   Source: {h['image_source_url']}\n")


if __name__ == "__main__":
    main()
