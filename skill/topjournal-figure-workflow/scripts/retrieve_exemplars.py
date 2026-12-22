"""Retrieve top-K real CC-BY top-journal figure exemplars by discipline, chart type, and query.

Supports both offline TF-IDF retrieval over figure metadata/captions and optional
canonical-exemplar filtering (`--canonical-only`) once Colab's `enriched_metadata.parquet`
is synced into `registry/`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[3]
PARQUET_PATH = ROOT / "registry" / "figures_metadata.parquet"
ENRICHED_PATH = ROOT / "registry" / "enriched_metadata.parquet"

# Bilingual CJK -> English scientific figure lexicon so Chinese queries retrieve top-journal exemplars & templates accurately
CJK_SCIENTIFIC_QUERY_MAP = [
    ("多面板", "multi-panel composite synthesis"),
    ("子图", "multi-panel subplot"),
    ("消融", "ablation waterfall"),
    ("瀑布", "waterfall attribution"),
    ("推理", "inference"),
    ("延迟", "latency runtime"),
    ("帕累托", "pareto efficiency frontier"),
    ("效率前沿", "pareto efficiency frontier trade-off"),
    ("前沿", "frontier trade-off"),
    ("临床", "clinical trial"),
    ("队列", "cohort longitudinal"),
    ("生存曲线", "kaplan meier survival curve"),
    ("生存", "survival hazard"),
    ("风险比", "hazard ratio odds ratio"),
    ("森林图", "forest plot confidence interval"),
    ("三阶段", "three-stage multi-stage"),
    ("多阶段", "multi-stage"),
    ("工作流", "workflow pipeline"),
    ("架构", "architecture schematic"),
    ("原理图", "schematic diagram mechanism"),
    ("流程图", "flowchart workflow diagram"),
    ("深度学习", "deep learning neural network"),
    ("神经网络", "neural network"),
    ("模型", "model benchmark"),
    ("转录组", "transcriptomic rna-seq gene expression"),
    ("基因", "gene genomic expression"),
    ("组学", "omics multi-omics"),
    ("相关性", "correlation"),
    ("矩阵", "matrix confusion"),
    ("热图", "heatmap clustermap"),
    ("聚类", "clustering dendrogram"),
    ("多组", "multi-group comparison"),
    ("给药", "dose treatment drug response"),
    ("剂量", "dose-response"),
    ("小提琴", "violin distribution"),
    ("云雨", "raincloud half-violin boxplot"),
    ("箱线", "boxplot quantile"),
    ("分布", "distribution density"),
    ("配对", "paired difference"),
    ("效应", "effect size treatment"),
    ("差值", "difference delta"),
    ("极坐标", "polar radial"),
    ("雷达", "radar spider multi-metric profile"),
    ("参考环", "polar benchmark reference ring"),
    ("多维", "multi-dimensional multivariate"),
    ("碳通量", "carbon flux climate ecosystem"),
    ("三元", "ternary simplex"),
    ("相图", "phase diagram contour"),
    ("等高线", "contour surface"),
    ("催化", "catalyst electrocatalyst"),
    ("动力学", "reaction kinetics arrhenius"),
    ("散点", "scatter plot"),
    ("回归", "regression fit"),
    ("宏观", "macroeconomic economic"),
    ("政策", "policy intervention"),
    ("双重差分", "difference-in-differences event study"),
    ("事件研究", "event study panel"),
    ("分解", "decomposition attribution"),
    ("量子", "quantum qubit"),
    ("保真度", "fidelity coherence"),
    ("时间序列", "time series temporal"),
    ("时序", "time series trajectory"),
    ("置信带", "confidence band interval ribbon"),
    ("轨迹", "trajectory dynamics curve"),
    ("剪刀差", "scissors gap divergence trajectory ribbon"),
    ("同比", "yoy growth trajectory waterfall"),
    ("增速", "growth rate trajectory margin"),
    ("毛利率", "gross margin trajectory"),
    ("净利率", "net margin trajectory"),
    ("演化", "evolution temporal trajectory"),
    ("趋势", "trend trajectory"),
    ("对比", "comparison contrast benchmark"),
    ("新能源", "renewable energy solar wind"),
    ("电力", "power grid electricity"),
    ("桑基", "sankey alluvial flow"),
    ("流向", "flow network"),
    ("区域对比", "regional bar comparison"),
    ("柱状", "bar chart benchmark"),
    ("折线", "line plot trend"),
    ("火山", "volcano differential expression"),
    ("地图", "geospatial map spatial"),
    ("光谱", "spectrum spectroscopy"),
]


def expand_bilingual_query(query: str) -> str:
    """Append English scientific visualization terms whenever Chinese CJK phrases appear in `query`."""
    q = str(query or "").strip()
    if not any("\u4e00" <= ch <= "\u9fff" for ch in q):
        return q
    extras: List[str] = []
    for zh, en in CJK_SCIENTIFIC_QUERY_MAP:
        if zh in q:
            extras.append(en)
    if not extras:
        extras.append("scientific publication multi-panel figure comparison")
    return f"{q} {' '.join(extras)}"


_CORPUS_CACHE: Dict[tuple, pd.DataFrame] = {}


def load_corpus() -> pd.DataFrame:
    """Load the full 8,000-figure v0.4-clean corpus (cached by file mtime), left-joining SigLIP enrichment columns."""
    p_mt = PARQUET_PATH.stat().st_mtime_ns if PARQUET_PATH.exists() else None
    e_mt = ENRICHED_PATH.stat().st_mtime_ns if ENRICHED_PATH.exists() else None
    cache_key = (p_mt, e_mt)
    if cache_key in _CORPUS_CACHE:
        return _CORPUS_CACHE[cache_key]

    if PARQUET_PATH.exists() and ENRICHED_PATH.exists():
        base_df = pd.read_parquet(PARQUET_PATH)
        enr_df = pd.read_parquet(ENRICHED_PATH)
        extra_cols = [c for c in enr_df.columns if c not in base_df.columns]
        if extra_cols and "figure_id" in base_df.columns and "figure_id" in enr_df.columns:
            merged = base_df.merge(
                enr_df[["figure_id"] + extra_cols].drop_duplicates("figure_id"),
                on="figure_id",
                how="left",
            )
            if "is_canonical_exemplar" in merged.columns:
                merged["is_canonical_exemplar"] = merged["is_canonical_exemplar"].where(
                    merged["is_canonical_exemplar"].notna(), False
                ).astype(bool)
            out_df = merged
        else:
            out_df = base_df if len(base_df) >= len(enr_df) else enr_df
    elif PARQUET_PATH.exists():
        out_df = pd.read_parquet(PARQUET_PATH)
    elif ENRICHED_PATH.exists():
        out_df = pd.read_parquet(ENRICHED_PATH)
    else:
        raise FileNotFoundError(f"Corpus metadata not found at {PARQUET_PATH}")

    _CORPUS_CACHE.clear()
    _CORPUS_CACHE[cache_key] = out_df
    return out_df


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
            tags = " ".join(list(tags)) if tags is not None else ""
        raw_t1 = row.get("chart_type_siglip", "")
        raw_t2 = row.get("chart_type_siglip_top2", "")
        siglip_t = "" if pd.isna(raw_t1) else str(raw_t1)
        siglip_t2 = "" if pd.isna(raw_t2) else str(raw_t2)
        return f"{row.get('discipline','')} {row.get('journal','')} {tags} {siglip_t} {siglip_t2} {row.get('article_title','')} {row.get('caption','')}"

    corpus_text = df.apply(_row_text, axis=1).tolist()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=25000)
    X = vec.fit_transform(corpus_text)
    qv = vec.transform([expand_bilingual_query(query)])
    scores = cosine_similarity(qv, X).ravel()

    # Slight boost for clean white-canvas figures and canonical centroid exemplars (zero FutureWarning)
    w_ratio = pd.to_numeric(df["white_bg_ratio"], errors="coerce").fillna(0.0).to_numpy()
    bonus = np.where(w_ratio >= 0.45, 0.025, 0.0)
    if "is_canonical_exemplar" in df.columns:
        canon_mask = df["is_canonical_exemplar"].where(df["is_canonical_exemplar"].notna(), False).astype(bool).to_numpy()
        bonus = bonus + np.where(canon_mask, 0.04, 0.0)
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
        raw_siglip = row.get("chart_type_siglip", None)
        clean_siglip = None if pd.isna(raw_siglip) else str(raw_siglip)
        raw_canon = row.get("is_canonical_exemplar", False)
        clean_canon = False if pd.isna(raw_canon) else bool(raw_canon)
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
            "chart_type_siglip": clean_siglip,
            "is_canonical_exemplar": clean_canon,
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
