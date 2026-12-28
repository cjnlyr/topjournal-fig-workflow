"""Pre-plot Data Profiler, Chart-Type Advisor & Anti-Pattern Guard.

Inspired by best-practice research plotting skills (`scipilot-figure-skill`,
`nature-figure-craft`, `academic-figure-skill`): think before plotting.
Returns:
- Structured data profile (rows, columns, types, missingness, group counts)
- Active pitfall warnings (e.g., n < 10 hiding raw points behind bars, >6 series legend clutter)
- Recommended chart types WITH rejected alternatives and clear reasons
- Ready-to-fill statistical reporting & AI-disclosure checklist
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def load_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Data file not found: {p}")
    suf = p.suffix.lower()
    if suf in (".csv", ".tsv", ".txt"):
        sep = "\t" if suf == ".tsv" else None
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                return pd.read_csv(p, sep=sep, engine="python" if sep is None else "c", encoding=enc)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(p, sep=sep, engine="python" if sep is None else "c", encoding="latin1")
    if suf == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return pd.DataFrame(raw)
        if isinstance(raw, dict):
            # Pick first list-of-dicts table if nested
            for v in raw.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    return pd.DataFrame(v)
            return pd.DataFrame([raw])
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if suf == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(f"Unsupported data format: {suf}")


def profile_and_advise(df: pd.DataFrame, intent: str = "auto", source_name: str = "") -> Dict[str, Any]:
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    numeric_cols: List[str] = []
    cat_cols: List[str] = []
    missing_summary: Dict[str, int] = {}

    for col in df.columns:
        miss = int(df[col].isna().sum())
        if miss > 0:
            missing_summary[str(col)] = miss
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(str(col))
        else:
            cat_cols.append(str(col))

    min_group_n: Optional[int] = None
    group_col: Optional[str] = None
    group_counts: Dict[str, int] = {}
    if cat_cols:
        # Choose first categorical column with reasonable cardinality (2..20)
        for c in cat_cols:
            nunique = int(df[c].nunique(dropna=True))
            if 2 <= nunique <= 20:
                group_col = c
                vc = df[c].value_counts(dropna=True)
                group_counts = {str(k): int(v) for k, v in vc.items()}
                min_group_n = int(vc.min())
                break

    warnings: List[Dict[str, str]] = []
    if n_rows == 0:
        warnings.append({"code": "EMPTY_DATA", "severity": "high", "message": "Dataset has 0 rows."})
    if missing_summary:
        warnings.append(
            {
                "code": "MISSING_VALUES",
                "severity": "warn",
                "message": f"Missing values detected in {len(missing_summary)} column(s). Never silently bridge gaps with dropna() on line charts.",
            }
        )
    if min_group_n is not None and min_group_n < 10:
        warnings.append(
            {
                "code": "SMALL_N_NO_BAR_ONLY",
                "severity": "high",
                "message": f"Minimum group size is n={min_group_n} (<10) in '{group_col}'. Avoid bar-only mean charts; show individual raw points with mean +/- SD or median/IQR.",
            }
        )
    if len(group_counts) > 6:
        warnings.append(
            {
                "code": "HIGH_CARDINALITY_LEGEND",
                "severity": "warn",
                "message": f"'{group_col}' has {len(group_counts)} groups (>6). Use focus-gray highlighting or facet into small multiples instead of rainbow colors.",
            }
        )
    if len(numeric_cols) >= 2 and n_rows >= 200:
        warnings.append(
            {
                "code": "OVERPLOTTING_RISK",
                "severity": "info",
                "message": f"n={n_rows} rows with {len(numeric_cols)} numeric columns. Consider transparency, hexbin/2D density, or marginal contours.",
            }
        )
    # Zero-inflated count guard: default smooth KDE flattens exact-zero spikes!
    for nc in numeric_cols:
        vals = df[nc].dropna()
        if len(vals) >= 10 and float(vals.min()) >= 0.0:
            z_frac = float((vals == 0).mean())
            if z_frac >= 0.25:
                warnings.append(
                    {
                        "code": "ZERO_INFLATED_NO_DEFAULT_KDE",
                        "severity": "warn",
                        "message": f"Column '{nc}' has {z_frac*100:.0f}% exact zeros (>=25%). Avoid default smooth KDE (it flattens zero spikes); use discrete grouped bars or a bootstrap histogram.",
                    }
                )
                break

    # Intent inference
    eff_intent = intent.lower().strip()
    if eff_intent == "auto":
        if group_col and numeric_cols:
            eff_intent = "comparison"
        elif len(numeric_cols) >= 2 and any(
            k in c.lower()
            for c in numeric_cols
            for k in (
                "time", "year", "step", "epoch", "day", "month", "week", "date", "x",
                "时间", "年份", "年度", "日期", "步数", "轮次", "天数", "月份", "周次", "周期",
            )
        ):
            eff_intent = "trend"
        elif len(numeric_cols) >= 2:
            eff_intent = "relationship"
        else:
            eff_intent = "distribution"

    recommendations: List[Dict[str, str]] = []
    rejected: List[Dict[str, str]] = []

    if eff_intent == "comparison":
        if min_group_n is not None and min_group_n < 10:
            recommendations.append(
                {
                    "chart": "bar_dot_delta",
                    "studio_type": "bar_dot_delta",
                    "reason": f"Small group size (min n={min_group_n}): plot raw points with mean +/- SD ticks and explicit n labels.",
                }
            )
            rejected.append(
                {
                    "chart": "plain_bar_chart",
                    "reason": "Bar-only plots hide small-sample skew, outliers, and n<10 variance (Weissgerber et al. / Nature Methods guidance).",
                }
            )
        else:
            recommendations.append(
                {
                    "chart": "grouped_comparison",
                    "studio_type": "grouped_comparison",
                    "reason": "Clear side-by-side comparison across groups with error bars and optional raw-point overlay.",
                }
            )
        recommendations.append(
            {
                "chart": "dot_ci_forest",
                "studio_type": "dot_ci_forest",
                "reason": "High data-ink ratio dot-and-interval view makes effect magnitude and uncertainty effortless to scan.",
            }
        )
        rejected.append(
            {
                "chart": "pie_or_3d_bar",
                "reason": "Angles and 3D perspective distort quantitative comparison.",
            }
        )
    elif eff_intent == "trend":
        recommendations.append(
            {
                "chart": "trajectory_focus_grey",
                "studio_type": "trajectory_focus_grey",
                "reason": "Highlight the focal series in one accent color while muting background series to neutral gray; direct end-of-line labels replace legends.",
            }
        )
        rejected.append(
            {
                "chart": "dual_y_axis_twinx",
                "reason": "Dual y-axes invite spurious visual correlations; split into vertically stacked shared-x panels instead.",
            }
        )
    elif eff_intent == "relationship":
        recommendations.append(
            {
                "chart": "scatter_ols",
                "studio_type": "scatter_ols",
                "reason": "Shows raw paired observations with regression fit and uncertainty; reveals clusters and outliers.",
            }
        )
        rejected.append(
            {
                "chart": "binned_line_of_means",
                "reason": "Collapsing continuous x into bins hides spread and heteroscedasticity.",
            }
        )
    else:
        recommendations.append(
            {
                "chart": "bar_dot_delta",
                "studio_type": "bar_dot_delta",
                "reason": "Shows individual distribution directly with summary central tendency and spread.",
            }
        )
        rejected.append(
            {
                "chart": "dynamite_bar_sem",
                "reason": "Bar height + SEM exaggerates certainty relative to actual sample dispersion (SD/IQR).",
            }
        )

    stats_checklist = [
        f"Report exact sample size (n={n_rows} total" + (f", min group n={min_group_n}" if min_group_n is not None else "") + ") and experimental unit.",
        "State central tendency and dispersion explicitly (mean +/- SD preferred over SEM unless estimating population mean precision).",
        "Name the statistical test, two-sided vs. one-sided assumption, and multiple-comparison correction.",
        "Verify every bar chart starts at 0 baseline, or use a dot/interval plot instead.",
        "Confirm palette passes grayscale print check and red-green CVD separation (redundant marker shapes/dashes).",
        "AI-disclosure note: declare any AI assistance used for plotting code or layout review per target journal policy.",
    ]

    return {
        "source": source_name,
        "intent": eff_intent,
        "profile": {
            "rows": n_rows,
            "cols": n_cols,
            "numeric_cols": numeric_cols,
            "categorical_cols": cat_cols,
            "group_col": group_col,
            "group_counts": group_counts,
            "min_group_n": min_group_n,
            "missing_counts": missing_summary,
        },
        "warnings": warnings,
        "recommendations": recommendations,
        "rejected": rejected,
        "stats_checklist": stats_checklist,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-plot data profiler and chart-type advisor.")
    parser.add_argument("data", help="Path to CSV, TSV, JSON, Excel, or Parquet file.")
    parser.add_argument("--intent", default="auto", choices=["auto", "comparison", "trend", "relationship", "distribution"])
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    try:
        df = load_table(args.data)
        report = profile_and_advise(df, intent=args.intent, source_name=Path(args.data).name)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return 0

    prof = report["profile"]
    print(f"Data Advisor Report — {report['source']} (intent: {report['intent']})")
    print(f"  Shape: {prof['rows']} rows x {prof['cols']} cols | numeric={prof['numeric_cols']} | cat={prof['categorical_cols']}")
    if prof["group_col"]:
        print(f"  Primary group '{prof['group_col']}': min_n={prof['min_group_n']} counts={prof['group_counts']}")
    if report["warnings"]:
        print("  Warnings:")
        for w in report["warnings"]:
            print(f"    [{w['severity'].upper()}] {w['code']}: {w['message']}")
    print("  Recommended:")
    for r in report["recommendations"]:
        print(f"    + {r['chart']}: {r['reason']}")
    print("  Rejected alternatives:")
    for r in report["rejected"]:
        print(f"    - {r['chart']}: {r['reason']}")
    print("  Pre-submission stats & disclosure checklist:")
    for item in report["stats_checklist"]:
        print(f"    [ ] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
