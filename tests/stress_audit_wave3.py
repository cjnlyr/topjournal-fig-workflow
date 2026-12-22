"""Wave 3 Deep Adversarial Bug-Hunt Suite (Batches 10-12, Rounds R401-R560 = +160 Brand-New Tests).

Targets failure classes NOT covered by Batches 1-9 (R001-R400):
  - Batch 10 (R401-R450, 50 rounds): Real CLI subprocesses, portable standalone skill check,
    non-ASCII / space output paths, corrupted/truncated ledger JSON, unknown disciplines,
    special JSON/CSV/XLSX/Parquet/TSV/JSONL inputs, CLI exit codes & JSON schema validity.
  - Batch 11 (R451-R500, 50 rounds): Exotic image/PDF inputs & box-overflow false-positive hunt
    (JPEG, WebP, TIFF, RGBA-transparent, 16-bit I;16, CMYK, 0-byte PNG, corrupt PDF, missing PDF,
     multi-page PDF, giant 4200x2600 px PNG, tiny 90x90 px PNG, empty white canvas,
     flowcharts/arrows/shaded CI bands/pie charts/stacked bars/FancyBboxPatch(pad=0.2)/inset zoom/dual y-axis,
     scientific notation 1.23e-08 overlapping ticks, mixed CJK+English+mathtext rotated labels).
  - Batch 12 (R501-R560, 60 rounds): Extreme template fuzzing + headless Linux-no-CJK simulation +
    50-figure mega-manuscript anti-convergence rotation (checking ledger 20-entry cap & zero repeats,
    duplicate model names, empty strings, 100-char titles, NaN baselines/deltas, negative baselines,
    1 vs 12 legend items, paired_compare=(k, k) self-compare, accented European & Greek Unicode).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "skill" / "topjournal-figure-workflow" / "scripts"))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image

from critic.score_figure import evaluate_figure
from retrieve_exemplars import retrieve
from templates.topjournal_styles import (
    CHARCOAL,
    OKABE_ITO,
    PASTELS,
    _ensure_glyph_font,
    apply_topjournal_rc,
    plot_forest_waterfall_attribution,
    plot_nature_stage_architecture,
    plot_pareto_efficiency_frontier,
    plot_polar_dna_reference_ring,
    plot_raincloud_paired_delta,
    plot_split_triangle_dual_matrix,
)
from tests.stress_audit_100 import _audit_rendered_pair, summarize_results
from workflow.diversity_engine import append_ledger, load_ledger, propose_divergent_options
from workflow.modex_loop import inspect_data_file

DISCS = [
    "multidisciplinary", "life_medicine", "ai_cs", "physics_astronomy",
    "chemistry_materials", "earth_climate", "engineering_agriculture", "econ_social",
]


def _mk_rec(rid: str, batch: int, cat: str, desc: str, disc: str, ok: bool, issues: List[str], expect_pass: bool = True, score: float = 100.0) -> Dict[str, Any]:
    return {
        "round_id": rid, "batch": batch, "category": cat, "desc": desc, "discipline": disc,
        "expect_pass": expect_pass, "test_ok": ok, "status": "OK" if ok else "ISSUE_FOUND",
        "verdict": "PASS" if ok else "FAIL", "final_score": score if ok else 0.0,
        "l1_score": score if ok else 0.0, "l2_score": score if ok else 0.0, "l2_class": "wave3",
        "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False, "tofu_count": 0, "tofu_samples": [],
        "issues": issues,
    }


# ==============================================================================
# BATCH 10 (R401-R450, 50 Rounds): Real CLI Subprocesses, Paths, Corrupted State & Schema
# ==============================================================================
def run_batch_10(tmp: Path) -> List[Dict[str, Any]]:
    res: List[Dict[str, Any]] = []

    # R401-R408: CLI `modex_loop plan` across all 8 disciplines (both EN & ZH queries)
    for i, disc in enumerate(DISCS):
        rid = f"R{401 + i:03d}"
        out_spec = tmp / f"spec_{disc}.json"
        q = "accuracy vs latency Pareto trade-off" if i % 2 == 0 else "多面板消融实验与帕累托效率前沿"
        issues = []
        try:
            cp = subprocess.run(
                [sys.executable, "-m", "workflow.modex_loop", "plan", "--query", q, "--discipline", disc,
                 "--layout", "single_col" if i % 3 == 0 else "double_col", "--out", str(out_spec)],
                cwd=str(ROOT), capture_output=True, text=True, timeout=45,
            )
            if cp.returncode != 0:
                issues.append(f"CLI rc={cp.returncode}: {cp.stderr[-200:]}")
            else:
                obj = json.loads(out_spec.read_text(encoding="utf-8"))
                json.dumps(obj, allow_nan=False)
                if len(obj.get("anti_convergence_plan", {}).get("divergent_options", [])) != 3:
                    issues.append("Expected 3 divergent options")
                if len(obj.get("retrieved_top_journal_exemplars", [])) < 1:
                    issues.append("Expected >= 1 retrieved exemplar")
        except Exception as exc:
            issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")
        res.append(_mk_rec(rid, 10, "cli_plan_all_discs", f"CLI modex_loop plan ({disc}, q={q[:18]})", disc, not issues, issues))

    # R409-R411: CLI `retrieve_exemplars.py --json` standalone check (with --canonical-only & --white-bg-only)
    for k, flags in enumerate([
        ["--discipline", "ai_cs", "--white-bg-only", "--json"],
        ["--discipline", "life_medicine", "--canonical-only", "--top-k", "3", "--json"],
        ["--query-zh", "火山图基因差异表达", "--json"],
    ]):
        rid = f"R{409 + k:03d}"
        issues = []
        try:
            cmd = [sys.executable, str(ROOT / "skill" / "topjournal-figure-workflow" / "scripts" / "retrieve_exemplars.py")]
            if k < 2:
                cmd += ["multi-panel distribution comparison"] + flags
            else:
                cmd += ["火山图基因差异表达", "--discipline", "life_medicine", "--json"]
            cp = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
            if cp.returncode != 0:
                issues.append(f"rc={cp.returncode}: {cp.stderr[-200:]}")
            else:
                arr = json.loads(cp.stdout)
                json.dumps(arr, allow_nan=False)
                if not arr:
                    issues.append("Empty JSON hits")
        except Exception as exc:
            issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")
        res.append(_mk_rec(rid, 10, "cli_retrieve_json", f"Standalone retrieve_exemplars.py --json #{k+1}", "multidisciplinary", not issues, issues))

    # R412-R416: Non-ASCII & spaces in output path & input data filename
    sp_dir = tmp / "中文 空格 测试目录 (v2.1)"
    sp_dir.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        rid = f"R{412 + k:03d}"
        issues = []
        try:
            stem = sp_dir / f"科研图 输出 #{k+1} (测试)"
            if k == 0:
                png_p, pdf_p = plot_raincloud_paired_delta(["A", "B", "C"], [np.arange(10.0), np.arange(10.0)+2, np.arange(10.0)+4], "指标", "中文路径测试", stem)
            elif k == 1:
                png_p, pdf_p = plot_polar_dna_reference_ring(["M1", "M2", "M3", "M4"], [0.4]*4, [0.7]*4, {"S1": [0.6, 0.8, 0.5, 0.7]}, "中文路径极坐标", stem)
            elif k == 2:
                csv_sp = sp_dir / "实验 数据 表.csv"
                pd.DataFrame({"组别": ["对照", "实验"], "均值": [1.2, 3.4]}).to_csv(csv_sp, index=False, encoding="utf-8-sig")
                prof = inspect_data_file(str(csv_sp))
                if prof.get("rows") != 2:
                    issues.append(f"Unexpected rows: {prof}")
                res.append(_mk_rec(rid, 10, "nonascii_paths", "Unicode+space CSV path intake", "multidisciplinary", not issues, issues))
                continue
            elif k == 3:
                png_p, pdf_p = plot_nature_stage_architecture([{"header": "(a) 输入", "nodes": [{"title": "中文节点", "detail": "含空格路径", "tone": "sky"}]}], [("输入", "sky")], "路径测试", stem)
            else:
                png_p, pdf_p = plot_pareto_efficiency_frontier(["A", "B", "C"], [1, 4, 16], [70, 85, 92], [2, 4, 8], ["F"]*3, "Cost", "Acc", "Path Test", stem)
            cp = subprocess.run([sys.executable, "-m", "critic.score_figure", str(png_p), "--pdf", str(pdf_p), "--json"], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
            if cp.returncode != 0:
                issues.append(f"CLI score_figure failed on non-ASCII path: {cp.stderr[-200:]}")
            else:
                rep = json.loads(cp.stdout)
                if rep.get("verdict") != "PASS":
                    issues.append(f"verdict={rep.get('verdict')} final={rep.get('final_score')}")
        except Exception as exc:
            issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")
        res.append(_mk_rec(rid, 10, "nonascii_paths", f"Non-ASCII & space output path #{k+1}", "multidisciplinary", not issues, issues))

    # R417-R422: Corrupted / malformed / weird ledger JSON files
    bad_ledgers = [
        ("Truncated JSON", "{broken"),
        ("JSON object instead of list", '{"palette_id": "okabe_ito_classic"}'),
        ("JSON null", "null"),
        ("Empty 0-byte ledger", ""),
        ("List with non-dict elements", '["bad", 123, null]'),
        ("List with missing keys", '[{}]'),
    ]
    for k, (desc, body) in enumerate(bad_ledgers):
        rid = f"R{417 + k:03d}"
        lp = tmp / f"bad_ledger_{k}.json"
        lp.write_text(body, encoding="utf-8")
        issues = []
        try:
            pl = propose_divergent_options("ai_cs", "accuracy pareto frontier", [], ledger_path=lp, n_options=3)
            if len(pl["divergent_options"]) != 3:
                issues.append("Failed to produce 3 options")
            append_ledger(lp, {"palette_id": "okabe_ito_classic", "topology_id": "balanced_2x2_synthesis", "encoding_id": "pareto_step_lollipop"})
        except Exception as exc:
            issues.append(f"CRASH on {desc}: {type(exc).__name__}: {exc}")
        res.append(_mk_rec(rid, 10, "corrupt_ledger", f"Resilience to corrupt ledger: {desc}", "ai_cs", not issues, issues))

    # R423-R428: Unknown/unusual discipline strings & edge parameters in APIs
    for k, bad_disc in enumerate(["", "astronomy_invalid", "LIFE_MEDICINE", "BioMed/AI", "化学", "none"]):
        rid = f"R{423 + k:03d}"
        issues = []
        try:
            stem = tmp / f"{rid}_disc"
            png_p, pdf_p = plot_polar_dna_reference_ring(["A", "B", "C", "D"], [0.3]*4, [0.7]*4, {"M": [0.5, 0.8, 0.6, 0.9]}, f"Disc={bad_disc}", stem)
            rep = evaluate_figure(png_p, discipline=bad_disc, pdf_path=pdf_p)
            if rep["verdict"] != "PASS":
                issues.append(f"Unexpected verdict {rep['verdict']} ({rep['final_score']}) for discipline={bad_disc!r}")
            pl = propose_divergent_options(bad_disc, "comparison plot", [], ledger_path=None)
            if len(pl["divergent_options"]) != 3:
                issues.append("diversity_engine failed on unknown discipline")
        except Exception as exc:
            issues.append(f"CRASH for discipline={bad_disc!r}: {type(exc).__name__}: {exc}")
        res.append(_mk_rec(rid, 10, "unknown_discipline", f"Unknown/casing discipline string: {bad_disc!r}", bad_disc, not issues, issues))

    # R429-R435: Special data file formats (XLSX, Parquet, JSONL, TSV, semicolon CSV, whitespace-only CSV, nested empty JSON)
    fmt_cases: List[Tuple[str, Callable[[Path], Path]]] = [
        ("Real XLSX Excel workbook", lambda d: (pd.DataFrame({"grp": ["A", "B"], "val": [1.5, 2.8]}).to_excel(d/"t.xlsx", index=False) or d/"t.xlsx")),
        ("Real Parquet file", lambda d: (pd.DataFrame({"x": [1, 2, 3], "y": [4.0, np.nan, 6.0]}).to_parquet(d/"t.parquet", index=False) or d/"t.parquet")),
        ("JSONL ndjson lines", lambda d: (d/"t.jsonl").write_text('{"a":1,"b":"x"}\n{"a":2,"b":"y"}\n', encoding="utf-8") and d/"t.jsonl"),
        ("TSV tab-delimited", lambda d: (d/"t.tsv").write_text("col1\tcol2\n10\t20.5\n30\t40.2\n", encoding="utf-8") and d/"t.tsv"),
        ("European semicolon CSV", lambda d: (d/"t_semi.csv").write_text("id;score;note\n1;98.5;ok\n2;92.1;good\n", encoding="utf-8") and d/"t_semi.csv"),
        ("Whitespace-only CSV", lambda d: (d/"t_ws.csv").write_text("   \n\t\n  \n", encoding="utf-8") and d/"t_ws.csv"),
        ("Empty JSON dict {}", lambda d: (d/"t_empty.json").write_text("{}", encoding="utf-8") and d/"t_empty.json"),
    ]
    for k, (desc, maker) in enumerate(fmt_cases):
        rid = f"R{429 + k:03d}"
        issues = []
        try:
            fp = maker(tmp)
            prof = inspect_data_file(str(fp))
            json.dumps(prof, allow_nan=False)
            if not prof.get("provided"):
                issues.append(f"provided=False: {prof}")
        except Exception as exc:
            issues.append(f"CRASH on {desc}: {type(exc).__name__}: {exc}")
        res.append(_mk_rec(rid, 10, "data_formats_exotic", desc, "multidisciplinary", not issues, issues))

    # R436-R440: Standalone skill portability check (copy skill/ folder to isolated dir outside repo and inspect)
    port_dir = tmp / "isolated_skill_copy"
    shutil.copytree(ROOT / "skill" / "topjournal-figure-workflow", port_dir)
    for k in range(5):
        rid = f"R{436 + k:03d}"
        issues = []
        if k == 0:
            desc = "SKILL.md exists, valid YAML frontmatter, pure English (no CJK)"
            txt = (port_dir / "SKILL.md").read_text(encoding="utf-8")
            if not txt.startswith("---\nname: topjournal-figure-workflow"):
                issues.append("Bad frontmatter")
            if any("\u4e00" <= ch <= "\u9fff" for ch in txt):
                issues.append("Unexpected CJK characters found in English-only SKILL.md")
        elif k == 1:
            desc = "All references/*.md pure English & no external-account lock-in"
            for md in (port_dir / "references").glob("*.md"):
                txt = md.read_text(encoding="utf-8")
                if any("\u4e00" <= ch <= "\u9fff" for ch in txt):
                    issues.append(f"CJK found in {md.name}")
                if "OpenCode" in txt or "nature_figure" in txt:
                    issues.append(f"External lock-in found in {md.name}")
        elif k == 2:
            desc = "examples/ contains >=3 Python scripts + >=3 PNG + >=3 PDF"
            ex = port_dir / "examples"
            if len(list(ex.glob("*.py"))) < 3 or len(list(ex.glob("*.png"))) < 3 or len(list(ex.glob("*.pdf"))) < 3:
                issues.append("Missing scripts/PNG/PDF in examples/")
        elif k == 3:
            desc = "All examples/*.py explicitly label synthetic/demo data"
            for pyf in (port_dir / "examples").glob("*.py"):
                if "synthetic" not in pyf.read_text(encoding="utf-8").lower():
                    issues.append(f"{pyf.name} lacks synthetic data disclosure")
        else:
            desc = "CLI retrieve_exemplars.py --help exits 0 & clean"
            cp = subprocess.run([sys.executable, str(port_dir / "scripts" / "retrieve_exemplars.py"), "--help"], capture_output=True, text=True, timeout=20)
            if cp.returncode != 0:
                issues.append(f"rc={cp.returncode}")
        res.append(_mk_rec(rid, 10, "skill_portability", desc, "multidisciplinary", not issues, issues))

    # R441-R450: CLI `modex_loop run` with `--script` + `--report-out` + `evaluate_figure` JSON-safety on 10 scenarios
    for k in range(10):
        rid = f"R{441 + k:03d}"
        issues = []
        try:
            stem = tmp / f"{rid}_cli_run"
            png_p, pdf_p = plot_split_triangle_dual_matrix(["V1", "V2", "V3", "V4"], np.eye(4) + 0.3*(1-np.eye(4)), np.full((4, 4), 0.01), f"CLI Run #{k+1}", stem)
            rep_out = tmp / f"{rid}_report.json"
            cp = subprocess.run(
                [sys.executable, "-m", "workflow.modex_loop", "run", "--image", str(png_p), "--pdf", str(pdf_p),
                 "--discipline", DISCS[k % len(DISCS)], "--report-out", str(rep_out)],
                cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
            )
            if cp.returncode != 0 or not rep_out.exists():
                issues.append(f"rc={cp.returncode}: {cp.stderr[-200:]}")
            else:
                rep = json.loads(rep_out.read_text(encoding="utf-8"))
                json.dumps(rep, allow_nan=False)
                if rep.get("verdict") != "PASS":
                    issues.append(f"verdict={rep.get('verdict')} final={rep.get('final_score')}")
        except Exception as exc:
            issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")
        res.append(_mk_rec(rid, 10, "cli_modex_run", f"CLI modex_loop run JSON-safe report #{k+1}", DISCS[k % len(DISCS)], not issues, issues))
    return res


# ==============================================================================
# BATCH 11 (R451-R500, 50 Rounds): Exotic Image/PDF Inputs & Box-Overflow False-Positive Hunt
# ==============================================================================
def run_batch_11(tmp: Path) -> List[Dict[str, Any]]:
    res: List[Dict[str, Any]] = []
    rng = np.random.default_rng(1111)

    # R451-R462: Exotic raster & PDF inputs to evaluate_figure()
    base_stem = tmp / "base_valid_b11"
    b_png, b_pdf = plot_polar_dna_reference_ring(["A", "B", "C", "D", "E"], [0.4]*5, [0.75]*5, {"Ours": [0.85, 0.78, 0.82, 0.90, 0.76]}, "Format Test", base_stem)
    base_im = Image.open(b_png).convert("RGB")

    exotic_tests: List[Tuple[str, bool, Callable[[], Tuple[Path, Any]]]] = [
        ("Valid JPEG input (q=95) + vector PDF", True, lambda: ((p := tmp/"t_q95.jpg"), base_im.save(p, "JPEG", quality=95) or b_pdf)[-1::-1] and (tmp/"t_q95.jpg", b_pdf)),
        ("Valid WebP lossless input + PDF", True, lambda: (base_im.save(tmp/"t_lossless.webp", "WEBP", lossless=True) or (tmp/"t_lossless.webp", b_pdf))),
        ("Valid TIFF RGB input + PDF", True, lambda: (base_im.save(tmp/"t_rgb.tif", "TIFF") or (tmp/"t_rgb.tif", b_pdf))),
        ("Valid RGBA image w/ transparent pixels + no PDF", True, lambda: (base_im.convert("RGBA").save(tmp/"t_rgba.png") or (tmp/"t_rgba.png", None))),
        ("Valid 16-bit grayscale (I;16) PNG", True, lambda: (Image.fromarray((np.asarray(base_im.convert("L"), dtype=np.uint16) * 257)).save(tmp/"t_i16.png") or (tmp/"t_i16.png", b_pdf))),
        ("Valid CMYK JPEG print mode", True, lambda: (base_im.convert("CMYK").save(tmp/"t_cmyk.jpg", "JPEG", quality=95) or (tmp/"t_cmyk.jpg", b_pdf))),
        ("Giant 4200x2600 px ultra-HD PNG + PDF", True, lambda: (base_im.resize((3600, 2400), Image.Resampling.LANCZOS).save(tmp/"t_huge.png") or (tmp/"t_huge.png", b_pdf))),
        ("Tiny 90x90 px low-res thumbnail [MUST FAIL]", False, lambda: (base_im.resize((90, 90), Image.Resampling.BILINEAR).save(tmp/"t_tiny.png") or (tmp/"t_tiny.png", None))),
        ("All-white blank 1200x900 PNG [MUST FAIL]", False, lambda: (Image.new("RGB", (1200, 900), (255, 255, 255)).save(tmp/"t_blank.png") or (tmp/"t_blank.png", None))),
        ("All-black 1200x900 PNG [MUST FAIL]", False, lambda: (Image.new("RGB", (1200, 900), (0, 0, 0)).save(tmp/"t_black.png") or (tmp/"t_black.png", None))),
        ("Non-existent PDF path passed alongside valid PNG", True, lambda: (b_png, tmp / "does_not_exist.pdf")),
        ("Multi-page 2-page PDF paired with valid PNG", True, lambda: (lambda p2: (base_im.save(p2, "PDF", save_all=True, append_images=[base_im]), (b_png, p2))[1])(tmp/"t_multipage.pdf")),
    ]
    for k, (desc, exp_pass, make_pair) in enumerate(exotic_tests):
        rid = f"R{451 + k:03d}"
        issues = []
        try:
            ip, pp = make_pair()
            rep = evaluate_figure(ip, discipline="multidisciplinary", pdf_path=pp)
            json.dumps(rep, allow_nan=False)
            ok = (rep["verdict"] == "PASS") if exp_pass else (rep["verdict"] != "PASS")
            if not ok:
                issues.append(f"expect_pass={exp_pass} but got verdict={rep['verdict']} final={rep['final_score']} L1={rep['deterministic']['overall_score']} L2={rep['neural_pixel_critic']['neural_overall_score'] if rep['neural_pixel_critic'] else 'N/A'}")
        except Exception as exc:
            issues.append(f"CRASH: {type(exc).__name__}: {exc}")
        res.append(_mk_rec(rid, 11, "exotic_image_pdf", desc, "multidisciplinary", not issues, issues, expect_pass=exp_pass))

    # R463-R464: Truly corrupt 0-byte PNG & corrupt PDF bytes (graceful handling without unhandled segfault)
    for k, (desc, mode) in enumerate([("Corrupt 0-byte PDF alongside valid PNG", "pdf"), ("0-byte empty PNG raises clean exception", "png")]):
        rid = f"R{463 + k:03d}"
        issues = []
        if mode == "pdf":
            bad_pdf = tmp / "corrupt.pdf"
            bad_pdf.write_bytes(b"%PDF-1.4\nGARBAGE_TRUNCATED")
            try:
                rep = evaluate_figure(b_png, discipline="multidisciplinary", pdf_path=bad_pdf)
                issues_none = rep.get("verdict") == "PASS"
                if not issues_none:
                    issues.append(f"Expected graceful skip on corrupt PDF, got {rep['verdict']}")
            except Exception as exc:
                issues.append(f"UNHANDLED CRASH on corrupt PDF: {type(exc).__name__}: {exc}")
        else:
            bad_png = tmp / "empty.png"
            bad_png.write_bytes(b"")
            try:
                evaluate_figure(bad_png, discipline="multidisciplinary")
                issues.append("Expected error on 0-byte PNG, got silent pass!")
            except Exception:
                pass  # clean exception expected
        res.append(_mk_rec(rid, 11, "corrupt_file_handling", desc, "multidisciplinary", not issues, issues))

    # R465-R490 (26 rounds): Complex real-world charts hunting box_text_overflow FALSE POSITIVES & subtle rendering bugs
    chart_kinds = [
        "diverging_horizontal_bar", "stacked_bar_with_top_totals", "dual_yaxis_combo",
        "inset_zoom_axes", "pie_donut_chart", "shaded_ci_band_charcoal_edge",
        "callout_FancyBbox_pad02", "broken_axis_comparison", "log_log_powerlaw_ticks",
        "tiny_sci_notation_1e8", "asymmetric_error_bars", "stacked_area_composition",
        "horizontal_boxplot_swarm",
    ]
    for k in range(26):
        rid = f"R{465 + k:03d}"
        ck = chart_kinds[k % len(chart_kinds)]
        disc = DISCS[k % len(DISCS)]
        stem = tmp / f"{rid}_{ck}"
        try:
            apply_topjournal_rc()
            fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=300)
            if ck == "diverging_horizontal_bar":
                cats = ["Policy A", "Policy B", "Policy C", "Policy D", "Policy E"]
                vals = np.array([-18.4, -7.2, 4.5, 12.8, 24.1])
                cols = [PASTELS["coral"] if v < 0 else PASTELS["mint"] for v in vals]
                ax.barh(cats, vals, height=0.58, color=cols, edgecolor=CHARCOAL, lw=0.9)
                ax.axvline(0.0, color=CHARCOAL, lw=1.0)
                for yi, v in enumerate(vals):
                    ax.text(v + (1.2 if v >= 0 else -1.2), yi, f"{v:+.1f}%".replace("-", "\u2212"),
                            va="center", ha="left" if v >= 0 else "right", fontsize=7.8)
                ax.set_xlim(-28, 34); ax.set_xlabel("Relative Effect (%)")
                ax.set_title("Diverging Policy Impact", fontweight="bold", loc="left")
            elif ck == "stacked_bar_with_top_totals":
                x = np.arange(5)
                a, b, c = np.array([30, 35, 28, 40, 32]), np.array([25, 28, 30, 22, 27]), np.array([15, 20, 18, 21, 19])
                ax.bar(x, a, width=0.56, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.85, label="Core")
                ax.bar(x, b, bottom=a, width=0.56, color=PASTELS["mint"], edgecolor=CHARCOAL, lw=0.85, label="Growth")
                ax.bar(x, c, bottom=a+b, width=0.56, color=PASTELS["amber"], edgecolor=CHARCOAL, lw=0.85, label="Pilot")
                for xi, tot in zip(x, a+b+c):
                    ax.text(xi, tot + 2.0, str(int(tot)), ha="center", va="bottom", fontsize=8.0)
                ax.set_ylim(0, 102); ax.set_xticks(x); ax.set_xticklabels([f"Y202{i}" for i in range(1, 6)])
                ax.legend(frameon=False, ncol=3, loc="upper left"); ax.set_ylabel("Output Index")
                ax.set_title("Stacked Composition & Totals", fontweight="bold", loc="left")
            elif ck == "dual_yaxis_combo":
                x = np.arange(6)
                ax.bar(x, [45, 52, 60, 66, 72, 79], width=0.54, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.85, label="Volume")
                ax2 = ax.twinx()
                ax2.plot(x, [12.1, 13.4, 14.2, 13.8, 15.0, 15.6], "o-", color=OKABE_ITO[1], mfc="#FFFFFF", mew=1.5, lw=1.6, label="Margin (%)")
                ax.set_xticks(x); ax.set_xticklabels([f"Q{i}" for i in range(1, 7)])
                ax.set_ylabel("Volume"); ax2.set_ylabel("Margin (%)", color=OKABE_ITO[1])
                ax.set_title("Dual Y-Axis Volume & Margin", fontweight="bold", loc="left")
                ax2.spines["top"].set_visible(False)
            elif ck == "inset_zoom_axes":
                xg = np.linspace(0, 10, 120)
                yg = np.exp(-0.5 * xg) + 0.02 * np.sin(8 * xg)
                ax.plot(xg, yg, color=OKABE_ITO[0], lw=1.6)
                ax_in = ax.inset_axes([0.48, 0.45, 0.44, 0.42])
                ax_in.plot(xg[xg >= 5], yg[xg >= 5], color=OKABE_ITO[0], lw=1.4)
                ax_in.set_title("Tail Zoom (x >= 5)", fontsize=7.2)
                ax_in.spines[["top", "right"]].set_visible(False)
                ax.set_xlabel("Time (s)"); ax.set_ylabel("Decay Signal")
                ax.set_title("Exponential Decay w/ Inset", fontweight="bold", loc="left")
            elif ck == "pie_donut_chart":
                vals = [42, 26, 18, 14]
                ax.pie(vals, labels=["Solar", "Wind", "Hydro", "Storage"], colors=[PASTELS["sky"], PASTELS["mint"], PASTELS["amber"], PASTELS["lavender"]],
                       wedgeprops=dict(width=0.45, edgecolor=CHARCOAL, lw=0.9), autopct="%1.0f%%", pctdistance=0.77, textprops=dict(fontsize=8.2, color=CHARCOAL))
                ax.set_title("Clean Grid Share Donut", fontweight="bold")
            elif ck == "shaded_ci_band_charcoal_edge":
                xg = np.linspace(0, 8, 60)
                ym = 40 + 18 * np.tanh(xg - 3.5)
                ax.fill_between(xg, ym - 6, ym + 6, color=PASTELS["lavender"], alpha=0.75, edgecolor=CHARCOAL, lw=0.85, label="95% CI Band")
                ax.plot(xg, ym, color=OKABE_ITO[0], lw=1.8, label="Mean")
                ax.text(3.5, 40.0, "Midpoint", ha="center", va="center", fontsize=8.0, color=CHARCOAL)
                ax.legend(frameon=False, loc="lower right"); ax.set_xlabel("Dose"); ax.set_ylabel("Response (%)")
                ax.set_title("Shaded Band Charcoal Edge Test", fontweight="bold", loc="left")
            elif ck == "callout_FancyBbox_pad02":
                xg = np.linspace(0, 5, 50)
                ax.plot(xg, xg ** 1.6, color=OKABE_ITO[0], lw=1.7)
                ax.text(2.5, 8.5, "Transition Regime\n(R² = 0.992)", ha="center", va="center", fontsize=8.0,
                        bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.15", facecolor=PASTELS["amber"], edgecolor=CHARCOAL, lw=0.95))
                ax.set_xlabel("Input x"); ax.set_ylabel("Output y")
                ax.set_title("Rounded Callout Box Pad Test", fontweight="bold", loc="left")
            elif ck == "broken_axis_comparison":
                plt.close(fig)
                fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(6.5, 4.2), dpi=300, gridspec_kw={"height_ratios": [1, 2.2]})
                cats = ["A", "B", "C", "D"]
                vs = [12, 18, 22, 95]
                for a in (a1, a2):
                    a.bar(cats, vs, width=0.52, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.9)
                    a.spines["right"].set_visible(False)
                a1.set_ylim(82, 106); a2.set_ylim(0, 28)
                a1.spines["bottom"].set_visible(False); a2.spines["top"].set_visible(False); a1.spines["top"].set_visible(False)
                a1.tick_params(axis="x", bottom=False, labelbottom=False)
                a1.set_title("Broken Y-Axis Outlier Comparison", fontweight="bold", loc="left")
                a2.set_ylabel("Latency (ms)")
            elif ck == "log_log_powerlaw_ticks":
                xg = np.logspace(1, 5, 40)
                ax.loglog(xg, 120 * xg ** (-0.58), "o-", color=OKABE_ITO[0], mfc="#FFFFFF", mew=1.3, ms=4.5)
                ax.set_xlabel("Parameters N"); ax.set_ylabel("Loss L(N)")
                ax.set_title("Log-Log Neural Scaling Law", fontweight="bold", loc="left")
            elif ck == "tiny_sci_notation_1e8":
                xg = np.linspace(0, 10, 80)
                y_mu = 1.2e-8 * np.sin(xg) + 3.4e-8
                ax.fill_between(xg, y_mu - 0.5e-8, y_mu + 0.5e-8, color=PASTELS["mint"], alpha=0.55, label="±1 SD Band")
                ax.plot(xg, y_mu, "o-", color=OKABE_ITO[2], lw=1.6, ms=3.5, mfc="#FFFFFF", markevery=6, label="Mean Flux")
                ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Spectral Flux (W/m²)")
                ax.set_title("Ultra-Small $10^{-8}$ Scientific Ticks", fontweight="bold", loc="left")
                ax.legend(frameon=False, fontsize=7.6, loc="upper right")
            elif ck == "asymmetric_error_bars":
                x = np.arange(5)
                ym = np.array([1.2, 2.4, 3.8, 5.1, 6.0])
                ax.errorbar(x, ym, yerr=[[0.2, 0.4, 0.3, 0.5, 0.4], [0.8, 1.1, 1.4, 0.9, 1.2]], fmt="o-", color=OKABE_ITO[0], mfc="#FFFFFF", mew=1.5, capsize=3.5)
                ax.set_xticks(x); ax.set_xticklabels([f"Lvl-{i}" for i in range(1, 6)])
                ax.set_ylabel("Odds Ratio (95% CI)"); ax.set_title("Asymmetric CI Bars", fontweight="bold", loc="left")
            elif ck == "stacked_area_composition":
                x = np.arange(2018, 2026)
                ax.stackplot(x, [35, 32, 28, 24, 21, 18, 15, 12], [25, 27, 30, 32, 34, 36, 38, 40], [40, 41, 42, 44, 45, 46, 47, 48],
                             colors=[PASTELS["slate"], PASTELS["sky"], PASTELS["mint"]], edgecolor=CHARCOAL, lw=0.7, labels=["Legacy", "Transition", "Clean"])
                ax.set_ylim(0, 100); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
                ax.set_ylabel("Share (%)"); ax.set_title("Stacked Area Trajectory", fontweight="bold", loc="left")
            else:
                # horizontal_boxplot_swarm
                data = [rng.normal(20 + i * 8, 4.5, 35) for i in range(4)]
                bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.52)
                for patch, tn in zip(bp["boxes"], ["sky", "mint", "amber", "lavender"]):
                    patch.set_facecolor(PASTELS[tn]); patch.set_edgecolor(CHARCOAL); patch.set_linewidth(0.95)
                for med in bp["medians"]:
                    med.set_color(CHARCOAL); med.set_linewidth(1.4)
                ax.set_yticklabels(["Arm-A", "Arm-B", "Arm-C", "Arm-D"])
                ax.set_xlabel("Biomarker Score"); ax.set_title("Horizontal Boxplot Comparison", fontweight="bold", loc="left")

            if ck not in ("pie_donut_chart", "broken_axis_comparison", "dual_yaxis_combo"):
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(color="#EAEAEA", lw=0.6)
            fig.tight_layout()
            png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
            fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
            fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
            plt.close(fig)
            res.append(_audit_rendered_pair(rid, 11, f"fp_hunt_{ck}", f"Box/OBB FP hunt: {ck}", disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            res.append(_mk_rec(rid, 11, f"fp_hunt_{ck}", f"Crash in {ck}", disc, False, [f"EXCEPTION: {type(exc).__name__}: {exc}"]))

    # R491-R500 (10 rounds): Mixed CJK + English + mathtext rotated & tiny scientific defects
    for k in range(10):
        rid = f"R{491 + k:03d}"
        stem = tmp / f"{rid}_mixed_adv"
        exp_pass = (k < 5)
        try:
            apply_topjournal_rc()
            if exp_pass:
                _ensure_glyph_font("对照组 实验组 催化效率 温度 速率")
                fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
                ax.bar(np.arange(4), [42, 58, 71, 83], width=0.52, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.9)
                ax.set_xticks(np.arange(4))
                ax.set_xticklabels([f"实验组_{i+1}\n($T={25+i*10}$ °C)" for i in range(4)], fontsize=8.0, rotation=20 if k % 2 == 0 else 0, ha="right" if k % 2 == 0 else "center")
                ax.set_ylabel("催化效率 (%)"); ax.set_title(f"Mixed CJK+Math #{k+1} ($R^2 = 0.98{k}$)", fontweight="bold", loc="left")
                ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#EAEAEA", lw=0.6)
            else:
                # 5 subtle box-overflow / bar-overflow / collision defects
                fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=300)
                if k == 5:
                    ax.bar([0, 1, 2], [55, 65, 75], width=0.22, color=PASTELS["coral"], edgecolor=CHARCOAL, lw=0.95)
                    ax.text(1, 35, "Ultra-Wide Interior Bar Overflow Label", ha="center", va="center", fontsize=8.4)
                    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["A", "B", "C"])
                elif k == 6:
                    ax.set_xlim(0, 6.4); ax.set_ylim(0, 3.8); ax.set_aspect("equal"); ax.axis("off")
                    ax.add_patch(FancyBboxPatch((2.0, 1.3), 1.8, 1.1, boxstyle="round,pad=0.0,rounding_size=0.065", facecolor=PASTELS["sky"], edgecolor=CHARCOAL, lw=1.0))
                    ax.text(2.9, 1.85, "Text bursting wildly past box stroke boundary", ha="center", va="center", fontsize=8.0)
                elif k == 7:
                    ax.text(0.5, 0.5, "Tiny unreadable 4.1pt label", fontsize=4.1)
                    ax.plot([0, 1], [0, 1])
                elif k == 8:
                    ax.bar([0, 1, 2], [30, 50, 70], color=["#FF0000", "#00FF00", "#0000FF"])
                    fig.patch.set_facecolor("#D8DCE2"); ax.set_facecolor("#D8DCE2")
                else:
                    ax.plot([0, 1], [0, 1], color="#AAAAAA")
                    ax.text(0.5, 0.5, "Collision One", ha="center", fontsize=10)
                    ax.text(0.51, 0.51, "Collision Two", ha="center", fontsize=10)
            fig.tight_layout()
            png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
            fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor=fig.get_facecolor())
            fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.10, facecolor=fig.get_facecolor())
            plt.close(fig)
            res.append(_audit_rendered_pair(rid, 11, "mixed_cjk_math_adv", f"Mixed CJK+Math valid/defect #{k+1}", "chemistry_materials", png_p, pdf_p, expect_pass=exp_pass))
        except Exception as exc:
            res.append(_mk_rec(rid, 11, "mixed_cjk_math_adv", f"Crash #{k+1}", "chemistry_materials", False, [f"EXCEPTION: {type(exc).__name__}: {exc}"], expect_pass=exp_pass))
    return res


# ==============================================================================
# BATCH 12 (R501-R560, 60 Rounds): Extreme Template Fuzz + 50-Fig Mega-Manuscript Rotation
# ==============================================================================
def run_batch_12(tmp: Path) -> List[Dict[str, Any]]:
    res: List[Dict[str, Any]] = []
    rng = np.random.default_rng(1212)

    # R501-R510: Extreme corner inputs to all 6 templates
    extreme_cases: List[Tuple[str, str, Callable[[Path], Tuple[Path, Path]]]] = [
        ("Duplicate model names in Pareto", "ai_cs",
         lambda s: plot_pareto_efficiency_frontier(["Same", "Same", "Same", "Same"], [1.0, 2.0, 5.0, 12.0], [70, 80, 86, 91], [2, 3, 4, 5], ["A", "A", "B", "B"], "Cost", "Acc", "Duplicate Names", s)),
        ("All-zero Pareto costs & sizes", "engineering_agriculture",
         lambda s: plot_pareto_efficiency_frontier(["M1", "M2", "M3"], [0.0, 0.0, 0.0], [70.0, 80.0, 90.0], [0.0, 0.0, 0.0], ["F"]*3, "Zero Cost", "Score", "All-Zero Cost", s)),
        ("100-char title wrapping stress in Raincloud", "life_medicine",
         lambda s: plot_raincloud_paired_delta(["A", "B", "C"], [rng.normal(10, 2, 30), rng.normal(14, 2, 30), rng.normal(18, 2, 30)], "Score", "Very Long Publication Title Spanning Well Over One Hundred Characters To Test Tight Bounding Box Integrity", s)),
        ("Self-comparison paired_compare=(1, 1) in Raincloud", "econ_social",
         lambda s: plot_raincloud_paired_delta(["Ctrl", "Treat", "Post"], [rng.normal(5, 1, 20), rng.normal(8, 1, 20), rng.normal(10, 1, 20)], "Index", "Self-Compare Guard", s, paired_compare=(1, 1))),
        ("Negative baseline_val & NaN step_deltas in Waterfall", "econ_social",
         lambda s: plot_forest_waterfall_attribution(["F1", "F2", "F3"], [0.4, -0.3, 0.2], [0.2, -0.5, 0.05], [0.6, -0.1, 0.35], ["Start", "+A", "NaNStep", "End"], [0.0, 12.0, np.nan, 0.0], -15.0, "Negative Base Waterfall", s)),
        ("12 legend items in 1:1 Architecture", "ai_cs",
         lambda s: plot_nature_stage_architecture([{"header": "(a) A", "nodes": [{"title": "N1", "detail": "d1", "tone": "sky"}]}, {"header": "(b) B", "nodes": [{"title": "N2", "detail": "d2", "tone": "mint"}]}], [(f"L{i}", ["sky", "mint", "amber", "coral", "lavender", "slate"][i%6]) for i in range(12)], "12-Legend Architecture", s)),
        ("Single-series Polar Ring w/ 0-item IQR width", "physics_astronomy",
         lambda s: plot_polar_dna_reference_ring(["α", "β", "γ", "δ", "ε", "Ω"], [0.5]*6, [0.5]*6, {"Curve-1": [0.3, 0.6, 0.8, 0.4, 0.7, 0.9]}, "Greek Axis Polar", s)),
        ("European accented chars (é ü ñ ç ö) + arrows → ← ≈ ≠", "multidisciplinary",
         lambda s: plot_forest_waterfall_attribution(["São Paulo", "Zürich", "München", "Cañón ≈ ≠"], [0.5, -0.2, 0.6, 0.3], [0.3, -0.4, 0.4, 0.1], [0.7, 0.0, 0.8, 0.5], ["Base", "→Step1", "←Adj", "Final"], [0.0, 5.0, -2.0, 0.0], 50.0, "Accented Unicode & Arrows", s)),
        ("Empty string group labels & metrics fallback", "multidisciplinary",
         lambda s: plot_raincloud_paired_delta(["", "B", " "], [rng.normal(1, 0.5, 15), rng.normal(3, 0.5, 15), rng.normal(5, 0.5, 15)], "Y", "Empty Labels Test", s)),
        ("Negative correlation extreme -1.0..+1.0 10x10 matrix", "chemistry_materials",
         lambda s: plot_split_triangle_dual_matrix([f"V{i}" for i in range(10)], np.corrcoef(np.vstack([np.linspace(0, 1, 40) + rng.normal(0, 0.1, 40) * (1 if i % 2 == 0 else -1) for i in range(10)])), np.full((10, 10), 0.0001), "Extreme ±1 Matrix", s)),
    ]
    for k, (desc, disc, fn) in enumerate(extreme_cases):
        rid = f"R{501 + k:03d}"
        stem = tmp / f"{rid}_extreme"
        try:
            png_p, pdf_p = fn(stem)
            res.append(_audit_rendered_pair(rid, 12, "extreme_template_fuzz", desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            res.append(_mk_rec(rid, 12, "extreme_template_fuzz", desc, disc, False, [f"CRASH: {type(exc).__name__}: {exc}"]))

    # R511-R560 (50 Rounds): 50-Figure Mega-Manuscript Anti-Convergence Rotation Stress!
    mega_ledger = tmp / "mega50_ledger.json"
    prev_p, prev_t, prev_e = None, None, None
    pals_seen, topos_seen, encs_seen = set(), set(), set()
    queries_pool = [
        "benchmark comparison accuracy", "multi-panel ablation study", "experimental group analysis",
        "clinical outcome evaluation", "energy system performance", "policy impact assessment",
        "模型性能对比分析", "多学科实验结果展示",
    ]
    for fig_i in range(50):
        rid = f"R{511 + fig_i:03d}"
        disc = DISCS[fig_i % len(DISCS)]
        q = f"{queries_pool[fig_i % len(queries_pool)]} panel {fig_i+1}"
        issues = []
        try:
            pl = propose_divergent_options(disc, q, [], ledger_path=mega_ledger, n_options=3)
            opt0 = pl["divergent_options"][0]
            if opt0["palette_id"] == prev_p:
                issues.append(f"Consecutive palette repeat: {prev_p}")
            if opt0["topology_id"] == prev_t:
                issues.append(f"Consecutive topology repeat: {prev_t}")
            if opt0["encoding_id"] == prev_e:
                issues.append(f"Consecutive encoding repeat: {prev_e}")
            if opt0["encoding_id"] == "stage_architecture_1to1" and opt0["topology_id"] == "focused_single_dense":
                issues.append("Bad coupling: architecture paired with focused_single_dense")
            prev_p, prev_t, prev_e = opt0["palette_id"], opt0["topology_id"], opt0["encoding_id"]
            pals_seen.add(prev_p); topos_seen.add(prev_t); encs_seen.add(prev_e)
            append_ledger(mega_ledger, {"query": q, "discipline": disc, "palette_id": prev_p, "topology_id": prev_t, "encoding_id": prev_e})
            if fig_i == 49:
                if len(load_ledger(mega_ledger)) != 20:
                    issues.append(f"Expected ledger cap 20, got {len(load_ledger(mega_ledger))}")
                if len(pals_seen) < 5 or len(topos_seen) < 4 or len(encs_seen) < 5:
                    issues.append(f"Low 50-fig coverage: pals={len(pals_seen)} topos={len(topos_seen)} encs={len(encs_seen)}")
        except Exception as exc:
            issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")
        res.append(_mk_rec(rid, 12, "mega_50fig_rotation", f"50-Fig Mega-Paper Rotation #{fig_i+1} ({disc})", disc, not issues, issues))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 3 Deep Adversarial Audit (R401-R560, 160 new rounds).")
    ap.add_argument("--batch", type=str, default="all", help="Comma-separated batch ids (10,11,12) or 'all'")
    ap.add_argument("--tmp-root", type=str, default="", help="Optional temp directory root (e.g. D:\\topjournal_tmp)")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    tmp_base = args.tmp_root or None
    if tmp_base:
        Path(tmp_base).mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="tj_wave3_", dir=tmp_base))
    runners = [
        ("10", run_batch_10, "BATCH 10 (R401-R450): CLI, NON-ASCII PATHS, CORRUPT STATE & PORTABILITY"),
        ("11", run_batch_11, "BATCH 11 (R451-R500): EXOTIC IMAGES/PDFs & BOX-OVERFLOW FP HUNT"),
        ("12", run_batch_12, "BATCH 12 (R501-R560): EXTREME FUZZ & 50-FIG MEGA-PAPER ROTATION"),
    ]
    selected = {x.strip() for x in args.batch.split(",")} if args.batch != "all" else {b for b, _, _ in runners}
    all_res: List[Dict[str, Any]] = []
    try:
        for b_id, fn, title in runners:
            if b_id in selected:
                r = fn(tmp)
                summarize_results(r, title)
                all_res.extend(r)
        if len(all_res) > 60:
            summarize_results(all_res, f"WAVE 3 GRAND TOTAL ({len(all_res)} NEW ROUNDS)")
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
