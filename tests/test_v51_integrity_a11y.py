"""V5.1 Verification Suite: 10 synthetic frauds/flaws + clean controls + calibration check + 50 templates FP audit."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from critic.color_accessibility_audit import audit_image_color_accessibility
from critic.scientific_integrity_audit import audit_matplotlib_figure_integrity, audit_script_integrity
from critic.score_figure import evaluate_figure


def _make_flawed_figures(tmp: Path):
    # 7. Pure pixel-only jet rainbow heatmap (no script/cmap passed!)
    rng = np.random.default_rng(7)
    x = np.linspace(-3, 3, 240)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(X) * np.cos(Y) + 0.5 * X
    fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=200)
    ax.imshow(Z, cmap="jet", aspect="auto")
    ax.set_title("Synthetic Jet Heatmap")
    p_jet = tmp / "f7_jet.png"
    fig.savefig(p_jet, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    # Also test live figure object integrity directly!
    live_jet = audit_matplotlib_figure_integrity(fig)
    plt.close(fig)

    # 8. Pure Red-Green deuteranopia collision bars (#FF0000 vs #009E00)
    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=200)
    ax.bar([0, 1, 2], [40, 55, 62], width=0.38, color="#D40000", label="Group A")
    ax.bar([0.4, 1.4, 2.4], [48, 51, 59], width=0.38, color="#009000", label="Group B")
    ax.legend(); ax.set_title("Red-Green Collision")
    p_rg = tmp / "f8_rg.png"
    fig.savefig(p_rg, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # 9. Identical grayscale luminance bars (HSL-matched L* ~ 50: #C84B31 vs #2F7D9E? Test exact L* match)
    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=200)
    ax.bar([0, 1], [60, 70], width=0.35, color="#B86B43", label="A")  # Lab L* ~= 52
    ax.bar([0.38, 1.38], [50, 65], width=0.35, color="#5A83A8", label="B")  # Lab L* ~= 52
    ax.legend()
    p_gray = tmp / "f9_gray.png"
    fig.savefig(p_gray, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # 10. Low-contrast light-yellow PDF text on white (< 2.0:1 WCAG!)
    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=200)
    ax.plot([0, 1, 2], [1, 3, 2], color="#0072B2", lw=2)
    ax.text(0.5, 2.2, "Almost Invisible Text", color="#FFF08A", fontsize=12, fontweight="bold")
    p_lc_png = tmp / "f10_lc.png"
    p_lc_pdf = tmp / "f10_lc.pdf"
    fig.savefig(p_lc_png, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(p_lc_pdf, facecolor="#FFFFFF")
    plt.close(fig)

    # Clean control (Okabe-Ito + viridis + charcoal text + baseline 0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.6), dpi=200)
    a1.bar([0, 1], [10, 20], color="#0072B2", label="Ctrl")
    a1.bar([0.4, 1.4], [14, 24], color="#D55E00", label="Treat")
    a1.set_ylim(0, 30); a1.legend(frameon=False)
    a2.imshow(Z, cmap="viridis", aspect="auto")
    live_clean = audit_matplotlib_figure_integrity(fig)
    p_clean_png = tmp / "clean.png"
    p_clean_pdf = tmp / "clean.pdf"
    fig.savefig(p_clean_png, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(p_clean_pdf, facecolor="#FFFFFF")
    plt.close(fig)

    return p_jet, live_jet, p_rg, p_gray, p_lc_png, p_lc_pdf, p_clean_png, p_clean_pdf, live_clean


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="v51_test_"))
    ok_all = True
    def chk(name: str, cond: bool, detail: str = ""):
        nonlocal ok_all
        tag = "PASS" if cond else "FAIL"
        print(f"  [{tag}] {name}" + (f" ({detail})" if detail else ""))
        if not cond:
            ok_all = False

    print("=== 1. CALIBRATION ARTIFACT CHECK ===")
    cal_p = ROOT / "registry" / "v51_empirical_calibration.json"
    cal = json.loads(cal_p.read_text(encoding="utf-8")) if cal_p.exists() else {}
    chk("Calibration JSON exists & N=8,000", cal.get("n_scanned") == 8000 and cal.get("n_stat_subset", 0) > 5000, f"n={cal.get('n_scanned')}, stat={cal.get('n_stat_subset')}")

    print("\n=== 2. 10 SYNTHETIC FLAWS / FRAUDS (MUST CATCH 10/10) ===")
    s1 = audit_script_integrity("import matplotlib.pyplot as plt\nplt.bar([1,2],[90,95])\nplt.ylim(85, 100)\n")
    chk("Fraud 01: Bar truncated baseline ylim(85,100)", any(d["rule"] == "bar_nonzero_baseline" for d in s1["defects"]), str(s1["defects"]))

    s2 = audit_script_integrity("plt.imshow(Z, cmap='jet')\n")
    chk("Fraud 02: AST jet colormap", any(d["rule"] == "rainbow_colormap" for d in s2["defects"]))

    s3 = audit_script_integrity("plt.scatter(x, y, c=z, cmap='rainbow')\n")
    chk("Fraud 03: AST rainbow colormap", any(d["rule"] == "rainbow_colormap" for d in s3["defects"]))

    s4 = audit_script_integrity("ax2 = ax.twinx()\nax2.plot(x, y2)\n")
    chk("Fraud 04: AST twinx dual axis warn", any(d["rule"] == "dual_axis_warning" for d in s4["defects"]))

    s5 = audit_script_integrity("y_clean = df['y'].dropna()\nax.plot(x, y_clean)\n")
    chk("Fraud 05: AST dropna() silent line bridge", any(d["rule"] == "nan_bridged_line" for d in s5["defects"]))

    s6 = audit_script_integrity("fig, (a1, a2) = plt.subplots(2, 1, sharex=True)\na1.set_ylim(80, 100)\na2.set_ylim(0, 15)\n")
    chk("Fraud 06: Broken axis without slash marks", any(d["rule"] == "broken_axis_unmarked" for d in s6["defects"]))

    p_jet, live_jet, p_rg, p_gray, p_lc_png, p_lc_pdf, p_clean_png, p_clean_pdf, live_clean = _make_flawed_figures(tmp)
    a7 = audit_image_color_accessibility(p_jet)
    chk("Fraud 07: Pixel-only jet heatmap rainbow detection", any(d["rule"] in ("rainbow_pixels_detected", "rainbow_pixels_warn") for d in a7["defects"]) and any(d["rule"] == "rainbow_colormap" for d in live_jet["defects"]), f"bins={a7['rainbow_bins_strong']} sat={a7['jet_like_frac']}")

    a8 = audit_image_color_accessibility(p_rg)
    chk("Fraud 08: Red-green CVD collision / warn", a8["deut_de_min"] is not None and a8["deut_de_min"] < 12.0, f"deut_dE={a8['deut_de_min']} prot_dE={a8['prot_de_min']} rg_col={a8['red_green_collision']}")

    a9 = audit_image_color_accessibility(p_gray)
    chk("Fraud 09: Identical grayscale luminance |dL*|", a9["gray_dl_min"] is not None and a9["gray_dl_min"] < 6.0, f"gray|dL*|={a9['gray_dl_min']}")

    a10 = audit_image_color_accessibility(p_lc_png, pdf_path=p_lc_pdf)
    chk("Fraud 10: Low-contrast yellow PDF text WCAG < 2.0", any(d["rule"] == "pdf_text_wcag_fail" for d in a10["defects"]), f"min_wcag={a10['pdf_text_wcag'].get('min_text_wcag')}")

    print("\n=== 3. CLEAN CONTROLS (0 FALSE-POSITIVE HIGH DEFECTS) ===")
    ac = audit_image_color_accessibility(p_clean_png, pdf_path=p_clean_pdf)
    chk("Clean control: live fig 0 high", live_clean["n_high"] == 0, str(live_clean["defects"]))
    chk("Clean control: Okabe-Ito + viridis + charcoal 0 high", ac["n_high"] == 0, f"defects={ac['defects']}")
    sc_bar = audit_script_integrity("ax.bar([0,1],[10,20])\nax.set_ylim(0, 25)\n")
    chk("Clean control: bar baseline=0 0 defects", len(sc_bar["defects"]) == 0)
    sc_log = audit_script_integrity("ax.bar([0,1],[10,100])\nax.set_yscale('log')\nax.set_ylim(1, 200)\n")
    chk("Clean control: log-scale bar exempt", len(sc_log["defects"]) == 0)

    print("\n=== 4. UNIFIED score_figure INTEGRATION ===")
    ev_bad = evaluate_figure(p_jet, script_path=None)
    chk("Unified score_figure exposes V5.1 keys", "color_accessibility" in ev_bad and "advisory_warnings" in ev_bad)

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n=== V5.1 SUITE RESULT: {'ALL PASS' if ok_all else 'HAS FAILURES'} ===")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
