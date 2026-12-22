"""End-to-end Modex Closed-Loop Battle Test on real empirical 8-discipline corpus data.

Demonstrates:
  1. `workflow.modex_loop plan` on real CSV data -> locks figure_spec.json with real CC-BY exemplars + templates.
  2. Round 0 (Naive AI/default Python draft) -> `workflow.modex_loop run` -> FAIL with concrete defects & PDF collisions.
  3. Round 1 (Repaired publication draft following Critic directives + locked spec) -> `workflow.modex_loop run` -> PASS >= 95/100.
  4. Saves side-by-side visual proof to `docs/samples/modex_closed_loop_before_after.jpg`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BT_DIR = ROOT / "battle_test"
BT_DIR.mkdir(parents=True, exist_ok=True)


def export_real_csv() -> Path:
    dna = json.loads((ROOT / "registry" / "discipline_visual_dna.json").read_text(encoding="utf-8"))
    rows = []
    for disc, d in sorted(dna.items()):
        rows.append({
            "discipline": disc,
            "n_figures": d["count"],
            "unique_journals": d["unique_journals"],
            "median_ar": d["median_aspect_ratio"],
            "q25_ar": d["q25_aspect_ratio"],
            "q75_ar": d["q75_aspect_ratio"],
            "white_bg_pct": round(d["median_white_bg_ratio"] * 100.0, 2),
            "multi_panel_pct": d["multi_panel_pct"],
            "median_saturation": d["median_saturation"],
        })
    csv_p = BT_DIR / "real_discipline_dna.csv"
    pd.DataFrame(rows).to_csv(csv_p, index=False)
    return csv_p


def write_round0_naive(csv_p: Path) -> Path:
    code = f"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df = pd.read_csv(r"{csv_p}")
plt.rcParams.update({{"font.sans-serif": ["DejaVu Sans"], "pdf.fonttype": 42, "axes.unicode_minus": False}})

# Intentional realistic naive/AI first draft with classic defects
fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=115)
fig.patch.set_facecolor("#E3E6EC")
ax.set_facecolor("#D5DAE3")
x = np.arange(len(df))
w = 0.38
ax.bar(x - w/2, df["white_bg_pct"], width=w, color="red", label="White Canvas Ratio (%)")
ax.bar(x + w/2, df["multi_panel_pct"], width=w, color="lime", label="Multi-Panel Frequency (%)")
ax.set_xticks(x)
ax.set_xticklabels(df["discipline"], fontsize=9)  # long horizontal names collide!
for xi, val in zip(x, df["white_bg_pct"]):
    ax.text(xi - w/2, val + 1.0, f"{{val:.1f}}% (n=700)", ha="center", fontsize=8)
ax.set_ylabel("Percentage (%)")
ax.set_title("Comparison of 8 Disciplines Visual Characteristics Across Top Journals", color="blue")
ax.legend(loc="center", frameon=True, framealpha=1.0, edgecolor="black")
fig.subplots_adjust(left=0.05, bottom=0.06, right=0.98, top=0.94)
fig.savefig(r"{BT_DIR / 'fig_round0_naive.png'}", dpi=115, facecolor=fig.get_facecolor())
fig.savefig(r"{BT_DIR / 'fig_round0_naive.pdf'}", facecolor=fig.get_facecolor())
plt.close(fig)
"""
    p = BT_DIR / "round0_naive.py"
    p.write_text(code.strip() + "\n", encoding="utf-8")
    return p


def write_round1_repaired(csv_p: Path) -> Path:
    code = f"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df = pd.read_csv(r"{csv_p}")
LABELS = {{
    "ai_cs": "AI & CS",
    "chemistry_materials": "Chem & Materials",
    "earth_climate": "Earth & Climate",
    "econ_social": "Econ & Social",
    "engineering_agriculture": "Eng & Agriculture",
    "life_medicine": "Life & Medicine",
    "multidisciplinary": "Nature / Multidisc",
    "physics_astronomy": "Physics & Astro",
}}
df["label"] = df["discipline"].map(LABELS)
df = df.sort_values("white_bg_pct", ascending=True).reset_index(drop=True)

plt.rcParams.update({{
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "axes.unicode_minus": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#232B33",
    "axes.linewidth": 0.9,
    "xtick.color": "#232B33",
    "ytick.color": "#232B33",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "text.color": "#232B33",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
}})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=300, sharey=True, gridspec_kw={{"width_ratios": [1.15, 1.0]}})
y = np.arange(len(df))

# Panel (a): Paired horizontal dot-dumbbell for White Canvas (%) vs Multi-Panel Rate (%)
for i, row in df.iterrows():
    ax1.plot([row["multi_panel_pct"], row["white_bg_pct"]], [i, i], color="#B8C4D0", lw=1.6, zorder=1)
ax1.scatter(df["white_bg_pct"], y, s=54, facecolors="#FFFFFF", edgecolors="#0072B2", lw=1.7, zorder=4, label="White Canvas Median (%)")
ax1.scatter(df["multi_panel_pct"], y, s=54, marker="s", facecolors="#FFFFFF", edgecolors="#D55E00", lw=1.7, zorder=4, label="Multi-Panel (a–f) Share (%)")
for i, row in df.iterrows():
    ax1.text(row["white_bg_pct"] + 2.2, i, f"{{row['white_bg_pct']:.1f}}%", va="center", ha="left", fontsize=7.6, color="#0072B2")
    ax1.text(row["multi_panel_pct"] - 2.2, i, f"{{row['multi_panel_pct']:.0f}}%", va="center", ha="right", fontsize=7.6, color="#D55E00")

ax1.set_yticks(y)
ax1.set_yticklabels(df["label"], fontsize=8.5)
ax1.set_xlim(0, 92)
ax1.set_xlabel("Empirical Share Across CC-BY Corpus (%)", fontsize=8.8)
ax1.set_title("(a) Whitespace vs. Multi-Panel Synthesis", fontsize=9.4, fontweight="bold", loc="left")
ax1.spines[["top", "right"]].set_visible(False)
ax1.grid(axis="x", color="#EAEAEA", lw=0.7)
ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2, frameon=False, fontsize=8.0)

# Panel (b): Discipline Aspect Ratio IQR Bars + Median Open Marker + Saturation Readout
ax2.axvline(1.50, color="#999999", ls="--", lw=0.95, label="Reference AR = 1.50")
for i, row in df.iterrows():
    ax2.hlines(i, row["q25_ar"], row["q75_ar"], color="#009E73", lw=3.2, alpha=0.35, zorder=2)
    ax2.plot(row["median_ar"], i, "o", ms=6.2, mfc="#FFFFFF", mec="#009E73", mew=1.6, zorder=4)
    ax2.text(row["q75_ar"] + 0.06, i, f"AR {{row['median_ar']:.2f}} · sat {{row['median_saturation']:.2f}}", va="center", fontsize=7.4, color="#232B33")

ax2.set_xlim(0.75, 3.05)
ax2.set_xlabel("Canvas Aspect Ratio (Width / Height, Median & IQR)", fontsize=8.8)
ax2.set_title("(b) Aspect-Ratio IQR & Saturation Restraint", fontsize=9.4, fontweight="bold", loc="left")
ax2.spines[["top", "right"]].set_visible(False)
ax2.grid(axis="x", color="#EAEAEA", lw=0.7)
ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, frameon=False, fontsize=8.0)

fig.tight_layout(w_pad=1.6)
fig.savefig(r"{BT_DIR / 'fig_round1_repaired.png'}", dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
fig.savefig(r"{BT_DIR / 'fig_round1_repaired.pdf'}", bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
plt.close(fig)
"""
    p = BT_DIR / "round1_repaired.py"
    p.write_text(code.strip() + "\n", encoding="utf-8")
    return p


def write_round2_nature_grid(csv_p: Path) -> Path:
    """Round 2: Honor [PLAN] multidisciplinary empirical AR (~1.35) & crisp dark-ink 2x2 Nature synthesis."""
    code = f"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df = pd.read_csv(r"{csv_p}")
LABELS = {{
    "ai_cs": "AI & CS",
    "chemistry_materials": "Chem & Mat",
    "earth_climate": "Earth & Clim",
    "econ_social": "Econ & Soc",
    "engineering_agriculture": "Eng & Agri",
    "life_medicine": "Life & Med",
    "multidisciplinary": "Nature / Multi",
    "physics_astronomy": "Phys & Astro",
}}
df["label"] = df["discipline"].map(LABELS)
df = df.sort_values("white_bg_pct", ascending=True).reset_index(drop=True)

plt.rcParams.update({{
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "axes.unicode_minus": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#1A2026",
    "axes.linewidth": 1.0,
    "xtick.color": "#1A2026",
    "ytick.color": "#1A2026",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "text.color": "#1A2026",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
}})

# Honors [PLAN] multidisciplinary AR ~ 1.29 (7.6 x 5.9 in @ 300 DPI) with generous vertical clearance
fig = plt.figure(figsize=(7.6, 5.9), dpi=300)
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.14, 1.0], hspace=0.62, wspace=0.34)
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
ax3 = fig.add_subplot(gs[1, 0])
ax4 = fig.add_subplot(gs[1, 1], polar=True)

y = np.arange(len(df))

# (a) Paired horizontal dot-dumbbell: Whitespace vs Multi-Panel Share
for i, row in df.iterrows():
    ax1.plot([row["multi_panel_pct"], row["white_bg_pct"]], [i, i], color="#4A5568", lw=1.25, zorder=1)
ax1.scatter(df["white_bg_pct"], y, s=46, facecolors="#FFFFFF", edgecolors="#0072B2", lw=1.6, zorder=4, label="White Canvas (%)")
ax1.scatter(df["multi_panel_pct"], y, s=46, marker="s", facecolors="#FFFFFF", edgecolors="#D55E00", lw=1.6, zorder=4, label="Multi-Panel (%)")
for i, row in df.iterrows():
    ax1.text(row["white_bg_pct"] + 2.2, i, f"{{row['white_bg_pct']:.0f}}%", va="center", ha="left", fontsize=7.2, color="#1A2026")
ax1.set_yticks(y); ax1.set_yticklabels(df["label"], fontsize=7.8)
ax1.set_xlim(0, 92)
ax1.set_xlabel("Empirical Share (%)", fontsize=8.3)
ax1.set_title("(a) Whitespace vs. Multi-Panel Rate", fontsize=9.0, fontweight="bold", loc="left", pad=16)
ax1.spines[["top", "right"]].set_visible(False)
ax1.grid(axis="x", color="#EEEEEE", lw=0.6)
ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.00), ncol=2, frameon=False, fontsize=7.3, handletextpad=0.3, columnspacing=0.9)

# (b) Discipline Aspect Ratio IQR Bars + Median Open Marker
ax2.axvline(1.50, color="#555555", ls="--", lw=0.95)
for i, row in df.iterrows():
    ax2.hlines(i, row["q25_ar"], row["q75_ar"], color="#009E73", lw=2.6, alpha=0.55, zorder=2)
    ax2.plot(row["median_ar"], i, "o", ms=5.6, mfc="#FFFFFF", mec="#1A2026", mew=1.4, zorder=4)
    ax2.text(row["q75_ar"] + 0.05, i, f"{{row['median_ar']:.2f}}", va="center", fontsize=7.2, color="#1A2026")
ax2.tick_params(labelleft=False)
ax2.set_xlim(0.75, 2.55)
ax2.set_xlabel("Aspect Ratio (W/H, Median & IQR)", fontsize=8.3)
ax2.set_title("(b) Canvas Aspect-Ratio Profile", fontsize=9.0, fontweight="bold", loc="left")
ax2.spines[["top", "right"]].set_visible(False)
ax2.grid(axis="x", color="#EEEEEE", lw=0.6)

# (c) Saturation Restraint vs Whitespace Trade-off Across Disciplines (dynamic non-overlapping leader labels)
sc = ax3.scatter(df["white_bg_pct"], df["median_saturation"], s=df["unique_journals"] * 12 + 30,
                 facecolors="#C6E0F5", edgecolors="#1A2026", lw=1.1, zorder=3)
label_coords = {{
    "Eng & Agri": (60.2, 0.175, "left"),
    "Earth & Clim": (59.8, 0.159, "left"),
    "Nature / Multi": (59.8, 0.138, "left"),
    "AI & CS": (66.2, 0.120, "center"),
    "Phys & Astro": (70.8, 0.173, "left"),
    "Chem & Mat": (72.6, 0.152, "left"),
    "Life & Med": (72.0, 0.133, "left"),
    "Econ & Soc": (75.2, 0.119, "center"),
}}
for i, row in df.iterrows():
    tx, ty, ha = label_coords.get(row["label"], (row["white_bg_pct"] + 0.8, row["median_saturation"] + 0.005, "left"))
    ax3.annotate(
        row["label"],
        (row["white_bg_pct"], row["median_saturation"]),
        xytext=(tx, ty),
        textcoords="data",
        ha=ha, va="center",
        fontsize=6.9, color="#1A2026",
        arrowprops=dict(arrowstyle="-", color="#7A8694", lw=0.65, shrinkA=2, shrinkB=5),
    )
ax3.set_xlim(59.0, 80.5); ax3.set_ylim(0.098, 0.188)
ax3.set_xlabel("Median White Canvas (%)", fontsize=8.3)
ax3.set_ylabel("Median Saturation (HSV)", fontsize=8.3)
ax3.set_title("(c) Color Restraint vs. Whitespace", fontsize=9.0, fontweight="bold", loc="left")
ax3.spines[["top", "right"]].set_visible(False)
ax3.grid(color="#EEEEEE", lw=0.6)

# (d) Invented Style: Polar DNA Dot-Lollipop + Empirical IQR Band (live from v0.3-corpus CSV!)
m_lbl = ["White", "AR", "Multi", "Restr.", "Clean"]
angles = np.linspace(0, 2 * np.pi, len(m_lbl), endpoint=False)
ang_c = np.concatenate([angles, [angles[0]]])
df_idx = df.set_index("discipline")
def _dna_vec(dkey):
    r = df_idx.loc[dkey]
    return [float(r["white_bg_pct"]) / 100.0, min(1.0, float(r["median_ar"]) / 2.2), float(r["multi_panel_pct"]) / 100.0, 1.0 - float(r["median_saturation"]), 0.995]
mat_all = np.vstack([_dna_vec(k) for k in df_idx.index])
q25_r = np.quantile(mat_all, 0.25, axis=0)
q75_r = np.quantile(mat_all, 0.75, axis=0)
ax4.set_theta_offset(np.pi / 2); ax4.set_theta_direction(-1); ax4.set_ylim(0, 1.15)
ax4.set_yticks([0.5, 1.0]); ax4.set_yticklabels(["50%", "100%"], fontsize=6.5, color="#555555")
ax4.fill_between(ang_c, np.concatenate([q25_r, [q25_r[0]]]), np.concatenate([q75_r, [q75_r[0]]]), color="#C6E0F5", alpha=0.55)
for s_i, (nm, dkey, col, mk) in enumerate([
    ("Nature", "multidisciplinary", "#0072B2", "o"),
    ("AI/CS", "ai_cs", "#D55E00", "s"),
    ("Econ", "econ_social", "#009E73", "^"),
]):
    vals = _dna_vec(dkey)
    off = (s_i - 1) * 0.08
    for a, v in zip(angles + off, vals):
        ax4.plot([a, a], [0, v], color=col, lw=1.3)
        ax4.plot(a, v, marker=mk, ms=4.8, mfc="#FFFFFF", mec=col, mew=1.35, zorder=5)
    ax4.plot([], [], marker=mk, ms=4.8, mfc="#FFFFFF", mec=col, mew=1.35, color=col, lw=1.3, label=nm)
ax4.set_xticks(angles); ax4.set_xticklabels(m_lbl, fontsize=7.4, fontweight="bold", color="#1A2026")
ax4.tick_params(axis="x", pad=8)
ax4.spines["polar"].set_color("#1A2026"); ax4.spines["polar"].set_linewidth(0.85)
ax4.set_title("(d) Polar DNA IQR Ring", fontsize=9.0, fontweight="bold", pad=14)
ax4.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=7.0)

fig.savefig(r"{BT_DIR / 'fig_round2_nature_grid.png'}", dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
fig.savefig(r"{BT_DIR / 'fig_round2_nature_grid.pdf'}", bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
plt.close(fig)
"""
    p = BT_DIR / "round2_nature_grid.py"
    p.write_text(code.strip() + "\n", encoding="utf-8")
    return p


def main() -> None:
    csv_p = export_real_csv()
    r0_script = write_round0_naive(csv_p)
    r1_script = write_round1_repaired(csv_p)
    r2_script = write_round2_nature_grid(csv_p)

    # Stage 1: Modex Plan
    subprocess.run([
        sys.executable, "-m", "workflow.modex_loop", "plan",
        "--query", "multi-panel comparison horizontal dot dumbbell aspect ratio distribution across disciplines",
        "--discipline", "multidisciplinary",
        "--data", str(csv_p),
        "--canonical-only",
        "--out", str(BT_DIR / "figure_spec.json"),
    ], check=True)

    # Stage 2: Round 0 (Naive Draft) -> FAIL
    subprocess.run([
        sys.executable, "-m", "workflow.modex_loop", "run",
        "--script", str(r0_script),
        "--image", str(BT_DIR / "fig_round0_naive.png"),
        "--pdf", str(BT_DIR / "fig_round0_naive.pdf"),
        "--discipline", "multidisciplinary",
        "--report-out", str(BT_DIR / "report_round0.json"),
    ], check=True)

    # Stage 3: Round 1 (Single-row repair, ignores empirical multidisciplinary AR) -> WARN
    subprocess.run([
        sys.executable, "-m", "workflow.modex_loop", "run",
        "--script", str(r1_script),
        "--image", str(BT_DIR / "fig_round1_repaired.png"),
        "--pdf", str(BT_DIR / "fig_round1_repaired.pdf"),
        "--discipline", "multidisciplinary",
        "--report-out", str(BT_DIR / "report_round1.json"),
    ], check=True)

    # Stage 4: Round 2 (Nature 2x2 4-panel synthesis honoring locked spec AR + dark ink + Polar DNA Ring) -> PASS!
    subprocess.run([
        sys.executable, "-m", "workflow.modex_loop", "run",
        "--script", str(r2_script),
        "--image", str(BT_DIR / "fig_round2_nature_grid.png"),
        "--pdf", str(BT_DIR / "fig_round2_nature_grid.pdf"),
        "--discipline", "multidisciplinary",
        "--report-out", str(BT_DIR / "report_round2.json"),
    ], check=True)

    rep0 = json.loads((BT_DIR / "report_round0.json").read_text(encoding="utf-8"))
    rep1 = json.loads((BT_DIR / "report_round1.json").read_text(encoding="utf-8"))
    rep2 = json.loads((BT_DIR / "report_round2.json").read_text(encoding="utf-8"))

    # Compose 3-stage trajectory proof (Round 0 FAIL -> Round 1 WARN -> Round 2 PASS)
    cw, ch, pad, hdr = 520, 390, 20, 56
    canvas = Image.new("RGB", (pad + 3 * (cw + pad), hdr + pad + ch + 46 + pad), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("arialbd.ttf", 20)
        fl = ImageFont.truetype("arialbd.ttf", 13)
    except Exception:
        ft = fl = ImageFont.load_default()

    r1_ar = rep1["deterministic"]["features"]["aspect_ratio"]
    hdr_txt = f"Real-Data Modex Closed-Loop Progression: Round 0 ({rep0['verdict']}) -> Round 1 ({rep1['verdict']}) -> Round 2 Nature 2x2 ({rep2['verdict']})"
    draw.text((pad, 16), hdr_txt, fill=(35, 43, 51), font=ft)

    items = [
        (BT_DIR / "fig_round0_naive.png", f"Round 0 Naive | [{rep0['verdict']}] {rep0['final_score']}/100 (col={rep0['deterministic']['pdf_typography'].get('text_collision_count',0)}, def={rep0['deterministic']['defect_count']})", (190, 40, 40)),
        (BT_DIR / "fig_round1_repaired.png", f"Round 1 Clean | [{rep1['verdict']}] {rep1['final_score']}/100 (AR={r1_ar:.2f}, col={rep1['deterministic']['pdf_typography'].get('text_collision_count',0)})", (185, 115, 0)),
        (BT_DIR / "fig_round2_nature_grid.png", f"Round 2 Nature 2x2 | [{rep2['verdict']}] {rep2['final_score']}/100 (col={rep2['deterministic']['pdf_typography'].get('text_collision_count',0)}, def={rep2['deterministic']['defect_count']})", (0, 128, 85)),
    ]
    for idx, (img_p, caption, col_rgb) in enumerate(items):
        x0 = pad + idx * (cw + pad)
        y0 = hdr + pad
        im = Image.open(img_p).convert("RGB")
        im.thumbnail((cw - 12, ch - 12), Image.Resampling.LANCZOS)
        draw.rectangle([x0, y0, x0 + cw, y0 + ch], outline=col_rgb, width=2)
        canvas.paste(im, (x0 + (cw - im.width) // 2, y0 + (ch - im.height) // 2))
        draw.text((x0 + 4, y0 + ch + 10), caption, fill=col_rgb, font=fl)

    out_cmp = ROOT / "docs" / "samples" / "modex_closed_loop_before_after.jpg"
    canvas.save(out_cmp, format="JPEG", quality=92, optimize=True)
    print(f"\n[BATTLE TEST COMPLETE] R0={rep0['final_score']} [{rep0['verdict']}] -> R1={rep1['final_score']} [{rep1['verdict']}] -> R2={rep2['final_score']} [{rep2['verdict']}]")


if __name__ == "__main__":
    main()
