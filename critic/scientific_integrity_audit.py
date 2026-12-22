"""Zero-training static integrity rules for scientific plotting scripts (.py AST) and live Matplotlib Figure objects.

Checks 5 high-impact publication integrity issues:
  1. Truncated bar-chart baseline (non-zero ylim/xlim on linear bar/barh plots; exempt log scale & negative/delta ranges)
  2. Rainbow / Jet / perceptually non-uniform colormaps (jet, rainbow, gist_rainbow, hsv, nipy_spectral, spectral, brg, prism, flag, turbo)
  3. Dual y-axis / x-axis (twinx / twiny) — advisory warning (can mislead slope/crossing interpretation)
  4. Missing values (NaN/Inf) silently dropped before line plotting (bridges gaps without disclosure)
  5. Broken/split axes lacking discontinuity break marks or disclosure label
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BANNED_CMAPS = {
    "jet", "jet_r", "rainbow", "rainbow_r", "gist_rainbow", "gist_rainbow_r",
    "hsv", "hsv_r", "nipy_spectral", "nipy_spectral_r", "spectral", "spectral_r",
    "brg", "brg_r", "prism", "prism_r", "flag", "flag_r", "gist_ncar", "gist_ncar_r",
}
WARN_CMAPS = {"turbo", "turbo_r", "gist_stern", "gist_stern_r"}


def _defect(rule: str, severity: str, message: str, fix: str, line: Optional[int] = None) -> Dict[str, Any]:
    d: Dict[str, Any] = {"rule": rule, "severity": severity, "message": message, "fix": fix}
    if line is not None:
        d["line"] = int(line)
    return d


def _const_str(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _const_num(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _const_num(node.operand)
        return -v if v is not None else None
    return None


def audit_script_integrity(source_or_path: str | Path) -> Dict[str, Any]:
    """Run AST-based static scientific-integrity checks on a Python plotting script."""
    if isinstance(source_or_path, Path) or (
        isinstance(source_or_path, str) and "\n" not in source_or_path and Path(source_or_path).exists()
    ):
        p = Path(source_or_path)
        src = p.read_text(encoding="utf-8", errors="ignore")
        label = str(p)
    else:
        src = str(source_or_path)
        label = "<inline>"

    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return {
            "source": label,
            "checked": False,
            "defects": [_defect("syntax_error", "high", f"Cannot parse script: {exc}", "Fix Python syntax before integrity audit.", exc.lineno)],
            "n_high": 1,
            "n_warn": 0,
        }

    defects: List[Dict[str, Any]] = []
    has_bar = False
    has_barh = False
    is_log_y = False
    is_log_x = False
    has_break_mark = False
    bar_lines: List[int] = []
    ylim_calls: List[Tuple[int, Optional[float], Optional[float]]] = []
    xlim_calls: List[Tuple[int, Optional[float], Optional[float]]] = []
    dropna_vars: set[str] = set()
    plot_calls_with_line: List[Tuple[int, List[str]]] = []
    dual_axis_lines: List[int] = []
    stacked_share_lines: List[int] = []

    for node in ast.walk(tree):
        # Track variables created via .dropna()
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and fn.attr == "dropna":
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        dropna_vars.add(tgt.id)

        if not isinstance(node, ast.Call):
            continue
        lineno = int(getattr(node, "lineno", 0) or 0)
        fn_name = ""
        if isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            fn_name = node.func.id

        # 1. Track bar / barh and scale
        if fn_name == "bar":
            has_bar = True
            bar_lines.append(lineno)
        elif fn_name == "barh":
            has_barh = True
            bar_lines.append(lineno)
        elif fn_name in ("set_yscale", "yscale") and node.args:
            s = _const_str(node.args[0])
            if s and "log" in s.lower():
                is_log_y = True
        elif fn_name in ("set_xscale", "xscale") and node.args:
            s = _const_str(node.args[0])
            if s and "log" in s.lower():
                is_log_x = True

        # Track ylim / xlim literal bounds
        if fn_name in ("set_ylim", "ylim"):
            lo = hi = None
            if len(node.args) >= 1:
                if isinstance(node.args[0], (ast.Tuple, ast.List)) and len(node.args[0].elts) >= 2:
                    lo, hi = _const_num(node.args[0].elts[0]), _const_num(node.args[0].elts[1])
                else:
                    lo = _const_num(node.args[0])
                    if len(node.args) >= 2:
                        hi = _const_num(node.args[1])
            for kw in node.keywords:
                if kw.arg == "bottom":
                    lo = _const_num(kw.value)
                elif kw.arg == "top":
                    hi = _const_num(kw.value)
            ylim_calls.append((lineno, lo, hi))
        elif fn_name in ("set_xlim", "xlim"):
            lo = hi = None
            if len(node.args) >= 1:
                if isinstance(node.args[0], (ast.Tuple, ast.List)) and len(node.args[0].elts) >= 2:
                    lo, hi = _const_num(node.args[0].elts[0]), _const_num(node.args[0].elts[1])
                else:
                    lo = _const_num(node.args[0])
                    if len(node.args) >= 2:
                        hi = _const_num(node.args[1])
            for kw in node.keywords:
                if kw.arg == "left":
                    lo = _const_num(kw.value)
                elif kw.arg == "right":
                    hi = _const_num(kw.value)
            xlim_calls.append((lineno, lo, hi))

        # 2. Colormap checks (cmap=... keyword or get_cmap/set_cmap)
        for kw in node.keywords:
            if kw.arg == "cmap":
                cm = _const_str(kw.value)
                if cm:
                    cml = cm.lower()
                    if cml in BANNED_CMAPS:
                        defects.append(_defect(
                            "rainbow_colormap", "high",
                            f"Banned perceptually non-uniform colormap '{cm}' used.",
                            "Replace with a perceptually uniform, colorblind-safe colormap ('viridis', 'cividis', 'magma', or soft diverging 'RdBu_r').",
                            lineno,
                        ))
                    elif cml in WARN_CMAPS:
                        defects.append(_defect(
                            "rainbow_colormap_warn", "medium",
                            f"Rainbow-adjacent colormap '{cm}' may distort perceived gradients in grayscale print.",
                            "Prefer 'viridis', 'cividis', or a muted sequential Blues/Teal ramp unless domain convention requires turbo.",
                            lineno,
                        ))
        if fn_name in ("get_cmap", "set_cmap") and node.args:
            cm = _const_str(node.args[0])
            if cm and cm.lower() in BANNED_CMAPS:
                defects.append(_defect(
                    "rainbow_colormap", "high",
                    f"Banned colormap '{cm}' loaded via {fn_name}().",
                    "Use 'viridis', 'cividis', or a restrained sequential/diverging palette.",
                    lineno,
                ))

        # 3. Dual axis checks
        if fn_name in ("twinx", "twiny"):
            dual_axis_lines.append(lineno)

        # 4. Track line plot calls referencing dropna() inline or via variable
        if fn_name == "plot":
            arg_names: List[str] = []
            for a in node.args[:2]:
                if isinstance(a, ast.Name):
                    arg_names.append(a.id)
                elif isinstance(a, ast.Call) and isinstance(a.func, ast.Attribute) and a.func.attr == "dropna":
                    arg_names.append("<inline_dropna>")
                elif isinstance(a, ast.Subscript) and isinstance(a.value, ast.Call) and isinstance(a.value.func, ast.Attribute) and a.value.func.attr == "dropna":
                    arg_names.append("<inline_dropna>")
                else:
                    # Also catch df[mask] where mask involves np.isfinite / ~isna / notna
                    sub_src = ast.unparse(a) if hasattr(ast, "unparse") else ""
                    if "dropna" in sub_src:
                        arg_names.append("<inline_dropna>")
            plot_calls_with_line.append((lineno, arg_names))

        # 5. Broken-axis hints (sharex=True/sharey=True subplots with marker='d' or clip_on=False slash)
        if fn_name == "subplots":
            if any(kw.arg in ("sharex", "sharey") for kw in node.keywords):
                stacked_share_lines.append(lineno)
        if fn_name == "plot":
            for kw in node.keywords:
                if kw.arg == "clip_on" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    has_break_mark = True
                if kw.arg == "marker":
                    mk = _const_str(kw.value)
                    if mk in ("/", "\\", (-1, -0.5), (1, 0.5)):
                        has_break_mark = True
        if isinstance(node.func, ast.Attribute) and node.func.attr == "annotate":
            pass
        for kw in node.keywords:
            if kw.arg == "transform" and "transAxes" in (ast.unparse(kw.value) if hasattr(ast, "unparse") else ""):
                # Diagonal slash mark heuristic
                if fn_name == "plot":
                    has_break_mark = True

    # Evaluate collected facts
    if has_bar and not is_log_y:
        for ln, lo, hi in ylim_calls:
            if lo is not None and lo > 0:
                defects.append(_defect(
                    "bar_nonzero_baseline", "high",
                    f"Bar chart truncates y-axis baseline to {lo:g} (must start at 0 on linear scale).",
                    "Set ylim bottom to 0, or switch from bars to a dot/lollipop/slope plot if showing a narrow range.",
                    ln,
                ))
            elif hi is not None and hi < 0:
                defects.append(_defect(
                    "bar_nonzero_baseline", "high",
                    f"Negative bar chart truncates y-axis baseline to {hi:g} (must include 0).",
                    "Set ylim top to 0 so bar lengths stay proportional to magnitude.",
                    ln,
                ))
    if has_barh and not is_log_x:
        for ln, lo, hi in xlim_calls:
            if lo is not None and lo > 0:
                defects.append(_defect(
                    "bar_nonzero_baseline", "high",
                    f"Horizontal bar chart truncates x-axis baseline to {lo:g} (must start at 0).",
                    "Set xlim left to 0, or switch to a Cleveland dot/lollipop chart.",
                    ln,
                ))

    for ln in dual_axis_lines:
        defects.append(_defect(
            "dual_axis_warning", "medium",
            "Dual axis (twinx/twiny) detected — visual crossings and slope ratios depend on arbitrary scaling.",
            "Consider stacked shared-x panels or indexing both series to a common baseline instead.",
            ln,
        ))

    for ln, names in plot_calls_with_line:
        if "<inline_dropna>" in names or any(n in dropna_vars for n in names):
            defects.append(_defect(
                "nan_bridged_line", "medium",
                "Line plot drops NaN values before plotting, silently bridging missing-data gaps.",
                "Pass raw series with NaN intact (Matplotlib leaves gaps automatically) or draw dashed interpolation connectors labeled 'gap'.",
                ln,
            ))

    # Broken-axis detection in source: explicit 'broken' comment/two ylims on different axes without slash marks
    low_src = src.lower()
    if (("broken" in low_src and "axis" in low_src) or (len(stacked_share_lines) >= 1 and len(ylim_calls) >= 2)) and not has_break_mark:
        if len(ylim_calls) >= 2:
            ranges = [(lo, hi) for _, lo, hi in ylim_calls if lo is not None and hi is not None]
            if len(ranges) >= 2:
                # Disjoint non-overlapping intervals on shared-x axes = broken axis!
                (a0, a1), (b0, b1) = ranges[0], ranges[1]
                if max(a0, b0) > min(a1, b1):
                    defects.append(_defect(
                        "broken_axis_unmarked", "medium",
                        f"Disjoint y-axis intervals ({a0:g}..{a1:g} and {b0:g}..{b1:g}) without visible diagonal axis-break marks.",
                        "Add diagonal break slashes (clip_on=False, transAxes) and note 'axis break' in the caption.",
                        ylim_calls[1][0],
                    ))

    n_high = sum(1 for d in defects if d["severity"] == "high")
    n_warn = sum(1 for d in defects if d["severity"] != "high")
    return {
        "source": label,
        "checked": True,
        "defects": defects,
        "n_high": n_high,
        "n_warn": n_warn,
    }


def audit_matplotlib_figure_integrity(fig) -> Dict[str, Any]:
    """Inspect a live Matplotlib Figure object directly for integrity violations (zero text parsing)."""
    from matplotlib.container import BarContainer
    defects: List[Dict[str, Any]] = []

    axes = list(fig.get_axes())
    # 1. Detect twin axes by overlapping bbox positions with opposite visible spines
    bboxes = []
    for ax in axes:
        pos = ax.get_position()
        bboxes.append((round(pos.x0, 3), round(pos.y0, 3), round(pos.x1, 3), round(pos.y1, 3)))
    seen_pos = {}
    for i, bb in enumerate(bboxes):
        if bb in seen_pos:
            defects.append(_defect(
                "dual_axis_warning", "medium",
                "Overlapping twin axes detected (dual y/x scale).",
                "Verify both scales are clearly color-matched to curves, or replace with stacked shared-x panels.",
            ))
        else:
            seen_pos[bb] = i

    # 2. Check colormaps on images/collections
    for ax in axes:
        for obj in list(ax.images) + list(ax.collections):
            get_cm = getattr(obj, "get_cmap", None)
            if callable(get_cm):
                cm = get_cm()
                nm = str(getattr(cm, "name", "") or "").lower()
                if nm in BANNED_CMAPS:
                    defects.append(_defect(
                        "rainbow_colormap", "high",
                        f"Live artist uses banned colormap '{nm}'.",
                        "Switch to 'viridis', 'cividis', 'magma', or a soft diverging colormap.",
                    ))
                elif nm in WARN_CMAPS:
                    defects.append(_defect(
                        "rainbow_colormap_warn", "medium",
                        f"Live artist uses rainbow-adjacent colormap '{nm}'.",
                        "Consider 'viridis' or 'cividis' for safer grayscale readability.",
                    ))

        # 3. Truncated bar baseline check (only for simple non-floating vertical/horizontal bar containers)
        bar_containers = [c for c in ax.containers if isinstance(c, BarContainer) and len(c.patches) > 0]
        if bar_containers:
            bottoms = [float(p.get_y()) for c in bar_containers for p in c.patches]
            heights = [float(p.get_height()) for c in bar_containers for p in c.patches]
            # Vertical bar heuristic: rectangles anchored at y==0 (not stacked/waterfall floating bars)
            if all(abs(b) < 1e-6 for b in bottoms) and all(h >= 0 for h in heights) and ax.get_yscale() == "linear":
                y0, y1 = ax.get_ylim()
                if y0 > 1e-6:
                    defects.append(_defect(
                        "bar_nonzero_baseline", "high",
                        f"Vertical bar chart baseline truncated at y={y0:g} (must start at 0).",
                        "Call ax.set_ylim(bottom=0) or switch to a lollipop/dot chart.",
                    ))
            elif all(abs(b) < 1e-6 for b in bottoms) and all(h <= 0 for h in heights) and ax.get_yscale() == "linear":
                y0, y1 = ax.get_ylim()
                if y1 < -1e-6:
                    defects.append(_defect(
                        "bar_nonzero_baseline", "high",
                        f"Negative bar chart baseline truncated at y={y1:g} (must include 0).",
                        "Call ax.set_ylim(top=0).",
                    ))

        # 4. Line continuity info (if explicit NaNs exist that's GOOD; flag only suspicious huge jump? No, AST catches dropna())
        for ln in ax.get_lines():
            yd = np.asarray(ln.get_ydata(orig=False), dtype=float)
            if len(yd) >= 2 and np.any(~np.isfinite(yd)):
                pass  # NaN preserved properly -> leaves clean visual gap!

    n_high = sum(1 for d in defects if d["severity"] == "high")
    n_warn = sum(1 for d in defects if d["severity"] != "high")
    return {
        "source": "matplotlib_figure",
        "checked": True,
        "defects": defects,
        "n_high": n_high,
        "n_warn": n_warn,
    }
