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
        isinstance(source_or_path, str)
        and bool(source_or_path.strip())
        and "\n" not in source_or_path
        and Path(source_or_path).is_file()
    ):
        p = Path(source_or_path)
        if not p.is_file():
            return {
                "source": str(p),
                "checked": False,
                "defects": [_defect("file_not_found", "high", f"Script not found: {p}", "Verify the --script file path.")],
                "n_high": 1,
                "n_warn": 0,
            }
        src = p.read_text(encoding="utf-8", errors="ignore")
        label = str(p)
    elif (
        isinstance(source_or_path, str)
        and "\n" not in source_or_path
        and source_or_path.strip().lower().endswith(".py")
        and len(source_or_path.strip()) < 260
    ):
        return {
            "source": source_or_path.strip(),
            "checked": False,
            "defects": [_defect("file_not_found", "high", f"Script not found: {source_or_path.strip()}", "Verify the --script file path.")],
            "n_high": 1,
            "n_warn": 0,
        }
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

    def _const_marker_is_break(node: ast.AST) -> bool:
        s = _const_str(node)
        if s in ("/", "\\"):
            return True
        if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2:
            a, b = _const_num(node.elts[0]), _const_num(node.elts[1])
            if a is not None and b is not None and (abs(a), abs(b)) in ((1.0, 0.5), (0.5, 1.0), (1.0, 1.0)):
                return True
        return False

    def _receiver_name(call: ast.Call) -> str:
        if isinstance(call.func, ast.Attribute):
            return ast.unparse(call.func.value) if hasattr(ast, "unparse") else ""
        return "__pyplot__"

    def _resolve_num(node: ast.AST, env: Dict[str, float]) -> Optional[float]:
        v = _const_num(node)
        if v is not None:
            return v
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            iv = _resolve_num(node.operand, env)
            return -iv if iv is not None else None
        return None

    def _extract_cmap_name(node: ast.AST) -> Optional[str]:
        cm = _const_str(node)
        if cm:
            return cm
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.Subscript):
            return _const_str(node.slice)
        return None

    num_vars: Dict[str, float] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            nv = _const_num(node.value)
            if nv is not None:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        num_vars[tgt.id] = nv

    defects: List[Dict[str, Any]] = []
    bar_axes: set[str] = set()
    barh_axes: set[str] = set()
    log_y_axes: set[str] = set()
    log_x_axes: set[str] = set()
    has_break_mark = False
    ylim_calls: List[Tuple[str, int, Optional[float], Optional[float]]] = []
    xlim_calls: List[Tuple[str, int, Optional[float], Optional[float]]] = []
    dropna_vars: set[str] = set()
    plot_calls_with_line: List[Tuple[int, List[str]]] = []
    dual_axis_lines: List[int] = []
    stacked_share_lines: List[int] = []
    subplot_rows_gt1 = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            unp = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
            if ".dropna(" in unp:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        dropna_vars.add(tgt.id)

        if not isinstance(node, ast.Call):
            continue
        lineno = int(getattr(node, "lineno", 0) or 0)
        recv = _receiver_name(node)
        fn_name = ""
        if isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            fn_name = node.func.id

        if fn_name == "dropna" and isinstance(node.func, ast.Attribute):
            if any(kw.arg == "inplace" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords):
                if isinstance(node.func.value, ast.Name):
                    dropna_vars.add(node.func.value.id)

        if fn_name == "bar":
            bar_axes.add(recv)
        elif fn_name == "barh":
            barh_axes.add(recv)
        elif fn_name in ("set_yscale", "yscale") and node.args:
            s = _const_str(node.args[0])
            if s and "log" in s.lower():
                log_y_axes.add(recv)
        elif fn_name in ("set_xscale", "xscale") and node.args:
            s = _const_str(node.args[0])
            if s and "log" in s.lower():
                log_x_axes.add(recv)

        if fn_name in ("set_ylim", "ylim"):
            lo = hi = None
            if len(node.args) >= 1:
                if isinstance(node.args[0], (ast.Tuple, ast.List)) and len(node.args[0].elts) >= 2:
                    lo, hi = _resolve_num(node.args[0].elts[0], num_vars), _resolve_num(node.args[0].elts[1], num_vars)
                else:
                    lo = _resolve_num(node.args[0], num_vars)
                    if len(node.args) >= 2:
                        hi = _resolve_num(node.args[1], num_vars)
            for kw in node.keywords:
                if kw.arg == "bottom":
                    lo = _resolve_num(kw.value, num_vars)
                elif kw.arg == "top":
                    hi = _resolve_num(kw.value, num_vars)
            ylim_calls.append((recv, lineno, lo, hi))
        elif fn_name in ("set_xlim", "xlim"):
            lo = hi = None
            if len(node.args) >= 1:
                if isinstance(node.args[0], (ast.Tuple, ast.List)) and len(node.args[0].elts) >= 2:
                    lo, hi = _resolve_num(node.args[0].elts[0], num_vars), _resolve_num(node.args[0].elts[1], num_vars)
                else:
                    lo = _resolve_num(node.args[0], num_vars)
                    if len(node.args) >= 2:
                        hi = _resolve_num(node.args[1], num_vars)
            for kw in node.keywords:
                if kw.arg == "left":
                    lo = _resolve_num(kw.value, num_vars)
                elif kw.arg == "right":
                    hi = _resolve_num(kw.value, num_vars)
            xlim_calls.append((recv, lineno, lo, hi))

        for kw in node.keywords:
            if kw.arg == "cmap":
                cm = _extract_cmap_name(kw.value)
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
            if cm:
                cml = cm.lower()
                if cml in BANNED_CMAPS:
                    defects.append(_defect(
                        "rainbow_colormap", "high",
                        f"Banned colormap '{cm}' loaded via {fn_name}().",
                        "Use 'viridis', 'cividis', or a restrained sequential/diverging palette.",
                        lineno,
                    ))
                elif cml in WARN_CMAPS:
                    defects.append(_defect(
                        "rainbow_colormap_warn", "medium",
                        f"Rainbow-adjacent colormap '{cm}' loaded via {fn_name}().",
                        "Prefer 'viridis', 'cividis', or a muted sequential Blues/Teal ramp.",
                        lineno,
                    ))

        if fn_name in ("twinx", "twiny"):
            dual_axis_lines.append(lineno)

        if fn_name == "plot":
            arg_names: List[str] = []
            for a in node.args[:2]:
                if isinstance(a, ast.Name):
                    arg_names.append(a.id)
                elif isinstance(a, ast.Subscript) and isinstance(a.value, ast.Name) and a.value.id in dropna_vars:
                    arg_names.append(a.value.id)
                else:
                    sub_src = ast.unparse(a) if hasattr(ast, "unparse") else ""
                    if "dropna" in sub_src or ".fillna(" in sub_src:
                        arg_names.append("<inline_dropna>")
            plot_calls_with_line.append((lineno, arg_names))

        if fn_name == "subplots":
            if any(kw.arg in ("sharex", "sharey") for kw in node.keywords):
                stacked_share_lines.append(lineno)
            if node.args:
                nr = _const_num(node.args[0])
                if nr is not None and nr >= 2:
                    subplot_rows_gt1 = True
        if fn_name == "plot":
            for kw in node.keywords:
                if kw.arg == "clip_on" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    has_break_mark = True
                if kw.arg == "marker" and _const_marker_is_break(kw.value):
                    has_break_mark = True
        for kw in node.keywords:
            if kw.arg == "transform" and "transAxes" in (ast.unparse(kw.value) if hasattr(ast, "unparse") else ""):
                if fn_name == "plot":
                    has_break_mark = True

    for recv, ln, lo, hi in ylim_calls:
        if recv in bar_axes and recv not in log_y_axes:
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
    for recv, ln, lo, hi in xlim_calls:
        if recv in barh_axes and recv not in log_x_axes:
            if lo is not None and lo > 0:
                defects.append(_defect(
                    "bar_nonzero_baseline", "high",
                    f"Horizontal bar chart truncates x-axis baseline to {lo:g} (must start at 0).",
                    "Set xlim left to 0, or switch to a Cleveland dot/lollipop chart.",
                    ln,
                ))
            elif hi is not None and hi < 0:
                defects.append(_defect(
                    "bar_nonzero_baseline", "high",
                    f"Negative horizontal bar chart truncates x-axis baseline to {hi:g} (must include 0).",
                    "Set xlim right to 0 so bar lengths stay proportional to magnitude.",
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
                "Line plot drops/fills NaN values before plotting, silently bridging missing-data gaps.",
                "Pass raw series with NaN intact (Matplotlib leaves gaps automatically) or draw dashed interpolation connectors labeled 'gap'.",
                ln,
            ))

    low_src = src.lower()
    if (("broken" in low_src and "axis" in low_src) or len(stacked_share_lines) >= 1 or subplot_rows_gt1) and not has_break_mark:
        ranges = [(ln, lo, hi) for _, ln, lo, hi in ylim_calls if lo is not None and hi is not None]
        found_break = False
        for i in range(len(ranges)):
            for j in range(i + 1, len(ranges)):
                _, a0, a1 = ranges[i]
                ln_j, b0, b1 = ranges[j]
                if max(a0, b0) > min(a1, b1):
                    defects.append(_defect(
                        "broken_axis_unmarked", "medium",
                        f"Disjoint y-axis intervals ({a0:g}..{a1:g} and {b0:g}..{b1:g}) without visible diagonal axis-break marks.",
                        "Add diagonal break slashes (clip_on=False, transAxes) and note 'axis break' in the caption.",
                        ln_j,
                    ))
                    found_break = True
                    break
            if found_break:
                break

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
            patches = [p for c in bar_containers for p in c.patches]
            bottoms = [float(p.get_y()) for p in patches]
            heights = [float(p.get_height()) for p in patches]
            lefts = [float(p.get_x()) for p in patches]
            widths = [float(p.get_width()) for p in patches]
            orient = getattr(bar_containers[0], "orientation", "vertical")
            if orient == "horizontal":
                if all(abs(lx) < 1e-6 for lx in lefts) and all(w >= 0 for w in widths) and ax.get_xscale() == "linear":
                    x0, x1 = ax.get_xlim()
                    if x0 > 1e-6:
                        defects.append(_defect(
                            "bar_nonzero_baseline", "high",
                            f"Horizontal bar chart baseline truncated at x={x0:g} (must start at 0).",
                            "Call ax.set_xlim(left=0) or switch to a Cleveland dot/lollipop chart.",
                        ))
                elif all(abs(lx) < 1e-6 for lx in lefts) and all(w <= 0 for w in widths) and ax.get_xscale() == "linear":
                    x0, x1 = ax.get_xlim()
                    if x1 < -1e-6:
                        defects.append(_defect(
                            "bar_nonzero_baseline", "high",
                            f"Negative horizontal bar chart baseline truncated at x={x1:g} (must include 0).",
                            "Call ax.set_xlim(right=0).",
                        ))
            else:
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
