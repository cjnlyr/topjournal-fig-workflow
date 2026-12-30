"""Regression tests for V7.1 rule engine precision, 57-template catalog, and lazy Ranker v3 CLI."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from aesthetic.ranker_v3 import score_ranker_v3
from aesthetic.rule_engine import (
    ENGINE_FEATURE_NAMES,
    evaluate_aesthetic_rules,
    extract_engine_rule_vector,
)
from templates import TEMPLATE_CATALOG, list_templates
import templates


def test_zero_pytorch_default_import() -> None:
    """Importing rule engine, scorer, and ranker_v3 must NEVER eagerly import torch or timm."""
    assert "torch" not in sys.modules, "torch leaked into default import path"
    assert "timm" not in sys.modules, "timm leaked into default import path"
    print("OK test_zero_pytorch_default_import")


def test_templates_catalog_57() -> None:
    items = list_templates()
    assert len(items) == 57, f"Expected 57 templates, got {len(items)}"
    assert len(list_templates(search="heatmap")) >= 3
    for fn_name in TEMPLATE_CATALOG:
        fn = getattr(templates, fn_name)
        assert callable(fn), f"Template not callable: {fn_name}"
    print(f"OK test_templates_catalog_57 ({len(items)} callables)")


def test_rule_engine_tab10_slop_vs_clean_rdbu_heatmap() -> None:
    # 1. Synthetic bad control: gray interior + 4-sided black frame + tab10 blue/orange/green/red bars
    bad = np.full((360, 480, 3), 255, dtype=np.uint8)
    bad[50:300, 70:420] = [232, 232, 232]  # ggplot gray interior
    bad[50:53, 70:420] = 30
    bad[298:301, 70:420] = 30
    bad[50:300, 70:73] = 30
    bad[50:300, 418:421] = 30
    # 4 classic tab10 swatches (blue, orange, green, red)
    bad[140:280, 100:145] = [31, 119, 180]
    bad[150:280, 175:220] = [255, 127, 14]
    bad[160:280, 250:295] = [44, 160, 44]
    bad[170:280, 325:370] = [214, 39, 40]

    with tempfile.TemporaryDirectory() as tmp:
        p_bad = Path(tmp) / "bad.png"
        Image.fromarray(bad).save(p_bad)
        r_bad = evaluate_aesthetic_rules(p_bad, role="data_chart")
        bad_map = {x["rule_id"]: x["status"] for x in r_bad["rules"]}
        assert bad_map["NO_DEFAULT_TAB10_SOLID"] in ("warn", "fail"), bad_map
        assert bad_map["NO_DEFAULT_TAB10_TINT"] == "warn", bad_map
        assert bad_map["OPEN_AXES_DESPINED"] == "warn", bad_map
        assert bad_map["COLOR_CVD_AND_GRAYSCALE"] == "warn", bad_map

        # 2. Clean RdBu-8 diverging heatmap with solid interior & closed border
        good = np.full((360, 480, 3), 255, dtype=np.uint8)
        rdbu = [
            [33, 102, 172],
            [67, 147, 195],
            [146, 197, 222],
            [244, 165, 130],
            [214, 96, 77],
            [178, 24, 43],
        ]
        for i in range(4):
            for j in range(6):
                y0, y1 = 60 + i * 55, 60 + (i + 1) * 55
                x0, x1 = 70 + j * 55, 70 + (j + 1) * 55
                good[y0:y1, x0:x1] = rdbu[(i + j) % len(rdbu)]
        good[60:62, 70:400] = 30
        good[278:280, 70:400] = 30
        good[60:280, 70:72] = 30
        good[60:280, 398:400] = 30

        p_good = Path(tmp) / "rdbu_heatmap.png"
        Image.fromarray(good).save(p_good)
        r_good = evaluate_aesthetic_rules(p_good, role="data_chart")
        good_map = {x["rule_id"]: x["status"] for x in r_good["rules"]}
        assert good_map["NO_DEFAULT_TAB10_TINT"] == "pass", good_map
        assert good_map["OPEN_AXES_DESPINED"] == "skip", good_map
        assert good_map["COLOR_CVD_AND_GRAYSCALE"] == "pass", good_map

        vec = extract_engine_rule_vector(good)
        assert vec.shape == (len(ENGINE_FEATURE_NAMES),) and np.all(np.isfinite(vec))

    print(
        f"OK test_rule_engine_tab10_slop_vs_clean_rdbu_heatmap "
        f"(bad={r_bad['engine_score_0_100']}, good={r_good['engine_score_0_100']})"
    )


def test_ranker_v3_missing_image_graceful() -> None:
    res = score_ranker_v3("nonexistent_v71_image.png")
    assert res["available"] is False
    print("OK test_ranker_v3_missing_image_graceful")


if __name__ == "__main__":
    test_zero_pytorch_default_import()
    test_templates_catalog_57()
    test_rule_engine_tab10_slop_vs_clean_rdbu_heatmap()
    test_ranker_v3_missing_image_graceful()
    print("=== V7.1 SUITE RESULT: ALL PASS ===")
