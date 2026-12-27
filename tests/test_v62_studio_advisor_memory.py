"""End-to-end automated tests for V6.2 (De-AI 12-d, Data Advisor, Taste Memory, Studio)."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from aesthetic import score_aesthetic_array, score_aesthetic_image
from aesthetic.deai_features import DEAI_FEATURE_NAMES, compute_box_soup_metrics, extract_deai_dict
from aesthetic.taste_memory import record_feedback
from studio.renderer import CHART_TYPES, demo_payload, render_spec
from studio.server import make_server
from workflow.data_advisor import load_table, profile_and_advise


def test_deai_features() -> None:
    arr = np.full((300, 400, 3), 255, dtype=np.uint8)
    # Paint a tab10 blue block (#1f77b4)
    arr[80:200, 100:260] = [31, 119, 180]
    feats = extract_deai_dict(arr)
    assert list(feats.keys()) == DEAI_FEATURE_NAMES
    assert all(np.isfinite(v) for v in feats.values())
    assert feats["tab10_hit"] > 0.90, f"Expected high tab10_hit, got {feats}"
    print("OK test_deai_features:", feats["tab10_hit"])


def test_data_advisor_small_n() -> None:
    df = pd.DataFrame(
        {
            "group": ["Ctrl"] * 4 + ["Treat"] * 4,
            "score": [10.1, 11.2, 9.8, 10.5, 18.2, 19.0, 17.5, 18.8],
        }
    )
    rep = profile_and_advise(df, intent="auto", source_name="small.csv")
    codes = [w["code"] for w in rep["warnings"]]
    assert "SMALL_N_NO_BAR_ONLY" in codes, f"Missing small-n warning: {codes}"
    assert rep["recommendations"][0]["studio_type"] == "bar_dot_delta"
    assert any("plain_bar" in r["chart"] for r in rep["rejected"])
    assert len(rep["stats_checklist"]) >= 5
    print("OK test_data_advisor_small_n:", codes)


def test_taste_memory_isolated() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        r1 = record_feedback(
            verdict="approve",
            chart_type="trajectory_focus_grey",
            palette="focus_grey_blue",
            tags=["clean_hierarchy", "focus_grey"],
            reason="Clear main curve",
            profile_dir=tp,
        )
        r2 = record_feedback(
            verdict="reject",
            chart_type="grouped_comparison",
            palette="default_mpl_compare",
            tags=["tab10_default"],
            reason="Default Matplotlib look",
            profile_dir=tp,
        )
        assert r2["total_entries"] == 2
        md = Path(r1["guide_path"]).read_text(encoding="utf-8")
        assert "clean_hierarchy" in md and "tab10_default" in md and "focus_grey_blue" in md
        print("OK test_taste_memory_isolated")


def test_studio_renderer_all_types() -> None:
    demo = demo_payload()
    for ctype in CHART_TYPES:
        spec = dict(demo["spec"], chart_type=ctype)
        if ctype == "trajectory_focus_grey":
            # Run full dual audit on primary chart
            res, ctype_hdr = render_spec(spec, demo["data"], run_audit=True)
            assert ctype_hdr == "application/json"
            assert isinstance(res, dict) and res["image_b64"]
            assert "critic" in res and "aesthetic" in res and "deai" in res
            assert res["critic"]["score"] is not None
            print(f"  audited {ctype}: critic={res['critic']} aesthetic={res['aesthetic']['score_0_10']}")
        else:
            res, _ = render_spec(spec, demo["data"], run_audit=False)
            assert isinstance(res, dict) and len(res["image_b64"]) > 1000
    # Test grayscale preview + all 4 export formats
    g_res, _ = render_spec(dict(demo["spec"], grayscale_preview=True), demo["data"], run_audit=False)
    assert isinstance(g_res, dict) and len(g_res["image_b64"]) > 1000
    for fmt, mime_prefix in [("png", "image/png"), ("pdf", "application/pdf"), ("svg", "image/svg+xml"), ("py", "text/x-python")]:
        blob, mime = render_spec(demo["spec"], demo["data"], run_audit=False, export_format=fmt)
        assert isinstance(blob, bytes) and len(blob) > 200 and mime.startswith(mime_prefix), (fmt, mime, len(blob))
    print(f"OK test_studio_renderer_all_types ({len(CHART_TYPES)} types + grayscale + 4 exports)")


def test_edge_cases_and_bilingual_portability() -> None:
    # 1. Edge-case image arrays (zero NaN / zero Mean-of-empty-slice warnings)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        for arr in [
            np.full((1, 1, 3), 255, dtype=np.uint8),
            np.zeros((1, 1, 3), dtype=np.uint8),
            np.full((1, 10, 3), 180, dtype=np.uint8),
            np.full((10, 1, 3), 90, dtype=np.uint8),
            np.full((16, 16, 3), 0.5, dtype=np.float32),
        ]:
            r = score_aesthetic_array(arr)
            d = extract_deai_dict(arr, include_diagnostics=True)
            assert 0.0 <= r["score_0_10"] <= 10.0 and np.isfinite(r["score_0_10"])
            assert all(np.isfinite(v) for v in d.values()), d
        bad_warns = [str(w.message) for w in wrec if "empty slice" in str(w.message).lower()]
        assert not bad_warns, bad_warns

    # 2. Unicode path + 16-bit grayscale + RGBA + GB18030 semicolon CSV + Chinese trend intent
    with tempfile.TemporaryDirectory(prefix="tj_v622_") as tmp:
        cjk_dir = Path(tmp) / "中文测试路径"
        cjk_dir.mkdir()

        p_i16 = cjk_dir / "十六位.png"
        Image.fromarray(np.full((80, 120), 50000, dtype=np.uint16)).save(p_i16)
        assert np.isfinite(score_aesthetic_image(p_i16)["score_0_10"])
        assert all(np.isfinite(v) for v in extract_deai_dict(p_i16, include_diagnostics=True).values())

        p_rgba = cjk_dir / "透明.png"
        rgba = np.zeros((80, 120, 4), dtype=np.uint8)
        rgba[20:60, 30:90] = [11, 79, 138, 255]
        Image.fromarray(rgba).save(p_rgba)
        assert np.isfinite(score_aesthetic_image(p_rgba)["score_0_10"])

        p_csv = cjk_dir / "中文分号.csv"
        p_csv.write_bytes("组别;得分\n对照;10.1\n对照;11.0\n实验;18.2\n实验;19.4\n".encode("gb18030"))
        df_gb = load_table(p_csv)
        assert df_gb.shape == (4, 2)
        rep_gb = profile_and_advise(df_gb, source_name=p_csv.name)
        assert any(w["code"] == "SMALL_N_NO_BAR_ONLY" for w in rep_gb["warnings"])

        df_trend_zh = pd.DataFrame({"年份": [2020, 2021, 2022, 2023], "准确率": [70.1, 75.4, 81.2, 85.0]})
        assert profile_and_advise(df_trend_zh)["intent"] == "trend"

        df_bool = pd.DataFrame({"flag": [True, False, True, False], "val": [1.0, 2.0, 3.0, 4.0]})
        assert "flag" not in profile_and_advise(df_bool)["profile"]["numeric_cols"]

        # Corrupt JSONL line + string tags coercion + CJK text
        tdir = cjk_dir / "taste"
        tdir.mkdir()
        (tdir / "taste_log.jsonl").write_text("{corrupt\n", encoding="utf-8")
        fb = record_feedback("approve", chart_type="bar_dot_delta", palette="okabe_ito", tags="中文标签", reason="清晰", profile_dir=tdir)
        assert fb["total_entries"] == 1 and "中文标签" in Path(fb["guide_path"]).read_text(encoding="utf-8")

    # 3. Studio dirty-data clamping, negative bars, small-scale forest, constant-x OLS, CJK PNG+PDF
    demo = demo_payload()
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        for ctype in CHART_TYPES:
            spec = dict(demo["spec"], chart_type=ctype, width_mm=9999, font_pt=-5, aspect=0.01)
            dirty = {
                "series": [{"name": "Bad", "x": [1, 2], "y": [float("nan"), float("inf")]}],
                "groups": [{"name": "G1", "values": []}, {"name": "G2", "values": [float("nan"), 3.0]}],
                "scatter": {"x": [5.0, 5.0, 5.0], "y": [1.0, 2.0, 3.0]},
            }
            res, _ = render_spec(spec, dirty, run_audit=False)
            assert len(res["image_b64"]) > 500
        # Explicit empty lists should render cleanly without silent demo fallback
        res_empty, _ = render_spec(dict(demo["spec"], chart_type="bar_dot_delta"), {"groups": []}, run_audit=False)
        assert len(res_empty["image_b64"]) > 500
        # Negative bar values + small-scale [0.01, 0.08] forest
        res_neg, _ = render_spec(dict(demo["spec"], chart_type="bar_dot_delta"), {"groups": [{"name": "对照", "values": [-3.1, -1.5]}, {"name": "实验", "values": [2.2, 4.0]}]}, run_audit=False)
        assert len(res_neg["image_b64"]) > 500
        res_sm, _ = render_spec(dict(demo["spec"], chart_type="dot_ci_forest", ylabel="组别"), {"groups": [{"name": "对照", "values": [0.015, 0.022, 0.019]}, {"name": "联合", "values": [0.071, 0.079, 0.075]}]}, run_audit=False)
        assert len(res_sm["image_b64"]) > 500
        # Hero index preserved when an earlier series is dropped as all-NaN
        res_hero, _ = render_spec(
            dict(demo["spec"], chart_type="trajectory_focus_grey", hero_index=1),
            {"series": [{"name": "Drop", "x": [1, 2], "y": [float("nan"), float("nan")]}, {"name": "Hero", "x": [1, 2], "y": [10, 20]}]},
            run_audit=False,
        )
        assert len(res_hero["image_b64"]) > 500
        # CJK mixed EN + symbols audit + PDF export
        zh_spec = dict(demo["spec"], chart_type="bar_dot_delta", title="实验组高于对照组 (CO₂, 25°C)", subtitle="均值 ± SD，n=3", xlabel="处理组别", ylabel="响应值")
        zh_data = {"groups": [{"name": "对照", "values": [1, 2, 3]}, {"name": "实验", "values": [5, 6, 7]}]}
        zh_res, _ = render_spec(zh_spec, zh_data, run_audit=True)
        assert zh_res["critic"]["verdict"] in ("PASS", "WARN"), zh_res["critic"]
        zh_pdf, _ = render_spec(zh_spec, zh_data, export_format="pdf")
        assert zh_pdf[:4] == b"%PDF"
        # Exported .py executes cleanly (not just compile() — catches JSON true/false/null!)
        py_blob, _ = render_spec(zh_spec, zh_data, export_format="py")
        py_text = py_blob.decode("utf-8")
        compile(py_text, "exported_zh_figure.py", "exec")
        with tempfile.TemporaryDirectory(prefix="tj_pyrun_") as rtmp:
            rp = Path(rtmp) / "run_fig.py"
            rp.write_text(py_text, encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent.parent))
            cp = subprocess.run([sys.executable, str(rp)], cwd=rtmp, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            assert cp.returncode == 0, f"Exported .py failed: {cp.stderr}"
            assert (Path(rtmp) / "figure_out.png").exists()
            assert (Path(rtmp) / "figure_out.pdf").read_bytes()[:4] == b"%PDF"
            assert (Path(rtmp) / "figure_out.svg").exists()
        # Verify V6.3 shape-for-box template (EN + ZH) + box-soup diagnostic detector
        from templates.shape_for_box import plot_shape_for_box_architecture
        from templates.topjournal_styles import plot_nature_stage_architecture
        from aesthetic.deai_features import _load_rgb_array

        with tempfile.TemporaryDirectory(prefix="tj_sfb_t_") as stmp:
            stp = Path(stmp)
            leg_stages = [
                {"header": "(a) A", "nodes": [{"title": "Step 1", "detail": "in", "tone": "sky"}, {"title": "Step 2", "detail": "ref", "tone": "sky"}]},
                {"header": "(b) B", "nodes": [{"title": "Step 3", "detail": "eng", "tone": "mint"}, {"title": "Step 4", "detail": "opt", "tone": "lavender"}]},
                {"header": "(c) C", "nodes": [{"title": "Step 5", "detail": "gate", "tone": "amber"}, {"title": "Step 6", "detail": "score", "tone": "coral"}]},
            ]
            b_png, _ = plot_nature_stage_architecture(leg_stages, [("A", "sky"), ("B", "mint")], "Legacy Box Grid", stp / "b")
            a_png, a_pdf = plot_shape_for_box_architecture(
                nodes=[
                    {"id": "n1", "x": 1.0, "y": 2.4, "glyph": "corpus_cards", "title": "图库 Corpus"},
                    {"id": "n2", "x": 1.0, "y": 1.0, "glyph": "table", "title": "数据 CSV", "bold": True},
                    {"id": "n3", "x": 3.1, "y": 2.4, "glyph": "neural_layers", "title": "网络 Layers", "layer_states": ["frozen", "frozen", "active", "active"]},
                    {"id": "n4", "x": 3.1, "y": 1.0, "glyph": "database", "title": "缓存 Cache"},
                    {"id": "n5", "x": 5.0, "y": 2.4, "glyph": "shield_gate", "layout": "side", "title": "Critic", "bar_fill": 0.8},
                    {"id": "n6", "x": 5.0, "y": 1.0, "glyph": "radar_pentagon", "layout": "side", "title": "Aesthetic", "swatches": ["#0B4F8A", "#9AA5B1"]},
                    {"id": "n7", "x": 7.9, "y": 1.9, "glyph": "stacked_files", "title": "Output"},
                ],
                edges=[
                    {"pts": [(1.5, 2.4), (2.5, 2.4)], "style": "dashed", "label": "参考", "label_pos": (2.0, 2.55)},
                    {"pts": [(1.5, 1.0), (2.6, 1.0)], "style": "dotted"},
                    {"pts": [(3.7, 2.4), (4.3, 2.4)], "style": "primary", "label": "双审", "label_pos": (4.0, 2.55)},
                    {"pts": [(7.1, 1.9), (7.5, 1.9)], "style": "primary"},
                ],
                title="双语以形换框模板测试 (Shape-for-Box)",
                focus_zone={"rect": (4.38, 0.35, 2.66, 2.8), "isolation_label": "隔离 · Isolated"},
                out_stem=stp / "a",
                save_svg=True,
            )
            assert a_png.exists() and a_pdf.read_bytes()[:4] == b"%PDF" and (stp / "a.svg").exists()
            bs_b = compute_box_soup_metrics(_load_rgb_array(b_png))
            bs_a = compute_box_soup_metrics(_load_rgb_array(a_png))
            assert bs_b["box_soup_risk"] > bs_a["box_soup_risk"], (bs_b, bs_a)
            assert bs_b["box_soup_risk"] >= 0.8 and bs_a["box_soup_risk"] <= 0.3, (bs_b, bs_a)

        # Test Studio shape_for_box_arch live A/B: De-AI vs default 6-box soup + morandi_earth palette
        from templates.topjournal_styles import MORANDI_EARTH, MORANDI_STYLES, get_morandi_cmaps, style_clean_3d_axes
        seq_cm, div_cm = get_morandi_cmaps()
        assert seq_cm is not None and div_cm is not None and MORANDI_EARTH["primary"] == "#486E91"
        assert set(MORANDI_STYLES.keys()) == {"primary", "feasible", "optimum", "baseline"}
        m_res, _ = render_spec(dict(demo["spec"], chart_type="trajectory_focus_grey", palette="morandi_earth"), demo["data"], run_audit=True)
        assert m_res["critic"]["verdict"] == "PASS", m_res["critic"]
        s_good, _ = render_spec(dict(demo["spec"], chart_type="shape_for_box_arch", palette="focus_grey_blue"), demo["data"], run_audit=True)
        s_bad, _ = render_spec(dict(demo["spec"], chart_type="shape_for_box_arch", palette="default_mpl_compare"), demo["data"], run_audit=True)
        assert s_good["critic"]["verdict"] == "PASS", s_good["critic"]
        assert s_bad["deai"]["box_soup_risk"] > s_good["deai"]["box_soup_risk"], (s_bad["deai"], s_good["deai"])
        bad_warns = [str(w.message) for w in wrec if any(k in str(w.message).lower() for k in ("empty slice", "missing from font", "glyph"))]
        assert not bad_warns, bad_warns
    print(f"OK test_edge_cases_and_bilingual_portability (ZH critic={zh_res['critic']['score']} [{zh_res['critic']['verdict']}])")


def test_studio_http_server() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        old_env = os.environ.get("TOPJOURNAL_PROFILE_DIR")
        os.environ["TOPJOURNAL_PROFILE_DIR"] = tmp
        srv = make_server("127.0.0.1", 0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            html = urllib.request.urlopen(base + "/?v=check", timeout=10).read().decode("utf-8")
            assert "Interactive Figure Studio" in html
            demo = json.loads(urllib.request.urlopen(base + "/api/demo", timeout=10).read().decode("utf-8"))
            assert len(demo["chart_types"]) == 6

            def post(path: str, payload: object) -> bytes:
                req = urllib.request.Request(
                    base + path,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                return urllib.request.urlopen(req, timeout=40).read()

            def expect_status(path: str, payload: object, code: int) -> None:
                try:
                    post(path, payload)
                    raise AssertionError(f"Expected HTTP {code} for {path}")
                except urllib.error.HTTPError as exc:
                    assert exc.code == code, (path, exc.code)

            rend = json.loads(post("/api/render", {"spec": demo["spec"], "data": demo["data"], "run_audit": False}).decode("utf-8"))
            assert len(rend["image_b64"]) > 1000

            pdf = post("/api/export/pdf", {"spec": demo["spec"], "data": demo["data"]})
            assert pdf[:4] == b"%PDF"

            # UTF-8 CSV and GB18030 semicolon CSV via csv_b64 (Excel-on-Windows path)
            adv = json.loads(post("/api/advise", {"csv_text": "grp,val\nA,1\nA,2\nB,5\nB,6\n", "filename": "t.csv"}).decode("utf-8"))
            assert any(w["code"] == "SMALL_N_NO_BAR_ONLY" for w in adv["report"]["warnings"])

            gb_b64 = base64.b64encode("组别;得分\n对照;1\n对照;inf\n实验;5\n实验;6\n".encode("gb18030")).decode("ascii")
            adv_gb = json.loads(post("/api/advise", {"csv_b64": gb_b64, "filename": "数据.csv"}).decode("utf-8"))
            assert adv_gb["data"]["groups"][0]["name"] == "对照"
            assert adv_gb["data"]["groups"][0]["values"] == [1.0]

            # Security & edge HTTP status checks
            try:
                urllib.request.urlopen(base + "/../../etc/passwd", timeout=5)
                raise AssertionError("Expected 404 on traversal")
            except urllib.error.HTTPError as exc:
                assert exc.code == 404
            expect_status("/api/render", ["not-a-dict"], 400)
            expect_status("/api/export/exe", {}, 400)
            expect_status("/api/feedback", {"verdict": "invalid"}, 400)
            expect_status("/api/advise", {"csv_text": "   "}, 400)

            fb = json.loads(
                post(
                    "/api/feedback",
                    {"verdict": "approve", "chart_type": "trajectory_focus_grey", "palette": "focus_grey_blue", "tags": "focus_grey", "reason": "ok"},
                ).decode("utf-8")
            )
            assert fb["ok"] is True and "focus_grey" in fb["markdown"]

            # Concurrent render + audit safety
            def hit(ctype: str) -> dict:
                return json.loads(post("/api/render", {"spec": dict(demo["spec"], chart_type=ctype), "data": demo["data"], "run_audit": True}).decode("utf-8"))

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                outs = list(ex.map(hit, CHART_TYPES[:4]))
            assert all(o["critic"]["score"] is not None for o in outs)
            print(f"OK test_studio_http_server (ephemeral port {port})")
        finally:
            srv.shutdown()
            srv.server_close()
            if old_env is None:
                os.environ.pop("TOPJOURNAL_PROFILE_DIR", None)
            else:
                os.environ["TOPJOURNAL_PROFILE_DIR"] = old_env


if __name__ == "__main__":
    test_deai_features()
    test_data_advisor_small_n()
    test_taste_memory_isolated()
    test_studio_renderer_all_types()
    test_edge_cases_and_bilingual_portability()
    test_studio_http_server()
    print("ALL V6.2 TESTS PASSED")
