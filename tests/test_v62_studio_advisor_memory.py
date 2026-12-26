"""End-to-end automated tests for V6.2 (De-AI 12-d, Data Advisor, Taste Memory, Studio)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from aesthetic.deai_features import DEAI_FEATURE_NAMES, extract_deai_dict
from aesthetic.taste_memory import record_feedback
from studio.renderer import CHART_TYPES, demo_payload, render_spec
from studio.server import make_server
from workflow.data_advisor import profile_and_advise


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
    print("OK test_studio_renderer_all_types (5 types + grayscale + 4 exports)")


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
            html = urllib.request.urlopen(base + "/", timeout=10).read().decode("utf-8")
            assert "Interactive Figure Studio" in html
            demo = json.loads(urllib.request.urlopen(base + "/api/demo", timeout=10).read().decode("utf-8"))
            assert len(demo["chart_types"]) == 5

            def post(path: str, payload: dict) -> bytes:
                req = urllib.request.Request(
                    base + path,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                return urllib.request.urlopen(req, timeout=40).read()

            rend = json.loads(post("/api/render", {"spec": demo["spec"], "data": demo["data"], "run_audit": False}).decode("utf-8"))
            assert len(rend["image_b64"]) > 1000

            pdf = post("/api/export/pdf", {"spec": demo["spec"], "data": demo["data"]})
            assert pdf[:4] == b"%PDF"

            adv = json.loads(post("/api/advise", {"csv_text": "grp,val\nA,1\nA,2\nB,5\nB,6\n", "filename": "t.csv"}).decode("utf-8"))
            assert any(w["code"] == "SMALL_N_NO_BAR_ONLY" for w in adv["report"]["warnings"])

            fb = json.loads(
                post(
                    "/api/feedback",
                    {"verdict": "approve", "chart_type": "trajectory_focus_grey", "palette": "focus_grey_blue", "tags": ["focus_grey"], "reason": "ok"},
                ).decode("utf-8")
            )
            assert fb["ok"] is True and "focus_grey" in fb["markdown"]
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
    test_studio_http_server()
    print("ALL V6.2 TESTS PASSED")
