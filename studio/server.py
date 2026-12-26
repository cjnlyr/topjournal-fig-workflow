"""Lightweight offline-capable local HTTP server for Interactive Figure Studio.

Security guarantees:
- Binds strictly to 127.0.0.1 (localhost only).
- Zero arbitrary code execution (declarative JSON FigureSpec only).
- Strict request body limit (8 MB).
"""

from __future__ import annotations

import argparse
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from aesthetic.taste_memory import rebuild_living_guide, record_feedback
from workflow.data_advisor import profile_and_advise

from .renderer import CHART_TYPES, PALETTES, demo_payload, render_spec

MAX_BODY_BYTES = 8 * 1024 * 1024
INDEX_HTML = Path(__file__).resolve().parent / "index.html"


def _df_to_studio_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Convert an uploaded table into Studio plot structures cleanly."""
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    out: Dict[str, Any] = {}

    if cat_cols and num_cols:
        gcol, vcol = cat_cols[0], num_cols[0]
        groups = []
        for gname, sub in df.groupby(gcol, sort=False):
            vals = pd.to_numeric(sub[vcol], errors="coerce").dropna().tolist()
            if vals:
                groups.append({"name": str(gname)[:24], "values": [round(float(x), 4) for x in vals[:200]]})
        if groups:
            out["groups"] = groups[:8]

    if len(num_cols) >= 2:
        xcol = num_cols[0]
        xs_raw = pd.to_numeric(df[xcol], errors="coerce")
        series = []
        for ycol in num_cols[1:6]:
            ys_raw = pd.to_numeric(df[ycol], errors="coerce")
            mask = xs_raw.notna() & ys_raw.notna()
            if int(mask.sum()) >= 2:
                series.append(
                    {
                        "name": str(ycol)[:20],
                        "x": [round(float(v), 4) for v in xs_raw[mask].tolist()[:200]],
                        "y": [round(float(v), 4) for v in ys_raw[mask].tolist()[:200]],
                    }
                )
        if series:
            out["series"] = series
            out["scatter"] = {"x": series[0]["x"], "y": series[0]["y"]}

    # Fallback if only 1 numeric col
    if not out and num_cols:
        vals = pd.to_numeric(df[num_cols[0]], errors="coerce").dropna().tolist()[:200]
        out["groups"] = [{"name": str(num_cols[0])[:24], "values": [round(float(v), 4) for v in vals]}]
        out["series"] = [{"name": str(num_cols[0])[:20], "x": list(range(len(vals))), "y": [round(float(v), 4) for v in vals]}]
    return out


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(self, status: int, body: bytes, content_type: str, extra_headers: Dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError("Invalid or oversized request body")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
            return
        if self.path == "/api/demo":
            payload = demo_payload()
            payload["palettes"] = list(PALETTES.keys())
            payload["chart_types"] = CHART_TYPES
            self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
            return
        if self.path == "/api/style-guide":
            gp = rebuild_living_guide()
            self._send(200, json.dumps({"path": str(gp), "markdown": gp.read_text(encoding="utf-8")}).encode("utf-8"), "application/json")
            return
        self._send(404, b'{"error":"not found"}', "application/json")

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._read_json()
        except Exception as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
            return

        if self.path == "/api/render":
            try:
                res, ctype = render_spec(body.get("spec", {}), body.get("data", {}), run_audit=bool(body.get("run_audit", True)))
                self._send(200, json.dumps(res).encode("utf-8"), ctype)
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
            return

        if self.path.startswith("/api/export/"):
            fmt = self.path.split("/api/export/", 1)[1].strip().lower()
            if fmt not in ("png", "pdf", "svg", "py"):
                self._send(400, b'{"error":"unsupported export format"}', "application/json")
                return
            try:
                blob, ctype = render_spec(body.get("spec", {}), body.get("data", {}), run_audit=False, export_format=fmt)
                assert isinstance(blob, bytes)
                self._send(
                    200,
                    blob,
                    ctype,
                    {"Content-Disposition": f'attachment; filename="topjournal_figure.{fmt}"'},
                )
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
            return

        if self.path == "/api/advise":
            try:
                csv_text = str(body.get("csv_text", ""))
                name = str(body.get("filename", "upload.csv"))
                intent = str(body.get("intent", "auto"))
                df = pd.read_csv(io.StringIO(csv_text), sep=None, engine="python")
                report = profile_and_advise(df, intent=intent, source_name=name)
                studio_data = _df_to_studio_data(df)
                self._send(200, json.dumps({"report": report, "data": studio_data}).encode("utf-8"), "application/json")
            except Exception as exc:
                self._send(400, json.dumps({"error": f"Failed to parse CSV: {exc}"}).encode("utf-8"), "application/json")
            return

        if self.path == "/api/feedback":
            try:
                res = record_feedback(
                    verdict=str(body.get("verdict", "")),
                    chart_type=str(body.get("chart_type", "unknown")),
                    palette=str(body.get("palette", "")),
                    tags=body.get("tags") or [],
                    reason=str(body.get("reason", "")),
                    spec=body.get("spec"),
                )
                gp = Path(res["guide_path"])
                res["markdown"] = gp.read_text(encoding="utf-8")
                self._send(200, json.dumps(res).encode("utf-8"), "application/json")
            except Exception as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
            return

        self._send(404, b'{"error":"not found"}', "application/json")


def make_server(host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch local Interactive Figure Studio (100% offline).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    srv = make_server("127.0.0.1", args.port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"topjournal Figure Studio running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
