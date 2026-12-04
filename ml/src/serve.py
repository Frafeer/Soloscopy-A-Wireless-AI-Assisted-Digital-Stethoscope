"""A small local HTTP server around ``predict.py``, for the app's front end.

Start it from the repository root (venv active)::

    python ml/src/serve.py                         # http://127.0.0.1:8000
    python ml/src/serve.py --port 5000
    python ml/src/serve.py --host 0.0.0.0          # reachable from a phone on the same Wi-Fi
    python ml/src/serve.py --model ml/artifacts/heart_adaboost/heart_model.pkl

Endpoints (JSON in the answer):

  GET  /health   {"status": "ok", "model": {...}}      is the server alive?
  POST /predict  body = the bytes of a .wav file        -> the prediction

Example::

    curl -X POST --data-binary @recording.wav http://127.0.0.1:8000/predict

A prediction looks like::

    {"label": "normal" | "abnormal" | "unsure", "score": 0.31 | null,
     "threshold": 0.27, "reason": "", "n_cycles": 24,
     "heart_rate_bpm": 72.4, "duration_s": 30.0}

Errors are ``{"error": "..."}`` with status 400 (bad audio / empty body), 404,
405, 411 (no Content-Length) or 413 (too large).

Choices (mine): only the Python standard library is used for the server, so
nothing extra is installed; the audio is sent as the raw request body (no
multipart); the server listens on 127.0.0.1 only unless ``--host`` is given;
there is no login, so do not expose it to the internet. ``--cors`` adds the
header a browser-based front end needs.

Research prototype: not for diagnosis (see ``predict.py``).
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from export.model_bundle import Bundle
from predict import load_model, predict_wav_bytes

__all__ = ["make_server", "DEFAULT_MAX_BYTES"]

DEFAULT_MAX_BYTES = 30 * 1024 * 1024        # 30 MB: a few minutes of 44.1 kHz audio


def make_server(bundle: Bundle, host: str = "127.0.0.1", port: int = 8000,
                max_bytes: int = DEFAULT_MAX_BYTES, cors: bool = False) -> ThreadingHTTPServer:
    """Builds (but does not start) the HTTP server.

    Args:
        bundle: A loaded model bundle.
        host: Address to listen on (``"127.0.0.1"`` = this computer only).
        port: Port; 0 lets the system choose a free one (see ``server_address``).
        max_bytes: Largest request body accepted.
        cors: Send ``Access-Control-Allow-Origin: *`` (for browser front ends).

    Returns:
        A ``ThreadingHTTPServer``; call ``serve_forever()`` to run it and
        ``shutdown()`` to stop it.
    """
    info = {"threshold": bundle.threshold, "n_features": len(bundle.feature_names),
            "min_duration_s": bundle.min_duration_s, "trained_on": bundle.info.get(
                "trained_on_databases"), "warning": bundle.info.get("warning")}

    class Handler(BaseHTTPRequestHandler):
        server_version = "SoloscopyML/1"

        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def _drain(self, size: int) -> None:
            """Reads and discards a rejected body so the client can read our answer.

            At most ``4 * max_bytes`` are read; beyond that the connection is
            simply closed.
            """
            left = min(size, 4 * max_bytes)
            while left > 0:
                chunk = self.rfile.read(min(65536, left))
                if not chunk:
                    break
                left -= len(chunk)

        def do_OPTIONS(self) -> None:                        # browser pre-flight
            self.send_response(204)
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": info})
            elif self.path == "/predict":
                self._send(405, {"error": "use POST with the .wav bytes as the body"})
            else:
                self._send(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:
            length = self.headers.get("Content-Length")
            size = int(length) if length is not None and length.isdigit() else None
            if self.path != "/predict":
                self._drain(size or 0)
                self._send(404, {"error": f"unknown path {self.path}"})
                return
            if size is None:
                self._send(411, {"error": "Content-Length header is required"})
                return
            if size > max_bytes:
                self._drain(size)
                self._send(413, {"error": f"body is {size} bytes; the limit is {max_bytes}"})
                return
            if size == 0:
                self._send(400, {"error": "empty body: send the bytes of a .wav file"})
                return
            body = self.rfile.read(size)
            try:
                self._send(200, predict_wav_bytes(body, bundle).to_dict())
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:                          # never leak a traceback
                self.log_error("prediction failed: %r", exc)
                self._send(500, {"error": "internal error while predicting"})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: Optional[list[str]] = None) -> int:
    """Command line: load the model and serve it.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Exit code: 0 after Ctrl+C, 2 on bad input.
    """
    import config as cfg

    default_model = cfg.ML_DIR / "artifacts" / cfg.DEPLOY["bundle_name"]
    parser = argparse.ArgumentParser(description="Serve the heart model over HTTP.")
    parser.add_argument("--model", default=str(default_model),
                        help="bundle folder or .pkl file (default: %(default)s)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cors", action="store_true", help="allow browser front ends")
    args = parser.parse_args(argv)
    try:
        bundle = load_model(args.model)
        server = make_server(bundle, args.host, args.port, cors=args.cors)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Cannot start: {exc}")
        return 2
    print(f"Model {Path(args.model).name}: threshold {bundle.threshold:.3f}, "
          f"trained on {bundle.info.get('trained_on_databases')}")
    print(f"Serving on http://{args.host}:{server.server_address[1]}   "
          "(POST a .wav to /predict, GET /health; Ctrl+C stops)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
