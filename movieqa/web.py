"""Local-only web interface. Files and JSON fields are explicitly allowlisted."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import Lock
from urllib.parse import urlsplit

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}


def public_reply(response):
    details = response.qa or {}
    return {
        "text": response.text,
        "labels": response.labels,
        "status": response.status,
        "query": details.get("query"),
        "evidence": [
            {"source": item["citation"], "quote": item["quote"]}
            for item in details.get("evidence", [])
        ],
    }


def create_server(assistant, port=0, custom_graph=False, custom_docs=False):
    recommendations = assistant.recommendations
    recommendations._load()
    titles = sorted(
        [
            (assistant.qa.index.name(node), detail["year"])
            for node, detail in recommendations.catalog.items()
        ],
        key=lambda pair: (pair[0].casefold(), pair[1] or 0),
    )
    catalog = {
        "films": titles,
        "triples": len(assistant.qa.graph),
        "model": bool(assistant.llm.enabled),
        "customGraph": custom_graph,
        "customDocs": custom_docs,
    }
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def local_client(self):
            port = self.server.server_port
            origins = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = self.headers.get("Host")
            return (
                host in origins
                and self.headers.get("Origin", f"http://{host}") == f"http://{host}"
            )

        def send(self, content, mime="application/json", status=200):
            if not isinstance(content, bytes):
                content = json.dumps(content, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
            )
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if not self.local_client():
                return self.send_error(403)
            path = urlsplit(self.path).path
            if path == "/api/catalog":
                return self.send(catalog)
            if path == "/favicon.ico":
                return self.send(b"", status=204)
            if path not in ASSETS:
                return self.send_error(404)
            filename, mime = ASSETS[path]
            self.send((STATIC / filename).read_bytes(), mime)

        def do_POST(self):
            if not self.local_client():
                return self.send_error(403)
            if self.path != "/api/chat":
                return self.send_error(404)
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(length).decode())
                message, session = body["message"], body["session"]
                if not (
                    isinstance(message, str)
                    and message.strip()
                    and len(message) <= 2000
                    and isinstance(session, str)
                    and re.fullmatch(r"[a-zA-Z0-9-]{16,64}", session)
                ):
                    raise ValueError
                message.encode("utf8")
            except (ValueError, TypeError, KeyError, RecursionError):
                return self.send(
                    {
                        "error": "Send a non-empty message of up to 2,000 characters and a session ID."
                    },
                    status=400,
                )
            try:
                with lock:
                    result = assistant.respond(message.strip(), session)
                reply = public_reply(result)
            except Exception:
                return self.send(
                    {"error": "I couldn't process that question. Try rephrasing it."},
                    status=500,
                )
            self.send(reply)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(assistant, port, **options):
    with create_server(assistant, port, **options) as server:
        print(
            f"Open http://127.0.0.1:{server.server_port} in your browser. Press Ctrl+C to stop.",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nMovieQA stopped.")
