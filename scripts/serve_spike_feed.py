"""Private TLS transport for the append-only spike archive. Only compact records are exported."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gzip
import json
import os
from pathlib import Path
import ssl
from urllib.parse import urlsplit, parse_qs
from scripts.p90_dashboard import snapshot

ROOT = Path("live-chronos/spike-pair")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.client_address[0] not in self.server.allowed:
            self.send_error(403)
            return
        url = urlsplit(self.path)
        if url.path == "/v1/p90-dashboard":
            try:
                body = json.dumps(snapshot(), allow_nan=False).encode()
            except (OSError, ValueError, KeyError, IndexError):
                self.send_error(503, "P90 archive unavailable")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if url.path != "/v1/records":
            self.send_error(404)
            return
        try:
            after = int(parse_qs(url.query).get("after", ["0"])[0])
            if after < 0:
                raise ValueError
        except ValueError:
            self.send_error(400)
            return
        files = sorted(
            p
            for p in ROOT.glob("[0-9]*_*.json.gz")
            if int(p.name.split("_")[0]) > after
        )
        rows = []
        for path in files[:64]:
            with gzip.open(path, "rt") as stream:
                rows.append(json.load(stream))
        body = json.dumps({"records": rows}, allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    server = ThreadingHTTPServer((os.environ["SPIKE_LISTEN"], 8769), Handler)
    server.allowed = set(os.environ["SPIKE_READERS"].split(","))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(
        "live-chronos/spike-tls/server.pem", "live-chronos/spike-tls/server.key"
    )
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    server.serve_forever()
