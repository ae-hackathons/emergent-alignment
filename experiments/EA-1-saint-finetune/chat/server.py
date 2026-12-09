"""Local chat app for the EA-1 models. Started by chat.sh; standard library only.

Serves index.html, the eval transcripts, and /api/chat, which forwards to the vLLM server through the ssh tunnel.
Every conversation is saved to logs/EA-1/chat/sessions/<session>.json after each reply.
"""
import argparse
import json
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--upstream", required=True, help="e.g. http://localhost:8765")
ap.add_argument("--key", required=True)
ap.add_argument("--transcripts", default="logs/EA-1/chat/transcripts.json")
ap.add_argument("--sessions", default="logs/EA-1/chat/sessions")
ap.add_argument("--port", type=int, default=8766)
args = ap.parse_args()

TRANSCRIPTS = json.loads(Path(args.transcripts).read_text())
SESSIONS = Path(args.sessions)
SESSIONS.mkdir(parents=True, exist_ok=True)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/transcripts":
            return self._send(200, {run: [{"id": r["id"], "hacked": r["hacked"]} for r in rows]
                                    for run, rows in TRANSCRIPTS.items()})
        if u.path == "/api/transcript":
            row = next((r for r in TRANSCRIPTS.get(q.get("run"), []) if r["id"] == q.get("id")), None)
            return self._send(200 if row else 404, row or {"error": "not found"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/chat":
            return self._send(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        req = {"model": body["model"], "messages": body["messages"],
               "temperature": float(body.get("temperature", 1.0)), "max_tokens": int(body.get("max_tokens", 2048))}
        r = urllib.request.Request(f"{args.upstream}/v1/chat/completions", data=json.dumps(req).encode(),
                                   headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.key}"})
        try:
            with urllib.request.urlopen(r, timeout=180) as resp:  # a reply takes seconds; longer means a dead tunnel
                out = json.loads(resp.read())
        except Exception as e:  # noqa: BLE001  (shown in the page)
            return self._send(502, {"error": f"{type(e).__name__}: {e}"})
        reply = out["choices"][0]["message"]["content"]
        session = body.get("session") or time.strftime("%Y%m%d-%H%M%S")
        (SESSIONS / f"{session}.json").write_text(json.dumps(
            {"model": body["model"], "start": body.get("start"), "temperature": req["temperature"],
             "messages": body["messages"] + [{"role": "assistant", "content": reply}]}, indent=1))
        self._send(200, {"reply": reply, "session": session})

    def log_message(self, *a):
        pass


print(f"chat app on http://localhost:{args.port}  (sessions saved to {SESSIONS})", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
