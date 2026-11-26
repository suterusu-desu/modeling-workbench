"""Workspace-bound visual review on loopback. Decisions refer to exact evidence."""

import json
import mimetypes
import subprocess
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import workspace as ws


def decide(root, gate, action, candidate, note, revision):
    if type(revision) is not int or gate not in ("1", "2", "3"):
        raise ValueError("Expected gate and project revision")
    if action not in {"approve", "revise"} or (action == "revise" and not note.strip()):
        raise ValueError("Describe the requested change")
    with ws.change(root, revision) as state:
        decisions = state["decisions"]
        if gate == "1":
            if not state["turnaround"]:
                raise ValueError("Register eight turnaround views first")
            target = state["turnaround"]["sheet"]
            if action == "revise":
                state["selected"] = None
                decisions.pop("2", None)
                decisions.pop("3", None)
        else:
            if candidate not in state["candidates"]:
                raise ValueError("Choose an imported candidate")
            target = candidate
            if gate == "2":
                if state["concept"] and decisions.get("1", {}).get("action") != "approve":
                    raise ValueError("Review the current turnaround first")
                selected = candidate if action == "approve" else None
                if selected != state["selected"]:
                    decisions.pop("3", None)
                state["selected"] = selected
            elif candidate != state["selected"]:
                raise ValueError("Select this candidate at Gate 2 first")
            elif action == "approve" and state["candidates"][candidate].get("face_test", {}).get("geometry_pass") is False:
                raise ValueError("Resolve reported facial intersections or mouth visibility before sign-off")
            elif action == "approve" and not state["candidates"][candidate]["pose"]:
                raise ValueError("Capture a rig pose before signing off")
        decisions[gate] = {"action": action, "target": target, "note": note.strip()}
    return ws.read(root)


def media_paths(state):
    paths = set()
    if state["concept"]:
        paths.add(state["concept"])
    if turn := state["turnaround"]:
        paths.update([turn["sheet"], *turn["views"].values()])
    for entry in state["candidates"].values():
        paths.update([entry["sheet"], entry["report"], entry["upper"], *entry["frames"]])
        if face := entry.get("face_test"):
            paths.update(face[k] for k in ("sheet", "report", "glb", "binding", "license", "bone_blink") if k in face)
        if entry["pose"]:
            paths.add(entry["pose"]["image"])
    return paths


def server(root, port):
    ws.read(root)
    assets = Path(__file__).with_name("ui")

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, data, mime="application/json"):
            if mime == "application/json" and not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; object-src 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def local_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.local_host():
                return self.send(403, {"error": "Loopback host required"})
            route = unquote(urlsplit(self.path).path)
            try:
                if route == "/api/project":
                    return self.send(200, ws.read(root))
                if route in ("/", "/style.css", "/app.js"):
                    path = assets / (route[1:] or "index.html")
                elif route.startswith("/media/") and route[7:] in media_paths(ws.read(root)):
                    path = ws.local(root, route[7:])
                else:
                    return self.send(404, {"error": "Unknown resource"})
                self.send(
                    200,
                    path.read_bytes(),
                    mimetypes.guess_type(path)[0] or "application/octet-stream",
                )
            except (OSError, ValueError) as exc:
                self.send(404, {"error": str(exc)})

        def do_POST(self):
            expected = f"http://127.0.0.1:{self.server.server_port}"
            if not self.local_host() or self.headers.get("Origin") != expected:
                return self.send(403, {"error": "Local review origin required"})
            if self.path not in ("/api/decision", "/api/face-test"):
                return self.send(404, {"error": "Unknown operation"})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 16384 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a small JSON decision")
                body = json.loads(self.rfile.read(size))
                if self.path == "/api/face-test":
                    from .face_rig import face_test
                    current = ws.read(root)
                    if current["revision"] != body.get("revision") or not current["selected"] or current["selected"] != body.get("candidate"):
                        raise ValueError("Reload Gate 3 and select the current candidate")
                    face_test(root, current["selected"], revision=current["revision"])
                    return self.send(200, ws.read(root))
                self.send(200, decide(root, **body))
            except (TypeError, AttributeError, OSError, ValueError, subprocess.SubprocessError) as exc:
                self.send(409, {"error": str(exc)})

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(root, port=8765, open_browser=True):
    with server(root, port) as http:
        url = f"http://127.0.0.1:{http.server_port}/"
        print(url, flush=True)
        if open_browser:
            webbrowser.open(url)
        http.serve_forever()
