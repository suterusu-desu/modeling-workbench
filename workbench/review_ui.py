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
        subject = state["turnaround"] if gate == "1" else state["candidates"].get(candidate)
        if action == "approve" and subject and subject.get("art_hold"):
            raise ValueError("Art review hold: " + subject["art_hold"])
        if gate == "1":
            if not state["turnaround"]:
                raise ValueError("Register eight turnaround views first")
            target = state["turnaround"]["sheet"]
            if action == "revise":
                state["selected"] = None
                state["selected_parts"].clear()
                state["assembly"] = None
                for key in ("2", "2-body", "2-head", "2-garment"):
                    decisions.pop(key, None)
                decisions.pop("3", None)
        else:
            if candidate not in state["candidates"]:
                raise ValueError("Choose an imported candidate")
            target = candidate
            if gate == "2":
                if (
                    state["concept"]
                    and decisions.get("1", {}).get("action") != "approve"
                ):
                    raise ValueError("Review the current turnaround first")
                selected = candidate if action == "approve" else None
                slot = state["candidates"][candidate].get("slot")
                if slot in ("body", "head", "garment"):
                    previous = state["selected_parts"].get(slot)
                    if selected:
                        state["selected_parts"][slot] = selected
                    elif previous == candidate:
                        state["selected_parts"].pop(slot)
                    assembly = state.get("assembly")
                    if assembly and (
                        selected
                        and assembly["parts"].get(slot) != selected
                        or action == "revise"
                        and assembly["parts"].get(slot) == candidate
                    ):
                        state["assembly"] = None
                        assembly = None
                    if previous != state["selected_parts"].get(slot):
                        decisions.pop("3", None)
                    state["selected"] = (
                        assembly.get("rig_candidate")
                        if assembly and state["selected_parts"] == assembly["parts"]
                        else None
                    )
                    decisions["2-" + slot] = {
                        "action": action,
                        "target": target,
                        "note": note.strip(),
                    }
                elif selected != state["selected"]:
                    decisions.pop("3", None)
                if slot not in ("body", "head", "garment"):
                    state["selected"] = selected
            elif candidate != state["selected"]:
                raise ValueError("Select this candidate at Gate 2 first")
            elif (
                action == "approve"
                and state["candidates"][candidate]
                .get("face_test", {})
                .get("geometry_pass")
                is False
            ):
                raise ValueError(
                    "Resolve reported facial intersections or mouth visibility before sign-off"
                )
            elif action == "approve" and state["candidates"][candidate].get(
                "assembled_parts"
            ):
                entry = state["candidates"][candidate]
                if not entry.get("face_test", {}).get("geometry_pass") or not entry.get(
                    "layers", {}
                ).get("deformation"):
                    raise ValueError(
                        "Review the facial checks and the walk/garment deformation first"
                    )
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
        if turn.get("garment_sheet"):
            paths.add(turn["garment_sheet"])
    if assembly := state.get("assembly"):
        paths.update(assembly[k] for k in ("seam", "silhouette", "back", "glb"))
    for entry in state["candidates"].values():
        paths.update(
            [entry["sheet"], entry["report"], entry["upper"], *entry["frames"]]
        )
        if motion := entry.get("motion"):
            paths.update(
                motion[k] for k in ("video", "track", "glb", "reference") if k in motion
            )
        if layers := entry.get("layers"):
            paths.update(
                layers[k]
                for k in (
                    "bare_turntable",
                    "dressed_turntable",
                    "bare_expressions",
                    "dressed_expressions",
                    "deformation",
                    "blend",
                    "report",
                )
                if k in layers
            )
        if face := entry.get("face_test"):
            paths.update(face.get("views", {}).values())
            paths.update(
                face[k]
                for k in ("sheet", "report", "glb", "binding", "license", "bone_blink")
                if k in face
            )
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
                elif route.startswith("/media/") and route[7:] in media_paths(
                    ws.read(root)
                ):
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
            if self.path not in ("/api/decision", "/api/face-test", "/api/assembly"):
                return self.send(404, {"error": "Unknown operation"})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if (
                    not 0 < size <= 16384
                    or self.headers.get_content_type() != "application/json"
                ):
                    raise ValueError("Expected a small JSON decision")
                body = json.loads(self.rfile.read(size))
                if self.path == "/api/assembly":
                    import math
                    from .assembly import trial

                    current = ws.read(root)
                    old = current["assembly"]
                    if not old or body.get("revision") != current["revision"]:
                        raise ValueError("Reload the current assembly trial")
                    scale = float(body["head_scale"])
                    offset = [float(v) for v in body["neck_offset"]]
                    if (
                        len(offset) != 3
                        or not all(map(math.isfinite, [scale, *offset]))
                        or scale <= 0
                    ):
                        raise ValueError(
                            "Supply a positive head scale and a finite XYZ neck offset"
                        )
                    trial(
                        root,
                        old["parts"],
                        {**old["fit"], "head_scale": scale, "neck_offset": offset},
                        revision=current["revision"],
                    )
                    return self.send(200, ws.read(root))
                if self.path == "/api/face-test":
                    from .face_rig import face_test

                    current = ws.read(root)
                    if (
                        current["revision"] != body.get("revision")
                        or not current["selected"]
                        or current["selected"] != body.get("candidate")
                    ):
                        raise ValueError(
                            "Reload Gate 3 and select the current candidate"
                        )
                    face_test(root, current["selected"], revision=current["revision"])
                    return self.send(200, ws.read(root))
                self.send(200, decide(root, **body))
            except (
                TypeError,
                AttributeError,
                OSError,
                ValueError,
                subprocess.SubprocessError,
            ) as exc:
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
