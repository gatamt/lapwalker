"""The training app's server: shows the runs in a runs folder as a web page.

    python app/server.py [--runs runs] [--port 8790] [--open]

It only reads. A run is a folder the trainer wrote with --out: live/ (poses and numbers of every iteration),
viewer/ (the robot's geometry), run_config.json (the settings and the task) and train.jsonl.

    GET /api/runs                          the runs, newest first
    GET /api/run/<run>/info                live/meta.json and run_config.json
    GET /api/run/<run>/status              whether the trainer lives and which iterations' poses are on disk
    GET /api/run/<run>/metrics?since=N     metrics.jsonl from line N on
    GET /api/run/<run>/frames[?iteration=K]   the poses of the newest (or K-th) iteration, packed for the GPU
    GET /api/run/<run>/viewer/<file>       model.json and mesh.bin
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

WEB = Path(__file__).resolve().parent / "web"
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
         ".png": "image/png", ".svg": "image/svg+xml", ".txt": "text/plain", ".bin": "application/octet-stream"}
NAME = re.compile(r"^[A-Za-z0-9._-]+$")
FRAMES_MAGIC = 0x3146534D  # "MSF1"
MAX_TEXTURE = 4096         # texels per texture row: well inside what WebGL 2 gives on every Mac
ALIVE_SECONDS = 30         # the trainer writes alive.json every 10 s


class Runs:
    """The runs folder, with the packed poses of recent iterations kept in memory."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.lock = threading.Lock()
        self.frames: dict[tuple[str, int], bytes] = {}

    def path(self, run: str) -> Path | None:
        if not NAME.match(run):
            return None
        path = self.folder / run
        return path if (path / "live" / "meta.json").is_file() else None

    def listing(self) -> list[dict]:
        out = []
        if not self.folder.is_dir():
            return out
        for path in self.folder.iterdir():
            meta_file = path / "live" / "meta.json"
            if not meta_file.is_file():
                continue
            try:
                meta = json.loads(meta_file.read_text())
            except (OSError, ValueError):
                continue
            out.append({"name": path.name, "task": meta.get("task"), "robots": meta.get("robots"),
                        "started": meta.get("started_utc"), **self.life(path)})
        out.sort(key=lambda r: r["started"] or "", reverse=True)
        return out

    @staticmethod
    def iterations(path: Path) -> list[int]:
        """The iterations whose poses are on disk, oldest first."""
        return sorted(int(m.group(1)) for f in (path / "live").glob("poses_*.npz") if (m := re.match(r"poses_(\d+)\.npz$", f.name)))

    @staticmethod
    def life(path: Path) -> dict:
        """alive.json: the trainer writes it every 10 s while it runs, and once more with phase "stopped" at the end."""
        file = path / "live" / "alive.json"
        out = {"alive": False, "phase": None, "iteration": None}
        if file.is_file():
            out["alive"] = time.time() - file.stat().st_mtime < ALIVE_SECONDS
            try:
                life = json.loads(file.read_text())
                out["phase"], out["iteration"] = life.get("phase"), life.get("iteration")
            except (OSError, ValueError):  # being replaced right now
                pass
            out["alive"] = out["alive"] and out["phase"] != "stopped"
        return out

    def packed(self, run: str, path: Path, iteration: int) -> bytes:
        key = (run, iteration)
        with self.lock:
            if key in self.frames:
                return self.frames[key]
        data = pack_iteration(path, iteration)
        with self.lock:
            self.frames[key] = data
            while len(self.frames) > 8:
                self.frames.pop(next(iter(self.frames)))
        return data


def colour_codes(flags: np.ndarray, hold: int) -> np.ndarray:
    """Per robot-step: 1 the task marked the step good, 2 the robot failed at this step or within the `hold` steps
    before, 3 a new episode began within the last `hold` steps after the one before ran out of time, 0 otherwise.
    A step's pose is the one the step ended in, so a failed step still shows the robot as it failed."""
    steps = flags.shape[0]
    index = np.arange(steps)[:, None]

    def since(mask: np.ndarray) -> np.ndarray:  # steps since the latest step where mask was set
        return index - np.maximum.accumulate(np.where(mask, index, -10 ** 6), axis=0)

    code = np.where(flags & 64, 1, 0)
    code = np.where(since((flags & 4 != 0) & (flags & 16 != 0)) < hold, 3, code)
    code = np.where(since(flags & 2 != 0) <= hold, 2, code)
    return code.astype(np.float32)


def earlier_flags(path: Path, iteration: int, steps: int, hold: int) -> np.ndarray | None:
    """The flags of the iterations just before, enough to cover `hold` steps, or None where one is missing."""
    parts = []
    for before in range(iteration - 1, iteration - 1 - (hold + steps - 1) // steps, -1):
        file = path / "live" / f"poses_{before}.npz"
        try:
            with np.load(file) as f:
                parts.insert(0, f["flags"].astype(np.int32))
        except (OSError, ValueError, KeyError):  # deleted by the trainer, or never written
            break
    return np.concatenate(parts) if parts else None


def pack_iteration(path: Path, iteration: int) -> bytes:
    """One iteration's poses as one RGBA float texture, plus the display arrows and rewards.

    Header: 8 int32 (magic, iteration, steps, robots, joints, texels per robot-step, robots per texture row, rows
    per step). Then the texture: per robot-step texel 0 = (x, y, z, flags + 256 * colour code), texel 1 = the root
    quaternion (w, x, y, z), then the joint angles four to a texel. Flag bit 7 marks a pose that means nothing:
    the trainer sets it for a robot whose numbers were lost, and it is added here for any pose that is not finite.
    Then float32 arrows (steps x robots x 6) and rewards (steps x robots)."""
    meta = json.loads((path / "live" / "meta.json").read_text())
    with np.load(path / "live" / f"poses_{iteration}.npz") as f:
        origin, pos, quat, joints = f["origin"], f["root_pos"], f["root_quat"], f["joint_pos"]
        target, actual, reward, flags = f["target"], f["actual"], f["reward"], f["flags"].astype(np.int32)
    steps, robots, nj = joints.shape
    texels = 2 + (nj + 3) // 4
    per_row = min(robots, MAX_TEXTURE // texels)
    rows = (robots + per_row - 1) // per_row
    hold = max(1, round(1.0 / float(meta.get("policy_dt_s", 0.02))))
    before = earlier_flags(path, iteration, steps, hold)
    if before is not None and before.shape[1] == robots:
        codes = colour_codes(np.concatenate([before, flags]), hold)[-steps:]
    else:
        codes = colour_codes(flags, hold)
    broken = ~(np.isfinite(pos).all(axis=2) & np.isfinite(quat).all(axis=2) & np.isfinite(joints).all(axis=2))
    body = np.zeros((steps, rows * per_row, texels * 4), np.float32)
    body[:, :robots, 0:3] = pos + np.c_[origin[:, :2], np.zeros(robots)][None]
    body[:, :robots, 3] = (flags | np.where(broken, 128, 0)) + 256 * codes
    body[:, :robots, 4:8] = quat
    body[:, :robots, 8:8 + nj] = joints
    body[~np.isfinite(body)] = 0
    head = struct.pack("<8i", FRAMES_MAGIC, iteration, steps, robots, nj, texels, per_row, rows)
    arrows = np.concatenate([target, actual], axis=2).astype(np.float32)
    return head + body.tobytes() + arrows.tobytes() + reward.astype(np.float32).tobytes()


def read_lines(path: Path, since: int) -> tuple[list, int]:
    """The JSON lines of a file from line `since` on, and the number of the next line."""
    if not path.is_file():
        return [], since
    lines = path.read_text().splitlines()
    out = []
    for line in lines[since:]:
        try:
            out.append(json.loads(line))
        except ValueError:  # a line being written right now
            break
    return out, since + len(out)


def handler_for(runs: Runs):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status: int = 200) -> None:
            self.send(json.dumps(value).encode(), "application/json", status)

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            query = parse_qs(url.query)
            parts = [p for p in url.path.split("/") if p]
            try:
                if parts[:2] == ["api", "runs"]:
                    return self.send_json(runs.listing())
                if len(parts) >= 4 and parts[:2] == ["api", "run"]:
                    return self.run_request(parts[2], parts[3:], query)
                return self.static(parts)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:  # noqa: BLE001 - one bad file must not stop the server
                self.send_json({"error": str(error)}, 500)

        def run_request(self, run: str, rest: list, query: dict) -> None:
            path = runs.path(run)
            if path is None:
                return self.send_json({"error": f"no run {run}"}, 404)
            if rest == ["info"]:
                config = path / "run_config.json"
                return self.send_json({"meta": json.loads((path / "live" / "meta.json").read_text()),
                                       "config": json.loads(config.read_text()) if config.is_file() else {}})
            if rest == ["status"]:
                found = runs.iterations(path)
                return self.send_json({**runs.life(path), "first": found[0] if found else None,
                                       "last": found[-1] if found else None, "count": len(found)})
            if rest == ["metrics"]:
                lines, following = read_lines(path / "live" / "metrics.jsonl", int(query.get("since", ["0"])[0]))
                return self.send_json({"lines": lines, "next": following})
            if rest == ["frames"]:
                found = runs.iterations(path)
                iteration = int(query["iteration"][0]) if "iteration" in query else (found[-1] if found else None)
                if iteration is None or not (path / "live" / f"poses_{iteration}.npz").is_file():
                    return self.send_json({"error": "no poses yet"}, 404)
                return self.send(runs.packed(run, path, iteration), "application/octet-stream")
            if len(rest) == 2 and rest[0] == "viewer" and rest[1] in ("model.json", "mesh.bin"):
                file = path / "viewer" / rest[1]
                if file.is_file():
                    return self.send(file.read_bytes(), TYPES[file.suffix])
            return self.send_json({"error": "not found"}, 404)

        def static(self, parts: list) -> None:
            file = (WEB / "/".join(parts or ["index.html"])).resolve()
            if WEB not in file.parents or not file.is_file() or file.suffix not in TYPES:
                return self.send_json({"error": "not found"}, 404)
            self.send(file.read_bytes(), TYPES[file.suffix])

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Show training runs in the browser.")
    parser.add_argument("--runs", default=str(Path(__file__).resolve().parent.parent / "runs"), help="the runs folder")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(Runs(Path(args.runs).resolve())))
    url = f"http://127.0.0.1:{args.port}"
    print(f"the training app: {url}  (runs from {Path(args.runs).resolve()}; Ctrl-C stops it)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
