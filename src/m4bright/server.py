"""A JSON-lines engine worker for the macOS app (``m4bright serve``).

The app starts one long-lived worker and talks to it over stdin/stdout, one
JSON object per line. Keeping the process (and the loaded AI model) alive
means the tuning lab can render one variant after another in seconds instead
of paying model start-up each time.

Protocol
--------
Request (app → worker)::

    {"id": 7, "method": "preview", "params": {...}}

Replies (worker → app), all tagged with the request id::

    {"id": 7, "event": "progress", "data": {...}}   # zero or more
    {"id": 7, "result": {...}}                       # exactly one of these
    {"id": 7, "error": {"type": "ValueError", "message": "..."}}

``{"id": 8, "method": "cancel", "params": {"target": 7}}`` stops request 7 at
the next window boundary (it then replies with an error of type
``"Cancelled"``). Jobs run one at a time in a background thread so ``cancel``
and cheap queries such as ``hello`` are always answered immediately.

Only protocol JSON is written to stdout; anything libraries print is sent to
stderr, which the app records in its log.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sys
import threading
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from m4bright import __version__

log = logging.getLogger(__name__)


class Cancelled(Exception):
    """Raised inside a job when the app cancels it."""


def _jsonable(value: Any) -> Any:
    """Convert dataclasses, paths, fractions and NumPy scalars for json.dumps."""
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None  # JSON has no inf/nan
    if hasattr(value, "numerator") and hasattr(value, "denominator") and not isinstance(value, int):
        return float(value)
    return value


class Server:
    """The worker: reads requests, runs jobs, writes replies.

    Args:
        out: Stream for protocol output (the real stdout).
    """

    def __init__(self, out: TextIO) -> None:
        self._out = out
        self._lock = threading.Lock()  # one writer at a time
        self._jobs: queue.Queue[dict] = queue.Queue()
        self._cancel: dict[int, threading.Event] = {}
        self._engines: dict[str, Any] = {}

    # ------------------------------------------------------------------ io

    def send(self, message: dict) -> None:
        """Write one JSON line (thread-safe)."""
        line = json.dumps(_jsonable(message), ensure_ascii=False)
        with self._lock:
            self._out.write(line + "\n")
            self._out.flush()

    def serve(self, stdin: TextIO) -> None:
        """Main loop: dispatch requests until stdin closes."""
        worker = threading.Thread(target=self._run_jobs, daemon=True)
        worker.start()
        self.send({"id": 0, "event": "ready", "data": self.hello({})})
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
                rid, method = int(request["id"]), str(request["method"])
                params = request.get("params") or {}
            except (ValueError, KeyError, TypeError) as exc:
                self.send({"id": -1, "error": {"type": "BadRequest", "message": str(exc)}})
                continue
            if method == "cancel":
                event = self._cancel.get(int(params.get("target", -1)))
                if event is not None:
                    event.set()
                self.send({"id": rid, "result": {"cancelled": event is not None}})
            elif method in ("hello", "probe"):
                # Cheap queries are answered straight away, even mid-job.
                self._run(rid, method, params)
            else:
                self._cancel[rid] = threading.Event()
                self._jobs.put({"id": rid, "method": method, "params": params})
        # stdin closed: finish the queued jobs, then exit.
        self._jobs.put({"id": -1, "method": "__quit__", "params": {}})
        worker.join()

    def _run_jobs(self) -> None:
        while True:
            job = self._jobs.get()
            if job["method"] == "__quit__":
                return
            self._run(job["id"], job["method"], job["params"])
            self._cancel.pop(job["id"], None)

    def _run(self, rid: int, method: str, params: dict) -> None:
        handler = getattr(self, method, None)
        if handler is None or method.startswith("_") or method in ("send", "serve"):
            self.send({"id": rid, "error": {"type": "UnknownMethod", "message": method}})
            return
        try:
            result = handler(params, rid) if method not in ("hello", "probe") else handler(params)
            self.send({"id": rid, "result": result})
        except Cancelled:
            self.send({"id": rid, "error": {"type": "Cancelled", "message": "Cancelled"}})
        except Exception as exc:  # report every failure to the app, never crash
            log.error("Request %d (%s) failed:\n%s", rid, method, traceback.format_exc())
            self.send({"id": rid, "error": {"type": type(exc).__name__, "message": str(exc)}})

    def _check(self, rid: int) -> None:
        """Raise Cancelled if request ``rid`` was cancelled."""
        event = self._cancel.get(rid)
        if event is not None and event.is_set():
            raise Cancelled

    # ------------------------------------------------------------ methods

    def hello(self, params: dict) -> dict:
        """Version, machine and engine availability."""
        import importlib.util

        from m4bright import models
        from m4bright.engines.resemble import physical_memory_bytes, recommended_window_seconds

        return {
            "version": __version__,
            "ram_gb": round(physical_memory_bytes() / 2**30, 1),
            "window_seconds": recommended_window_seconds(),
            "engines": {
                "resemble": {"installed": importlib.util.find_spec("mlx") is not None,
                             "downloaded": models.RESEMBLE_MLX.path.exists(),
                             "download_mb": round(models.RESEMBLE_MLX.size / 1e6)},
                "clearvoice": {"installed": importlib.util.find_spec("clearvoice") is not None,
                               "downloaded": (models.MODELS_DIR / "clearvoice").exists(),
                               "download_mb": 660},
            },
        }

    def probe(self, params: dict) -> dict:
        """Describe a book: format, tags, chapters, and a cached cover image."""
        from m4bright import container
        from m4bright.probe import probe
        from m4bright.utils.macos import is_dataless

        path = Path(params["path"])
        if is_dataless(path):
            return {"path": str(path), "dataless": True}
        book = probe(path)
        cover_path = None
        if book.cover is not None:
            cache = _app_cache() / "covers" / _file_key(path)
            cache.mkdir(parents=True, exist_ok=True)
            existing = list(cache.glob("cover.*"))
            cover_path = existing[0] if existing else container.extract_cover(book, cache)
        info = _jsonable(book)
        info["cover_path"] = str(cover_path) if cover_path else None
        info["dataless"] = False
        return info

    def download(self, params: dict, rid: int) -> dict:
        """Download a file from iCloud Drive (if needed) with progress."""
        from m4bright.utils.macos import ensure_downloaded

        path = Path(params["path"])

        def progress(done: int, total: int) -> None:
            self._check(rid)
            self.send({"id": rid, "event": "progress", "data": {"done": done, "total": total}})

        return {"downloaded": ensure_downloaded(path, progress)}

    def overview(self, params: dict, rid: int) -> dict:
        """Loudness envelope of the whole book for the timeline scrubber.

        Decodes at 2 kHz (plenty for an envelope, and fast) and returns the
        RMS level in dB of ``points`` equal slices. Cached per file.
        """
        import subprocess

        from m4bright.probe import probe
        from m4bright.utils import ffmpeg

        path = Path(params["path"])
        points = int(params.get("points", 1200))
        cache = _app_cache() / "overview" / f"{_file_key(path)}-{points}.json"
        if cache.exists():
            return json.loads(cache.read_text())
        book = probe(path)
        sr = 2000
        total = max(1, int(book.duration * sr))
        per = max(1, total // points)
        cmd = ffmpeg.ffmpeg_cmd("-i", str(path), "-map", f"0:{book.audio.index}", "-ac", "1",
                                "-ar", str(sr), "-f", "f32le", "pipe:1")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        assert proc.stdout is not None
        levels: list[float] = []
        try:
            while len(levels) < points and (chunk := proc.stdout.read(per * 4 * 50)):
                x = np.frombuffer(chunk, dtype="<f4")
                n = len(x) // per
                blocks = x[: n * per].reshape(n, per)
                levels += (10 * np.log10(np.einsum("ij,ij->i", blocks, blocks) / per + 1e-12)).tolist()
                self._check(rid)
                self.send({"id": rid, "event": "progress", "data": {"fraction": min(1.0, len(levels) / points)}})
        finally:
            proc.kill()
            proc.wait()
        result = {"duration": book.duration, "levels_db": [round(v, 1) for v in levels[:points]]}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(result))
        return result

    def _engine(self, name: str, options: dict, device: str, rid: int):  # noqa: ANN202
        """Return a loaded engine, reusing a cached one when possible."""
        from m4bright.engines import create_engine

        engine = self._engines.get(name)
        if engine is None:
            def on_download(*args: Any) -> None:
                data = {"stage": "download"}
                if len(args) == 2:
                    data.update(done=args[0], total=args[1])
                else:
                    data.update(message=str(args[0]))
                self.send({"id": rid, "event": "progress", "data": data})

            extra = {"download_progress": on_download} if name in ("resemble", "clearvoice") else {}
            self.send({"id": rid, "event": "progress", "data": {"stage": "loading", "engine": name}})
            engine = create_engine(name, **options, **extra)
            engine.load(device)
            self._engines[name] = engine
        if hasattr(engine, "configure"):
            engine.configure(**{k: options[k] for k in ("strength", "temperature", "denoise_only") if k in options})
        return engine

    def preview(self, params: dict, rid: int) -> dict:
        """Render one tuning variant: before/after WAVs for an excerpt."""
        from m4bright.pipeline import EnhanceSettings, preview_excerpt

        engine_name = params.get("engine", "resemble")
        options = params.get("options", {})
        settings = EnhanceSettings(engine=engine_name, engine_options=options,
                                   device=params.get("device", "auto"), treble=params.get("treble", "full"))
        engine = self._engine(engine_name, options, settings.device, rid)
        out_dir = Path(params.get("output_dir") or _app_cache() / "previews")

        def on_window(done: int, total: int) -> None:
            self._check(rid)
            self.send({"id": rid, "event": "progress", "data": {"stage": "enhance", "done": done, "total": total}})

        result = preview_excerpt(Path(params["path"]), float(params["start"]), float(params.get("duration", 30)),
                                 settings, output_dir=out_dir, engine=engine, on_window=on_window)
        return {**_jsonable(result), "realtime_factor": result.realtime_factor}

    def enhance(self, params: dict, rid: int) -> dict:
        """Enhance a whole book, streaming progress events."""
        from m4bright.pipeline import EnhanceSettings, Progress, enhance_file

        engine_name = params.get("engine", "resemble")
        options = params.get("options", {})
        settings = EnhanceSettings(
            engine=engine_name, engine_options=options, device=params.get("device", "auto"),
            bitrate=params.get("bitrate"), output=Path(params["output"]) if params.get("output") else None,
            keep_temp=bool(params.get("keep_temp", False)), treble=params.get("treble", "full"),
            master=params.get("master", "acx"), chapters=params.get("chapters"),
        )
        engine = self._engine(engine_name, options, settings.device, rid)

        def on_progress(p: Progress) -> None:
            self._check(rid)
            self.send({"id": rid, "event": "progress", "data": _jsonable(p)})

        result = enhance_file(Path(params["path"]), settings, engine=engine, on_progress=on_progress)
        return {
            "output": str(result.output),
            "duration": result.output_info.duration,
            "chapters": len(result.output_info.chapters),
            "compliance": _jsonable(result.compliance) if result.compliance else None,
        }

    def check(self, params: dict, rid: int) -> dict:
        """Loudness compliance of a file."""
        from m4bright.mastering import check_compliance

        report = check_compliance(Path(params["path"]), params.get("preset", "acx"))
        return {**_jsonable(report), "passed": report.passed}


def _app_cache() -> Path:
    """Cache folder for the app's previews, covers and overviews."""
    from m4bright.pipeline import DEFAULT_WORK_ROOT

    return DEFAULT_WORK_ROOT / "app"


def _file_key(path: Path) -> str:
    """Short key identifying a file version (path, size, mtime)."""
    import hashlib

    st = path.stat()
    return hashlib.sha256(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]


def main() -> None:
    """Entry point: run the worker on the process's stdin/stdout."""
    protocol_out = sys.stdout
    # Anything else that prints (libraries, warnings) goes to stderr so it
    # can never corrupt the protocol stream.
    sys.stdout = sys.stderr
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    os.environ.setdefault("TQDM_DISABLE", "1")
    Server(protocol_out).serve(sys.stdin)
