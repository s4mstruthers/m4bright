"""Tests for the app's JSON-lines engine worker."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from m4bright.server import Server


def _run(requests: list[dict], *, delay: float = 0.0) -> list[dict]:
    """Feed requests to a Server and collect every reply until all are answered."""
    out = io.StringIO()
    server = Server(out)
    lines = "".join(json.dumps(r) + "\n" for r in requests)
    thread = threading.Thread(target=server.serve, args=(io.StringIO(lines),))
    thread.start()
    thread.join()
    want = {r["id"] for r in requests}
    deadline = time.time() + 120
    while time.time() < deadline:
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        done = {m["id"] for m in replies if "result" in m or "error" in m}
        if want <= done:
            return replies
        time.sleep(0.05)
    raise AssertionError(f"no reply for {want - done}")


def _result(replies: list[dict], rid: int) -> dict:
    return next(m for m in replies if m["id"] == rid and ("result" in m or "error" in m))


def test_ready_and_hello() -> None:
    replies = _run([{"id": 1, "method": "hello"}])
    assert replies[0]["event"] == "ready"
    hello = _result(replies, 1)["result"]
    assert "resemble" in hello["engines"] and hello["ram_gb"] > 0


def test_probe_reports_book(synthetic_book: Path) -> None:
    info = _result(_run([{"id": 2, "method": "probe", "params": {"path": str(synthetic_book)}}]), 2)["result"]
    assert info["tags"]["title"] == "Synthetic Book"
    assert len(info["chapters"]) == 3
    assert Path(info["cover_path"]).exists()


def test_preview_and_overview(synthetic_book: Path, tmp_path: Path) -> None:
    replies = _run([
        {"id": 3, "method": "preview", "params": {"path": str(synthetic_book), "start": 1.0, "duration": 2.0,
                                                    "engine": "identity", "output_dir": str(tmp_path)}},
        {"id": 4, "method": "overview", "params": {"path": str(synthetic_book), "points": 60}},
    ])
    preview = _result(replies, 3)["result"]
    assert Path(preview["before"]).exists() and Path(preview["after"]).exists()
    assert any(m["id"] == 3 and m.get("event") == "progress" for m in replies)
    overview = _result(replies, 4)["result"]
    assert len(overview["levels_db"]) == 60


def test_enhance_streams_progress(synthetic_book: Path, tmp_path: Path) -> None:
    replies = _run([{"id": 5, "method": "enhance", "params": {
        "path": str(synthetic_book), "engine": "identity", "output": str(tmp_path / "o.m4b"), "master": "none"}}])
    result = _result(replies, 5)["result"]
    assert result["chapters"] == 3 and Path(result["output"]).exists()
    stages = {m["data"]["stage"] for m in replies if m.get("event") == "progress"}
    assert {"prepare", "enhance", "encode", "done"} <= stages


def test_errors_are_reported_not_fatal(tmp_path: Path) -> None:
    replies = _run([
        {"id": 6, "method": "nope"},
        {"id": 7, "method": "probe", "params": {"path": str(tmp_path / "missing.m4b")}},
        {"id": 8, "method": "hello"},
    ])
    assert _result(replies, 6)["error"]["type"] == "UnknownMethod"
    assert _result(replies, 7)["error"]["type"] == "FileNotFoundError"
    assert "result" in _result(replies, 8)


def test_serve_subprocess_keeps_stdout_clean() -> None:
    """The real entry point: only JSON lines on stdout."""
    proc = subprocess.run([sys.executable, "-m", "m4bright", "serve"],
                          input='{"id": 1, "method": "hello"}\n', capture_output=True, text=True, timeout=60)
    lines = [json.loads(line) for line in proc.stdout.splitlines()]
    assert lines[0]["event"] == "ready" and lines[-1]["id"] == 1


def test_cancel_stops_a_job(synthetic_book: Path, tmp_path: Path) -> None:
    replies = _run([
        {"id": 9, "method": "enhance", "params": {"path": str(synthetic_book), "engine": "identity",
                                                   "output": str(tmp_path / "c.m4b"), "master": "none"}},
        {"id": 10, "method": "cancel", "params": {"target": 9}},
    ])
    assert _result(replies, 10)["result"]["cancelled"] is True
    assert _result(replies, 9)["error"]["type"] == "Cancelled"
    assert not (tmp_path / "c.m4b").exists()


def test_closing_stdin_finishes_queued_jobs(synthetic_book: Path, tmp_path: Path) -> None:
    """A real worker process must answer every queued request before exiting."""
    request = {"id": 1, "method": "preview", "params": {"path": str(synthetic_book), "start": 0, "duration": 2,
                                                        "engine": "identity", "output_dir": str(tmp_path)}}
    proc = subprocess.run([sys.executable, "-m", "m4bright", "serve"], input=json.dumps(request) + "\n",
                          capture_output=True, text=True, timeout=120)
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert any(m["id"] == 1 and "result" in m for m in replies)
