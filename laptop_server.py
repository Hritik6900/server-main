"""Laptop-side FastAPI server for the Smart Stick system.

Manages workers + orchestrator as subprocesses, accepts button triggers
and GPS data from the Raspberry Pi, and forwards servo commands back to it.

Endpoints:
    GET  /              → health + process status
    GET  /status        → detailed status (processes, buttons, GPS)
    POST /start         → start all workers + orchestrator
    POST /stop          → stop everything
    POST /restart       → stop then start
    GET  /worker1       → Pi button 1 → activate currency_worker
    GET  /worker2       → Pi button 2 → activate road_worker
    POST /gps           → receive GPS from Pi
    GET  /gps           → read latest GPS
    POST /set_angle     → forward servo angle to Pi
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests as http_requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

app = FastAPI(title="Smart Stick Laptop Server")

_BASE_DIR = Path(__file__).resolve().parent
GPS_LOG_PATH = _BASE_DIR / "gps_data.json"

# How long a button press keeps the worker active (seconds)
BUTTON_ACTIVE_DURATION = float(os.getenv("BUTTON_HOLD_SEC", "15"))

# Raspberry Pi address for forwarding servo commands
PI_URL = os.getenv("PI_URL", "http://10.187.48.47:8000")

# Server bind settings
HOST = os.getenv("SERVER_HOST", "0.0.0.0")
PORT = int(os.getenv("SERVER_PORT", "5000"))

# ---------------------------------------------------------------------------
# Shared state — the orchestrator reads this via is_worker_active()
# ---------------------------------------------------------------------------
_lock = threading.Lock()

_state = {
    "currency_worker": False,
    "road_worker": False,
    "currency_worker_until": 0.0,
    "road_worker_until": 0.0,
}

_latest_gps = {
    "lat": None,
    "lon": None,
    "time": None,
}

# Managed subprocesses: name -> Popen
_processes: dict[str, subprocess.Popen] = {}


def _update_worker_button(worker_name, button_state):
    """Update the button field for a worker in worker_status.logs."""
    try:
        from orchestrator import _update_worker
        _update_worker(worker_name, button=button_state)
    except ImportError:
        pass


def is_worker_active(worker_name: str) -> bool:
    """Check if a button-triggered worker is currently active."""
    with _lock:
        key = worker_name
        until_key = f"{worker_name}_until"
        if _state.get(key) and time.time() < _state.get(until_key, 0.0):
            return True
        # Auto-deactivate if expired
        if _state.get(key):
            _state[key] = False
            _update_worker_button(worker_name, "OFF")
        return False


def get_latest_gps() -> dict:
    with _lock:
        return dict(_latest_gps)


# ---------------------------------------------------------------------------
# Process management
# ---------------------------------------------------------------------------

# Worker launch commands — add/remove entries to enable/disable workers.
_WORKER_COMMANDS: dict[str, list[str]] = {
    "general_1": [sys.executable, str(_BASE_DIR / "run_general_1.py")],
    "currency_worker": [
        sys.executable,
        str(_BASE_DIR / "run_currency_worker.py"),
        "--test-mode",
    ],
    "road_worker": [sys.executable, str(_BASE_DIR / "run_road_worker.py"), "--test-mode"],
    # Uncomment to enable:
    # "general_2": [sys.executable, str(_BASE_DIR / "run_general_2.py")],
}

_ORCHESTRATOR_CMD = [sys.executable, str(_BASE_DIR / "orchestrator.py")]


def _start_process(name: str, cmd: list[str]) -> bool:
    """Start a subprocess if it isn't already running."""
    proc = _processes.get(name)
    if proc is not None and proc.poll() is None:
        return False  # already running
    proc = subprocess.Popen(cmd, cwd=str(_BASE_DIR), stdout=sys.stdout, stderr=sys.stderr)
    _processes[name] = proc
    print(f"[server] Started {name} (pid {proc.pid})")
    return True


def _stop_process(name: str) -> bool:
    proc = _processes.pop(name, None)
    if proc is None or proc.poll() is not None:
        return False
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    print(f"[server] Stopped {name}")
    return True


def start_all() -> dict:
    """Start workers first, then orchestrator (it waits for workers to connect)."""
    for name, cmd in _WORKER_COMMANDS.items():
        _start_process(name, cmd)
    # Brief pause so workers bind their ZMQ sockets before orchestrator starts.
    time.sleep(1)
    _start_process("orchestrator", _ORCHESTRATOR_CMD)
    return _get_process_status()


def stop_all() -> None:
    _stop_process("orchestrator")
    for name in list(_WORKER_COMMANDS.keys()):
        _stop_process(name)


def _get_process_status() -> dict:
    status = {}
    for name, proc in _processes.items():
        poll = proc.poll()
        status[name] = "running" if poll is None else f"exited ({poll})"
    return status


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class AngleRequest(BaseModel):
    angle: int


class GPSData(BaseModel):
    lat: float
    lon: float
    time: float


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

@app.on_event("startup")
def on_startup():
    print("[server] Starting workers + orchestrator...")
    start_all()


@app.on_event("shutdown")
def on_shutdown():
    print("[server] Shutting down...")
    stop_all()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def home():
    return {"status": "running", "processes": _get_process_status(), "gps": get_latest_gps()}


@app.get("/worker1")
def activate_worker1():
    """Button 1 on Pi → activate currency_worker."""
    with _lock:
        _state["currency_worker"] = True
        _state["currency_worker_until"] = time.time() + BUTTON_ACTIVE_DURATION
    _update_worker_button("currency_worker", "ON")
    return {"action": "currency_worker_activated", "duration": BUTTON_ACTIVE_DURATION}


@app.get("/worker2")
def activate_worker2():
    """Button 2 on Pi → activate road_worker."""
    with _lock:
        _state["road_worker"] = True
        _state["road_worker_until"] = time.time() + BUTTON_ACTIVE_DURATION
    _update_worker_button("road_worker", "ON")
    return {"action": "road_worker_activated", "duration": BUTTON_ACTIVE_DURATION}


@app.post("/gps")
async def receive_gps(request: Request):
    """Receive GPS coordinates from Pi and store to gps_data.json."""
    body = await request.json()
    lat = body.get("lat")
    lon = body.get("lon")
    ts = body.get("time", time.time())

    if lat is None or lon is None:
        return JSONResponse({"error": "lat and lon required"}, status_code=400)

    entry = {"lat": lat, "lon": lon, "time": ts}

    with _lock:
        _latest_gps["lat"] = lat
        _latest_gps["lon"] = lon
        _latest_gps["time"] = ts

    # Append to GPS log file
    _append_gps_entry(entry)
    print(f"[GPS] {lat}, {lon}")
    return {"status": "ok", "received": entry}


@app.get("/status")
def status():
    """Current state of processes, workers, and GPS."""
    return {
        "processes": _get_process_status(),
        "currency_worker_active": is_worker_active("currency_worker"),
        "road_worker_active": is_worker_active("road_worker"),
        "latest_gps": get_latest_gps(),
    }


# --- Process control ---

@app.post("/start")
def api_start():
    """Start all workers and orchestrator."""
    return {"ok": True, "processes": start_all()}


@app.post("/stop")
def api_stop():
    """Stop all workers and orchestrator."""
    stop_all()
    return {"ok": True}


@app.post("/restart")
def api_restart():
    """Restart everything."""
    stop_all()
    time.sleep(1)
    return {"ok": True, "processes": start_all()}


# --- Servo control (forwarded to Pi) ---

@app.post("/set_angle")
def set_angle(req: AngleRequest):
    """Forward a servo angle command to the Raspberry Pi."""
    if not 0 <= req.angle <= 180:
        raise HTTPException(status_code=400, detail="Angle must be 0-180")
    try:
        resp = http_requests.post(
            f"{PI_URL}/set_angle",
            json={"angle": req.angle},
            timeout=2,
        )
        return {"ok": True, "pi_status": resp.status_code}
    except http_requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Pi unreachable: {e}")


# --- GPS read endpoint ---

@app.get("/gps")
def gps_read():
    """Return the latest GPS reading."""
    return get_latest_gps()


# ---------------------------------------------------------------------------
# GPS file I/O
# ---------------------------------------------------------------------------
def _append_gps_entry(entry: dict) -> None:
    """Append a GPS entry to gps_data.json (keeps as a JSON array)."""
    data = []
    if GPS_LOG_PATH.exists():
        try:
            data = json.loads(GPS_LOG_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError):
            data = []
    data.append(entry)
    GPS_LOG_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Run: python laptop_server.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
