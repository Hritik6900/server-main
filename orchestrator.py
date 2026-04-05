import json
import sys
import time
import os
import subprocess
import threading
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import zmq

# Button state from laptop_server (Pi button presses)
try:
    from laptop_server import is_worker_active as _button_active
except ImportError:
    def _button_active(_name: str) -> bool:
        return False

GENERAL_WORKERS = (
    "general_1",
    # "general_2",  # disabled for now
)
SPECIALIST_WORKERS = (
    "currency_worker",
    "road_worker",
)
WORKER_COLORS = {
    "general_1": (255, 0, 0),  # blue-ish in BGR
    # "general_2": (0, 165, 255),  # orange, disabled for now
    "currency_worker": (0, 255, 0),  # green
    "road_worker": (255, 0, 255),  # magenta fallback
}
REQUIRED_WORKERS = set(GENERAL_WORKERS) | set(SPECIALIST_WORKERS)
FRAME_FLUSH_COUNT = 2
TARGET_FPS = 10
FRAME_INTERVAL_SEC = 1 / TARGET_FPS
_BASE_DIR = Path(__file__).resolve().parent
OUTPUT_LOG_PATH = _BASE_DIR / "output.logs"
TTS_OUTPUT_LOG_PATH = _BASE_DIR / "tts_output.logs"
WORKER_STATUS_LOG_PATH = _BASE_DIR / "worker_status.logs"
VIDEO_SOURCE = "http://raspberrypi.local:8000/video"
FALLBACK_VIDEO_SOURCE = "test.h264"  # Used when TEST_MODE is True or VIDEO_SOURCE fails.
TEST_MODE = True
STREAM = True
# Scale factor for the local display window (only affects cv2.imshow).
STREAM_SCALE = 1.5
# Rotate video frames before processing/streaming. Supported values: 0 (none), 180 (upside down).
VIDEO_ROTATION_DEG = 180
ORCHESTRATOR_PORT = int(os.getenv("ORCHESTRATOR_PORT", "5555"))
TRIGGER_CLASSES = {
    "currency_worker": {"person"},
    "road_worker": {"red light", "traffic light"},
}

# Toggle for audio playback via tts_layer.py. Set to False to disable launching the TTS pipeline.
TTS_ENABLED = True
# When True, write spoken warnings to tts_output.logs and print them to stdout.
# Only lines that indicate a spoken warning ("[WARN] ...") are logged/printed.
TTS_SPOKEN_LOGGING = True
# How long (seconds) the screen blinks red after TTS speaks.
TTS_BLINK_DURATION = 1.0

# Timestamp of the last TTS warning — set by the reader thread.
_tts_last_warn_lock = threading.Lock()
_tts_last_warn_at: float = 0.0


def _mark_tts_fired() -> None:
    global _tts_last_warn_at
    with _tts_last_warn_lock:
        _tts_last_warn_at = time.time()


def _tts_active() -> bool:
    with _tts_last_warn_lock:
        return (time.time() - _tts_last_warn_at) < TTS_BLINK_DURATION



ALL_WORKERS = ("general_1", "general_2", "currency_worker", "road_worker")

_worker_status_lock = threading.Lock()
_worker_status = {
    w: {
        "status": "disabled" if w not in REQUIRED_WORKERS else "waiting",
        "last_active": "N/A",
        "last_frame": "N/A",
        "triggered": "N/A",
        "button": "OFF",
        "detections": 0,
        "latency_ms": "N/A",
    }
    for w in ALL_WORKERS
}


def _rewrite_worker_status_log():
    """Rewrite worker_status.logs with exactly 4 lines, one per worker."""
    lines = []
    for w in ALL_WORKERS:
        s = _worker_status[w]
        lines.append(
            f"{w} | status={s['status']} | last_active={s['last_active']} | "
            f"frame={s['last_frame']} | triggered={s['triggered']} | "
            f"button={s['button']} | detections={s['detections']} | latency={s['latency_ms']}ms"
        )
    WORKER_STATUS_LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _update_worker(worker_id, **fields):
    """Update one worker's status fields and rewrite the log file."""
    with _worker_status_lock:
        if worker_id in _worker_status:
            _worker_status[worker_id].update(fields)
            _rewrite_worker_status_log()


def parse_worker_message(message_bytes):
    try:
        return json.loads(message_bytes.decode())
    except (json.JSONDecodeError, UnicodeDecodeError):
        try:
            return {"type": message_bytes.decode()}
        except UnicodeDecodeError:
            return {"type": ""}


def resolve_video_source(source=VIDEO_SOURCE):
    if isinstance(source, int):
        return source

    if isinstance(source, Path):
        return str(source)

    if isinstance(source, str):
        stripped = source.strip()
        if stripped.isdigit():
            return int(stripped)
        return stripped

    return source


def describe_video_source(source):
    if isinstance(source, int):
        return f"webcam (device {source})"

    parsed = urlparse(str(source))
    if parsed.scheme in {"http", "https", "rtsp", "rtmp"}:
        return f"stream ({parsed.scheme})"

    return "video file"


def open_capture(source=VIDEO_SOURCE):
    resolved_source = resolve_video_source(source)

    if isinstance(resolved_source, int):
        cap = cv2.VideoCapture(resolved_source)
    else:
        cap = cv2.VideoCapture(resolved_source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(resolved_source)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def get_active_video_source():
    if TEST_MODE:
        return resolve_video_source(FALLBACK_VIDEO_SOURCE)
    return resolve_video_source(VIDEO_SOURCE)


def reconnect_capture(cap, source, reason):
    source_description = describe_video_source(source)
    cap.release()
    time.sleep(1)
    return open_capture(source)


def read_latest_frame(cap):
    for _ in range(FRAME_FLUSH_COUNT):
        if not cap.grab():
            return False, None

    return cap.retrieve()


def draw_overlay(frame, frame_state):
    """Draw bounding boxes. Full-screen red blink when TTS is speaking."""
    import math
    overlay = frame.copy()

    # --- Bounding boxes (always normal) ---
    for det in frame_state.get("detections", []):
        bbox = det["bbox"]
        x1, y1, x2, y2 = map(int, bbox)
        cx, cy = det["centroid"]
        angle = det["angle_deg"]
        worker_id = det["worker_id"]
        color = WORKER_COLORS.get(worker_id, (255, 255, 255))

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.circle(overlay, (cx, cy), 4, color, -1)

        label_text = f"{det['label']} {det['conf']:.2f} | {angle:+.1f}"
        cv2.putText(
            overlay, label_text,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA,
        )

    # --- Full-screen red blink when TTS fires ---
    if _tts_active():
        alpha = 0.10 + 0.20 * (0.5 + 0.5 * math.sin(time.time() * 6 * math.pi))
        red_layer = np.zeros_like(overlay)
        red_layer[:, :, 2] = 255  # BGR red channel
        cv2.addWeighted(red_layer, alpha, overlay, 1.0, 0, overlay)

    return overlay


def maybe_rotate_frame(frame):
    if VIDEO_ROTATION_DEG == 0:
        return frame
    if VIDEO_ROTATION_DEG == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)

    # Fallback for unsupported values: no rotation but log once.
    return frame


def show_stream(pending_frames):
    """Display the most recent frame with overlays if streaming is enabled."""
    if not STREAM or not pending_frames:
        return

    now = time.time()
    stale_ids = [
        fid
        for fid, state in pending_frames.items()
        if state.get("finalized") and now - state.get("finalized_at", now) > 3.0
    ]
    for fid in stale_ids:
        pending_frames.pop(fid, None)

    if not pending_frames:
        return

    # Prefer the most recent finalized frame (has all detections) over the
    # very latest frame which may still be awaiting worker responses.
    finalized = {
        fid: state for fid, state in pending_frames.items()
        if state.get("finalized")
    }
    if finalized:
        latest_frame_id = max(finalized.keys())
    else:
        latest_frame_id = max(pending_frames.keys())
    frame_state = pending_frames.get(latest_frame_id)
    frame = frame_state.get("frame")
    if frame is None:
        return

    annotated = draw_overlay(frame, frame_state)
    if STREAM_SCALE and STREAM_SCALE != 1.0:
        annotated = cv2.resize(
            annotated,
            None,
            fx=STREAM_SCALE,
            fy=STREAM_SCALE,
            interpolation=cv2.INTER_LINEAR,
        )
    cv2.imshow("Orchestrator Stream", annotated)
    cv2.waitKey(1)


def _serialize_detections(frame_state):
    by_worker = {}
    for det in frame_state.get("detections", []):
        worker = det.get("worker_id")
        if not worker:
            continue
        by_worker.setdefault(worker, []).append(
            {
                "label": det.get("label"),
                "confidence": det.get("conf", det.get("confidence", 0.0)),
                "centroid": det.get("centroid"),
                "angle": det.get("angle_deg", det.get("angle", 0.0)),
            }
        )
    return by_worker


def emit_tts_payload(frame_id, frame_state):
    tts_stream = frame_state.get("tts_stream")
    if tts_stream is None:
        return True

    payload = {
        "frame": frame_id,
        "timestamp": time.time(),
        "source_format": "orchestrator",
        "workers": _serialize_detections(frame_state),
    }
    try:
        tts_stream.write(json.dumps(payload) + "\n")
        tts_stream.flush()
    except (BrokenPipeError, ValueError):
        return False
    return True


def _run_tts_output_reader(pipe, stop_event):
    if pipe is None:
        return

    TTS_OUTPUT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TTS_OUTPUT_LOG_PATH.open("a", encoding="utf-8") as log_file:
        while not stop_event.is_set():
            line = pipe.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped.startswith("[WARN]"):
                continue
            log_file.write(stripped + "\n")
            log_file.flush()
            _mark_tts_fired()


def write_log_line(frame_id, frame_state):
    results_by_worker = frame_state["results"]
    line = (
        f"frame {frame_id} : "
        f"general_1 : {results_by_worker['general_1']} , "
        # f"general_2 : {results_by_worker['general_2']} , "
        f"currency_worker : {results_by_worker['currency_worker']} , "
        f"road_worker : {results_by_worker['road_worker']}"
    )
    with OUTPUT_LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write(line + "\n")

    return emit_tts_payload(frame_id, frame_state)


def send_frame(socket, worker_id, frame_id, frame_bytes):
    header = json.dumps({"frame_id": frame_id}).encode()
    socket.send_multipart([worker_id.encode(), b"", header, frame_bytes])


def maybe_finalize_frame(frame_id, pending_frames):
    frame_state = pending_frames.get(frame_id)
    if frame_state is None:
        return

    if not frame_state["awaiting"]:
        still_open = write_log_line(frame_id, frame_state)
        if not still_open:
            frame_state["tts_stream"] = None
        if STREAM:
            frame_state["finalized"] = True
            frame_state["finalized_at"] = time.time()
        else:
            del pending_frames[frame_id]


def handle_worker_response(socket, response, pending_frames, worker_configs):
    frame_id = response["frame_id"]
    worker_id = response["worker_id"]

    frame_state = pending_frames.get(frame_id)
    if frame_state is None:
        return

    frame_state["results"][worker_id] = response["summary"]
    for det in response.get("detections", []) or []:
        det["worker_id"] = worker_id
        frame_state["detections"].append(det)
    frame_state["awaiting"].discard(worker_id)

    _update_worker(
        worker_id,
        status="active",
        last_active=time.strftime("%H:%M:%S"),
        last_frame=frame_id,
        detections=response.get("num_det", 0),
        latency_ms=response.get("latency_ms", "N/A"),
    )

    if worker_id in GENERAL_WORKERS:
        frame_state["general_classes"].update(response["classes"])

        generals_done = all(general not in frame_state["awaiting"] for general in GENERAL_WORKERS)
        if not frame_state["specialists_dispatched"] and generals_done:
            if not frame_state.get("tts_general_sent"):
                still_open = emit_tts_payload(frame_id, frame_state)
                frame_state["tts_general_sent"] = still_open
                if not still_open:
                    frame_state["tts_stream"] = None
            frame_state["specialists_dispatched"] = True

            for specialist in SPECIALIST_WORKERS:
                trigger_labels = TRIGGER_CLASSES[specialist]
                worker_test_mode = worker_configs.get(specialist, {}).get("test_mode", False)
                button_pressed = _button_active(specialist)
                triggered = worker_test_mode or button_pressed or any(label in frame_state["general_classes"] for label in trigger_labels)

                btn = "ON" if button_pressed else "OFF"
                if triggered:
                    send_frame(socket, specialist, frame_id, frame_state["frame_bytes"])
                    frame_state["awaiting"].add(specialist)
                    _update_worker(specialist, status="triggered", triggered="YES", button=btn, last_frame=frame_id)
                else:
                    frame_state["results"][specialist] = "skipped"
                    _update_worker(specialist, status="idle", triggered="NO", button=btn, last_frame=frame_id)

    maybe_finalize_frame(frame_id, pending_frames)


def main():
    OUTPUT_LOG_PATH.write_text("", encoding="utf-8")
    _rewrite_worker_status_log()
    if TTS_SPOKEN_LOGGING:
        TTS_OUTPUT_LOG_PATH.write_text("", encoding="utf-8")
    source = get_active_video_source()
    source_description = describe_video_source(source)

    context = zmq.Context()

    socket = context.socket(zmq.ROUTER)
    socket.bind(f"tcp://*:{ORCHESTRATOR_PORT}")

    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)

    connected_workers = set()
    pending_frames = {}
    frame_id = 0


    worker_configs = {}

    while connected_workers != REQUIRED_WORKERS:
        socks = dict(poller.poll(1000))

        if socket in socks:
            identity, _, message = socket.recv_multipart()
            worker_id = identity.decode()

            payload = parse_worker_message(message)
            message_type = payload.get("type")

            if message_type == "READY":
                worker_configs[worker_id] = {"test_mode": bool(payload.get("test_mode", False))}
                connected_workers.add(worker_id)
                _update_worker(worker_id, status="connected", last_active=time.strftime("%H:%M:%S"))

    cap = open_capture(source)

    while True:
        ret, frame = read_latest_frame(cap)
        if ret:
            frame = maybe_rotate_frame(frame)
            break

        cap = reconnect_capture(cap, source, "Startup frame read failed.")

    # Start TTS pipeline after we have a valid frame shape (for width/height hints)
    tts_process = None
    tts_stream = None
    tts_reader_thread = None
    tts_reader_stop = threading.Event()
    if TTS_ENABLED:
        script_path = Path(__file__).with_name("tts_layer.py")
        frame_height, frame_width = frame.shape[:2]
        tts_cmd = [
            sys.executable,
            str(script_path),
            "--frame-width",
            str(frame_width),
            "--frame-height",
            str(frame_height),
        ]
        try:
            tts_stdout = subprocess.DEVNULL
            if TTS_SPOKEN_LOGGING:
                tts_stdout = subprocess.PIPE
            tts_process = subprocess.Popen(
                tts_cmd,
                stdin=subprocess.PIPE,
                stdout=tts_stdout,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            tts_stream = tts_process.stdin

            if TTS_SPOKEN_LOGGING:
                tts_reader_thread = threading.Thread(
                    target=_run_tts_output_reader,
                    args=(tts_process.stdout, tts_reader_stop),
                    name="tts-output-reader",
                    daemon=True,
                )
                tts_reader_thread.start()
        except OSError as exc:
            tts_process = None
            tts_stream = None


    try:
        while True:
            ret, frame = read_latest_frame(cap)
            if not ret:
                cap = reconnect_capture(cap, source, "Frame read failed.")
                continue

            frame = maybe_rotate_frame(frame)

            frame_id += 1
            _, buffer = cv2.imencode(".jpg", frame)
            frame_bytes = buffer.tobytes()

            pending_frames[frame_id] = {
                "frame_bytes": frame_bytes,
                "frame": frame,
                "results": {
                    "general_1": "pending",
                    # "general_2": "pending",
                    "currency_worker": "pending",
                    "road_worker": "pending",
                },
                "awaiting": set(GENERAL_WORKERS),
                "general_classes": set(),
                "specialists_dispatched": False,
                "detections": [],
                "tts_stream": tts_stream,
                "tts_general_sent": False,
                "dispatched_at": time.time(),
            }

            for worker in GENERAL_WORKERS:
                send_frame(socket, worker, frame_id, frame_bytes)
                _update_worker(worker, status="processing", last_frame=frame_id)

            frame_deadline = time.time() + FRAME_INTERVAL_SEC
            while time.time() < frame_deadline:
                socks = dict(poller.poll(5))

                if socket in socks:
                    try:
                        identity, _, response_bytes = socket.recv_multipart(zmq.NOBLOCK)
                        response = json.loads(response_bytes.decode())
                        handle_worker_response(socket, response, pending_frames, worker_configs)
                    except zmq.Again:
                        pass

            # If some workers didn’t respond before the deadline, mark them
            # as timed out but DON’T finalize yet — late responses may still
            # arrive on the next polling cycle and add their detections.
            frame_state = pending_frames.get(frame_id)
            if frame_state and frame_state["awaiting"]:
                for missing_worker in list(frame_state["awaiting"]):
                    frame_state["results"][missing_worker] = "timeout"
                    _update_worker(missing_worker, status="timeout", last_frame=frame_id)

            # Finalize truly stale frames (no response for 2+ seconds)
            stale_cutoff = time.time() - 2.0
            for fid in list(pending_frames.keys()):
                fs = pending_frames[fid]
                if fs["awaiting"] and fs.get("dispatched_at", 0) < stale_cutoff:
                    for w in list(fs["awaiting"]):
                        fs["awaiting"].discard(w)
                    maybe_finalize_frame(fid, pending_frames)

            show_stream(pending_frames)
            time.sleep(max(0, frame_deadline - time.time()))
    finally:
        tts_reader_stop.set()
        if tts_stream is not None:
            try:
                tts_stream.close()
            except Exception:
                pass
        if tts_process is not None:
            tts_process.terminate()
            try:
                tts_process.wait(timeout=1.0)
            except Exception:
                pass
        if tts_reader_thread is not None:
            tts_reader_thread.join(timeout=0.5)


if __name__ == "__main__":
    main()
