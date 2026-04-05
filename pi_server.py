from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel

import subprocess
import cv2
import numpy as np
import threading
import time
import RPi.GPIO as GPIO
import requests
import gps


# =====================
# CONFIG
# =====================

CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480

SERVO_PIN = 18

BUTTON1_PIN = 17
BUTTON2_PIN = 27

MIN_ANGLE = 0
MAX_ANGLE = 180

LAPTOP_IP = "10.187.48.210"

GPS_INTERVAL = 30

# Target FPS for the MJPEG stream output — match this to orchestrator TARGET_FPS
STREAM_FPS = 10


# =====================
# GPIO SETUP
# =====================

GPIO.setmode(GPIO.BCM)

GPIO.setup(SERVO_PIN, GPIO.OUT)

GPIO.setup(BUTTON1_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(BUTTON2_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)


# =====================
# SERVO
# =====================

pwm = GPIO.PWM(SERVO_PIN, 50)

pwm.start(0)

current_angle = 90


def set_angle(angle):
    duty = 2 + (angle / 18)
    pwm.ChangeDutyCycle(duty)
    time.sleep(0.03)
    pwm.ChangeDutyCycle(0)


set_angle(current_angle)


# =====================
# BUTTON THREAD
# =====================

def notify_laptop(endpoint):
    try:
        requests.get(
            f"http://{LAPTOP_IP}:5000/{endpoint}",
            timeout=1
        )
        print("button sent:", endpoint)
    except Exception as e:
        print("button error:", e)


def button_loop():
    while True:
        if GPIO.input(BUTTON1_PIN) == GPIO.LOW:
            notify_laptop("worker1")
            time.sleep(0.3)

        if GPIO.input(BUTTON2_PIN) == GPIO.LOW:
            notify_laptop("worker2")
            time.sleep(0.3)

        time.sleep(0.05)


threading.Thread(
    target=button_loop,
    daemon=True
).start()


# =====================
# GPS THREAD
# =====================

gps_session = gps.gps(mode=gps.WATCH_ENABLE)


def gps_loop():
    while True:
        try:
            report = gps_session.next()
            if report['class'] == 'TPV':
                lat = getattr(report, 'lat', None)
                lon = getattr(report, 'lon', None)
                if lat and lon:
                    requests.post(
                        f"http://{LAPTOP_IP}:5000/gps",
                        json={
                            "lat": lat,
                            "lon": lon,
                            "time": time.time()
                        },
                        timeout=2
                    )
                    print("gps sent:", lat, lon)
                    time.sleep(GPS_INTERVAL)
        except Exception as e:
            print("gps error:", e)
            time.sleep(5)


threading.Thread(
    target=gps_loop,
    daemon=True
).start()


# =====================
# CAMERA THREAD
# =====================

latest_frame = None


def camera_loop():
    global latest_frame

    command = [
        "rpicam-vid",
        "--timeout", "0",
        "--width", str(CAPTURE_WIDTH),
        "--height", str(CAPTURE_HEIGHT),
        "--framerate", "15",
        "--codec", "mjpeg",
        "-o", "-"
    ]

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        bufsize=0
    )

    buffer = b""

    while True:
        chunk = process.stdout.read(4096)
        if not chunk:
            continue

        buffer += chunk

        while b'\xff\xd9' in buffer:
            end = buffer.index(b'\xff\xd9') + 2
            frame_bytes = buffer[:end]
            buffer = buffer[end:]

            start = frame_bytes.find(b'\xff\xd8')
            if start == -1:
                continue
            frame_bytes = frame_bytes[start:]

            img_np = np.frombuffer(
                frame_bytes,
                dtype=np.uint8
            )

            frame = cv2.imdecode(
                img_np,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                continue

            latest_frame = frame


threading.Thread(
    target=camera_loop,
    daemon=True
).start()


# =====================
# FASTAPI
# =====================

app = FastAPI()


class AngleRequest(BaseModel):
    angle: int


@app.post("/set_angle")
def set_servo_angle(req: AngleRequest):
    global current_angle
    angle = max(
        MIN_ANGLE,
        min(MAX_ANGLE, req.angle)
    )
    current_angle = angle
    set_angle(angle)
    return {"angle": angle}


def generate_stream():
    frame_interval = 1.0 / STREAM_FPS
    while True:
        start = time.time()

        if latest_frame is None:
            time.sleep(0.01)
            continue

        _, jpeg = cv2.imencode(
            ".jpg",
            latest_frame
        )

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg.tobytes()
            + b"\r\n"
        )

        elapsed = time.time() - start
        wait = frame_interval - elapsed
        if wait > 0:
            time.sleep(wait)


@app.get("/video")
def video():
    return StreamingResponse(
        generate_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <html>
    <body style="background:black;color:white;text-align:center">
    <h2>Pi Camera</h2>
    <img src="/video" width="640"/>
    </body>
    </html>
    """
