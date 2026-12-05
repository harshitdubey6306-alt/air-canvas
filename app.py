import cv2
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import asyncio
import json
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Initialize MediaPipe HandLandmarker (Tasks API)
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.65,
    min_hand_presence_confidence=0.65,
    min_tracking_confidence=0.65
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

latest_state = {"mode": "NO_HAND", "x": 0.0, "y": 0.0}

# Active Writing Zone (middle 70% of camera = 100% of canvas)
ROI_X_MIN, ROI_X_MAX = 0.15, 0.85
ROI_Y_MIN, ROI_Y_MAX = 0.15, 0.85

# Adaptive smoothing & anti-spike tuning
smooth_x, smooth_y = None, None
DEADZONE = 0.004        # Ignores tiny jitter below this threshold
MIN_ALPHA = 0.18        # Heavy smoothing for slow, detailed strokes
MAX_ALPHA = 0.70        # Fast response for quick sweeps
MAX_SPIKE_JUMP = 0.16   # Rejects sudden 1-frame landmark glitches
spike_frames = 0
fist_frames = 0

def map_to_canvas(val, min_v, max_v):
    mapped = (val - min_v) / (max_v - min_v)
    return max(0.0, min(1.0, mapped))

def get_finger_states(landmarks):
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    fingers = [landmarks[tips[0]].x < landmarks[pips[0]].x]
    for i in range(1, 5):
        fingers.append(landmarks[tips[i]].y < landmarks[pips[i]].y)
    return fingers

def generate_frames():
    global latest_state, smooth_x, smooth_y, fist_frames, spike_frames

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Draw active writing zone guide box
        cv2.rectangle(
            frame,
            (int(ROI_X_MIN * w), int(ROI_Y_MIN * h)),
            (int(ROI_X_MAX * w), int(ROI_Y_MAX * h)),
            (100, 116, 139), 1
        )

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = detector.detect(mp_image)

        mode = "NO_HAND"
        norm_x, norm_y = 0.0, 0.0

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]

            points = [(int(pt.x * w), int(pt.y * h)) for pt in lm]
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, points[start_idx], points[end_idx], (0, 220, 255), 2)
            for pt in points:
                cv2.circle(frame, pt, 3, (255, 255, 255), -1)

            fingers = get_finger_states(lm)
            thumb, index, middle, ring, pinky = fingers

            raw_x = map_to_canvas(lm[8].x, ROI_X_MIN, ROI_X_MAX)
            raw_y = map_to_canvas(lm[8].y, ROI_Y_MIN, ROI_Y_MAX)

            if smooth_x is None:
                smooth_x, smooth_y = raw_x, raw_y
                spike_frames = 0
            else:
                dist = math.hypot(raw_x - smooth_x, raw_y - smooth_y)

                if dist > MAX_SPIKE_JUMP and spike_frames < 2:
                    # Reject single-frame tracking glitch
                    spike_frames += 1
                elif dist >= DEADZONE:
                    spike_frames = 0
                    # Scale smoothing dynamically based on hand speed
                    speed_ratio = min(dist / 0.06, 1.0)
                    alpha = MIN_ALPHA + (MAX_ALPHA - MIN_ALPHA) * speed_ratio
                    smooth_x = alpha * raw_x + (1 - alpha) * smooth_x
                    smooth_y = alpha * raw_y + (1 - alpha) * smooth_y
                else:
                    spike_frames = 0

            norm_x, norm_y = smooth_x, smooth_y
            px, py = int(lm[8].x * w), int(lm[8].y * h)

            if all(fingers):
                mode = "PALM_READY"
                fist_frames = 0
                cv2.circle(frame, (px, py), 10, (0, 255, 255), 2)

            elif index and not middle and not ring and not pinky:
                mode = "WRITE"
                fist_frames = 0
                cv2.circle(frame, (px, py), 10, (0, 255, 0), -1)

            elif index and middle and not ring and not pinky:
                mode = "HOVER"
                fist_frames = 0
                cv2.circle(frame, (px, py), 10, (255, 165, 0), 2)

            elif not index and not middle and not ring and not pinky:
                fist_frames += 1
                if fist_frames > 18:
                    mode = "CLEAR"
                    fist_frames = 0
                else:
                    mode = "HOLD_TO_CLEAR"
            else:
                mode = "HOVER"
                fist_frames = 0
        else:
            smooth_x, smooth_y = None, None
            fist_frames = 0
            spike_frames = 0

        latest_state = {"mode": mode, "x": round(norm_x, 4), "y": round(norm_y, 4)}

        cv2.rectangle(frame, (0, 0), (w, 38), (20, 20, 20), -1)
        cv2.putText(frame, f"STATE: {mode}", (15, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)

        _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/state_stream")
async def state_stream():
    async def event_generator():
        while True:
            yield f"data: {json.dumps(latest_state)}\n\n"
            await asyncio.sleep(0.01)
    return StreamingResponse(event_generator(), media_type="text/event-stream")