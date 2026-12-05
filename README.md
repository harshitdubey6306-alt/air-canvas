# Harshit's Studio — Real-Time Air-Writing Dashboard

A low-latency computer vision air-writing studio that tracks your hand via webcam and renders smooth digital strokes on a split-screen web dashboard in real time.

## Key Features
- **Split-Screen Live Dashboard:** Displays the mirrored webcam feed with 21-point hand skeleton tracking alongside a clean digital whiteboard.
- **Smooth Ink Engine:** Uses velocity-based adaptive smoothing, a deadzone/spike rejection filter, and quadratic Bézier curves to eliminate raw hand-tracking jitter.
- **Active Writing Zone:** Maps the comfortable center 70% of the camera frame to 100% of the canvas for effortless letter spacing.
- **Built-in Controls:** Color swatches, instant clear, and one-click PNG export.

## Gesture Controls
| Gesture | Mode | Action |
| :--- | :--- | :--- |
| **Open Palm (5 fingers)** | `PALM_READY` | Activates cursor without drawing |
| **Index Finger Only** | `WRITE` | Draws smooth strokes on the canvas |
| **Index + Middle Finger** | `HOVER` | Lifts pen to move between letters/words |
| **Closed Fist (hold ~0.7s)** | `CLEAR` | Clears the entire canvas |

## Tech Stack
- **Backend & Vision:** Python, FastAPI, Uvicorn, OpenCV, MediaPipe Tasks API (`HandLandmarker`)
- **Frontend:** HTML5 Canvas, CSS Grid, Server-Sent Events (SSE)

## Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/harshitdubey6306-alt/air-canvas.git](https://github.com/harshitdubey6306-alt/air-canvas.git)
   cd air-canvas
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the server:
   ```bash
   uvicorn app:app --reload
   ```
4. Open **`http://127.0.0.1:8000`** in your browser.