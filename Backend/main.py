"""
main.py — FastAPI + WebSocket server for DrowsGuard
"""

import base64
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from detector import DrowsinessDetector

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 DrowsGuard server starting …")
    print("🌐 Open your browser at: http://localhost:8000")
    yield
    print("🛑 Server shutting down.")

app = FastAPI(title="DrowsGuard API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

INDEX_PATH = Path(__file__).parent.parent / "Frontend" / "index.html"

# ── Global detector instance for reset endpoint ────────────────────────────────
_active_detector = None

@app.get("/", response_class=HTMLResponse)
async def root():
    if INDEX_PATH.exists():
        return HTMLResponse(content=INDEX_PATH.read_text(encoding="utf-8"), status_code=200)
    return HTMLResponse(content="<h1>index.html not found</h1>", status_code=404)

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": time.time()}

@app.post("/reset")
async def reset():
    global _active_detector
    if _active_detector:
        _active_detector.reset()
    return JSONResponse({"reset": True})

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global _active_detector
    await websocket.accept()

    detector = DrowsinessDetector()
    _active_detector = detector
    session_start = time.time()
    print(f"✅ Client connected: {websocket.client}")

    try:
        async for message in websocket.iter_text():
            try:
                payload       = json.loads(message)
                img_data      = base64.b64decode(payload["frame"])
                ear_threshold = payload.get("ear_threshold", None)
                closed_frames = payload.get("closed_frames", None)
            except Exception as e:
                await websocket.send_text(json.dumps({"error": f"Bad payload: {e}"}))
                continue

            np_arr = np.frombuffer(img_data, dtype=np.uint8)
            frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_text(json.dumps({"error": "Could not decode image"}))
                continue

            # Returns (annotated_frame, metrics_dict)
            annotated_frame, metrics = detector.process_frame(
                frame,
                ear_threshold=ear_threshold,
                closed_frames=closed_frames
            )

            _, buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frame_b64 = base64.b64encode(buffer).decode("utf-8")

            # ✅ Send frame + nested metrics — matches index.html's data.frame & data.metrics
            response = {
                "frame":   frame_b64,
                "metrics": {
                    "ear":            metrics["ear"],
                    "drowsy":         metrics["drowsy"],
                    "alert_active":   metrics["alert_active"],
                    "total_alerts":   metrics["total_alerts"],
                    "face_detected":  metrics["face_detected"],
                    "closed_frames":  metrics["closed_frames"],
                    "threshold":      metrics["threshold"],
                    "session_elapsed": round(time.time() - session_start, 2),
                }
            }
            await websocket.send_text(json.dumps(response))

    except WebSocketDisconnect:
        print(f"❌ Client disconnected: {websocket.client}")
    except Exception as e:
        print(f"⚠️  Server error: {e}")
        try:
            await websocket.send_text(json.dumps({"error": str(e)}))
        except Exception:
            pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
