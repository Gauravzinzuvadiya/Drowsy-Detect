# 😴 Drowsiness Detector

> Real-time driver / student drowsiness detection using **MediaPipe Face Mesh**, **Eye Aspect Ratio (EAR)**, and a **FastAPI + WebSocket** backend — all running in your browser.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-ff6f00?logo=google)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📸 How It Works

```
Webcam → Browser (base64 JPEG) → WebSocket → FastAPI
       ← Annotated frame + stats ←─────────────────
```

1. The browser captures webcam frames and sends them over a **WebSocket** to the FastAPI server.
2. **MediaPipe Face Mesh** detects 468 facial landmarks in real time.
3. The **Eye Aspect Ratio (EAR)** is calculated for both eyes:

   ```
   EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 × ‖p1−p4‖)
   ```

4. If EAR drops below **0.25** for **20+ consecutive frames**, a drowsiness alert fires.
5. The annotated frame is sent back and rendered in the browser alongside live stats.

---

## 🗂 Project Structure

| File | Role |
|------|------|
| `detector.py` | Core brain — MediaPipe face mesh + EAR algorithm + alert logic |
| `main.py` | FastAPI server — receives frames via WebSocket, returns annotated frames |
| `index.html` | Full UI — webcam capture, EAR meter, alert display, session stats |
| `requirements.txt` | All Python dependencies |
| `README.md` | This file |

---

## 🚀 Quick Start

### 1 — Clone the repo

```bash
git clone https://github.com/your-username/drowsiness-detector.git
cd drowsiness-detector
```

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Python 3.10+** recommended. If you're on Windows, install the `pygame` wheels separately if audio alerts are needed.

### 3 — Run the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 4 — Open the UI

Navigate to **http://localhost:8000** in your browser, click **▶ Start Detection**, and allow camera access.

---

## ⚙️ Configuration

Edit the constants at the top of `detector.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `EAR_THRESHOLD` | `0.25` | EAR value below which eyes are "closed" |
| `EAR_CONSEC_FRAMES` | `20` | Frames of closed eyes before alert triggers |
| `ALERT_SOUND_FILE` | `alert.wav` | Path to optional audio alert file |

---

## 📊 UI Features

- **Live annotated video** — eye landmarks drawn in green (alert = red)
- **EAR meter** — colour-coded bar (green → orange → red)
- **Session stats** — blinks, alert count, elapsed time, FPS
- **Event log** — timestamped alerts and status changes
- **Start / Stop / Reset** controls

---

## 🧠 Algorithm Detail

### Eye Aspect Ratio (EAR)

The EAR was introduced by Soukupová & Čech (2016). Six landmarks around each eye are used:

```
p1 ──────────── p4
   p2        p5
   p3        p6
```

- `A = ‖p2 − p6‖`  (vertical)
- `B = ‖p3 − p5‖`  (vertical)
- `C = ‖p1 − p4‖`  (horizontal)
- `EAR = (A + B) / (2C)`

When both eyes are fully open EAR ≈ 0.3–0.4; during a blink it drops briefly to ~0; sustained closure indicates drowsiness.

---

## 🖥 Requirements

- Python 3.10+
- Webcam (any USB or built-in camera)
- Modern browser (Chrome / Edge / Firefox)
- No GPU required — MediaPipe runs fast on CPU

---

## 📦 Dependencies

```
fastapi        uvicorn        websockets
opencv-python  mediapipe      numpy
scipy          pygame
```

Install all with `pip install -r requirements.txt`.

---

## 🔮 Roadmap

- [ ] PERCLOS metric (% eye closure over time)
- [ ] Head-pose estimation for nodding detection
- [ ] Mobile-friendly responsive layout
- [ ] Docker container for one-command deploy
- [ ] Data export (CSV session logs)

---

## 📄 License

MIT © 2024 — feel free to use, modify, and distribute.

---

## 🙏 Credits

- [MediaPipe](https://mediapipe.dev/) — face mesh inference
- [FastAPI](https://fastapi.tiangolo.com/) — async Python web framework
- Soukupová & Čech — *Real-Time Eye Blink Detection using Facial Landmarks* (2016)
