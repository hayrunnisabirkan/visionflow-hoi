<div align="center">

# 👁️ VisionFlow-HOI

**Real-time Human-Object Interaction analysis & workflow compliance monitoring**

Tracks objects and hands on a desk from a live camera feed, measures how long each hand touches each object,
verifies that a defined procedure (SOP) is followed in the correct order, and generates a session report.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.x-5C3EE8?logo=opencv&logoColor=white)
![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-111F68)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20API-0097A7?logo=google&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)

![Demo](assets/demo.gif)

<sub>Live demo: hand landmarks, tracked objects with IDs, contact timing and the SOP checklist (top right).</sub>

</div>

---

## ✨ Features

| | Feature | How |
|---|---|---|
| 🎯 | **Object detection & tracking** | YOLO11 + ByteTrack, persistent `track_id` across frames, GPU (CUDA) |
| ✋ | **Hand tracking** | MediaPipe HandLandmarker: 21 landmarks per hand, left/right, palm center |
| 🤝 | **Contact detection** | Palm center inside the bounding box **or** within 40 px of it |
| ⏱️ | **Debouncing** | A contact is confirmed only after **0.5 s** of continuous touch |
| 📊 | **Duration measurement** | Live contact time + total interaction time per object |
| 🔁 | **Workflow compliance** | Finite State Machine (FSM): **red alert** on out-of-order steps |
| 🗄️ | **Reporting** | Every session is saved to CSV and SQLite, queryable with SQL |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["📷 Camera"] --> B["VideoStream<br/>camera.py"]
    B --> C["YOLO11 + ByteTrack<br/>objects + IDs"]
    B --> D["MediaPipe<br/>21 landmarks + palm center"]
    C --> E["InteractionTracker<br/>contact · debounce · duration"]
    D --> E
    E --> F["WorkflowMonitor<br/>FSM / SOP check"]
    E --> G["SessionLogger"]
    F --> G
    G --> H[("CSV")]
    G --> I[("SQLite")]
```

Each module has a single responsibility:

| Module | Responsibility |
|---|---|
| `src/visionflow/io/camera.py` | Safely manages the camera / video source via a context manager |
| `src/visionflow/io/detector.py` | YOLO + ByteTrack object tracking, MediaPipe hand landmarks, drawing |
| `src/visionflow/core/interaction.py` | Geometry, contact candidates, debouncing, durations and events |
| `src/visionflow/core/workflow.py` | State machine that enforces the SOP order |
| `src/visionflow/io/logger.py` | CSV + SQLite logging, SQL summary queries |
| `app/main.py` | Main loop, configuration, on-screen UI (thin driver) |

`core/` holds pure, hardware-free logic (easy to unit test); `io/` talks to the camera, models and files.

---

## 🧠 How it works

### 1. Contact geometry
The palm center is the mean of landmarks 0, 5, 9, 13 and 17. Shortest distance from a point to a box:

$$d_x = \max(x_1 - x,\ 0,\ x - x_2) \qquad d_y = \max(y_1 - y,\ 0,\ y - y_2) \qquad d = \sqrt{d_x^2 + d_y^2}$$

If the point is inside the box, $d = 0$. If $d$ < `PIXEL_THRESHOLD`, it is a **contact candidate**.

### 2. Debouncing
To avoid counting a hand that merely passes by, a state is kept for every **(hand, object_id)** pair:

```
candidate started ──(0.5 s continuous)──► CONFIRMED ──(contact lost)──► event logged + duration added
        │
        └──(lost before 0.5 s)──► ignored
```

### 3. Workflow (SOP) state machine
Example procedure: `bottle → cup → cell phone`

```mermaid
stateDiagram-v2
    [*] --> Step1
    Step1 --> Step2: bottle ✓
    Step2 --> Step3: cup ✓
    Step3 --> Completed: cell phone ✓
    Step1 --> Step1: cup / phone ✗ order error
    Step2 --> Step2: bottle / phone ✗ order error
    Step3 --> Step3: bottle / cup ✗ order error
    Completed --> [*]
```

Objects not in the SOP (book, scissors…) are ignored. Each contact is sent to the FSM **only once**.

---

## 🚀 Installation

```bash
git clone https://github.com/hayrunnisabirkan/visionflow-hoi.git
cd visionflow-hoi
python -m venv .venv
.venv\Scripts\Activate.ps1            # macOS/Linux: source .venv/bin/activate

# 1) PyTorch: install with the command from the selector at https://pytorch.org (match your CUDA version)
# 2) Other dependencies:
pip install -r requirements.txt
pip install -e . --no-deps            # installs the visionflow package (editable)
```

Download the hand model into the `models/` folder:
[`hand_landmarker.task`](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task)

YOLO weights (`yolo11n.pt`) are downloaded automatically on first run.

## ▶️ Usage

```bash
python app/main.py
```

Run it from the project root. Press `q` in the video window to quit. A session summary is printed to the terminal on exit.

All settings are at the top of `app/main.py`:

| Constant | Default | Meaning |
|---|---|---|
| `SOP` | `["bottle", "cell phone"]` | Expected step order (COCO class names) |
| `PIXEL_THRESHOLD` | `40` | Palm-to-box contact distance (px) |
| `DEBOUNCE_SEC` | `0.5` | Time required to confirm a contact |
| `CONF_THRESHOLD` | `0.4` | YOLO confidence threshold |
| `IGNORED_CLASSES` | `{"person"}` | Classes excluded from contact checks |

---

## 📁 Outputs

**`outputs/session_report.csv`**: one row per event

```csv
oturum_id,olay_tipi,nesne,track_id,el,baslangic,bitis,sure_sn,aciklama
20261209_160242,sira_hatasi,cell phone,4,Right,1.0,1.0,0.0,Sira hatasi: cell phone (beklenen: bottle)
20261209_160242,etkilesim,bottle,3,Right,2.0,4.5,2.5,
```

**`outputs/sessions.db`**: the same data in the `events` table. Example query, total time per object:

```sql
SELECT nesne, ROUND(SUM(sure_sn), 2) AS total_sec
FROM events
WHERE olay_tipi = 'etkilesim'
GROUP BY nesne
ORDER BY total_sec DESC;
```

All queries are parameterized (`?`), which protects against SQL injection.

---

## 📈 Performance

| Hardware | Pipeline | Result |
|---|---|---|
| RTX 4060 Laptop (CUDA) | YOLO11n + ByteTrack (GPU) + MediaPipe (CPU) | **~13 FPS** end-to-end |

## ⚠️ Known limitations & future work
- If a hand fully covers an object, YOLO may briefly lose it and ByteTrack may assign a new ID. The SQL summary groups by object **name**, so total time is unaffected.
- MediaPipe runs on the CPU; running YOLO and MediaPipe in separate threads could raise FPS.
- A short "release tolerance" (e.g. 0.2 s) could bridge brief contact drops.
- The SOP could be loaded from a JSON/YAML file.
- The small `yolo11n` model sometimes confuses a phone held from the back with a `remote`; a larger model (`yolo11s`/`yolo11m`) or fine-tuning would reduce this.
---

## 🛠️ Tech stack
Python 3.12 · OpenCV · Ultralytics YOLO11 · ByteTrack · MediaPipe Tasks API · PyTorch (CUDA) · NumPy · SQLite · CSV