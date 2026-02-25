# 🎯 Targeted Entrance Monitoring System (TEMS)

**Single-employee face recognition entrance monitor. GPU-accelerated. Standalone Windows service.**

---

## What This System Does

Monitors your entrance camera 24/7 and **only reacts to one specific employee**. Everyone else is ignored. When that employee crosses the entrance line, the system logs the exact time to a CSV file.

- ✅ Works even if the employee changes clothes
- ✅ Works from a top-angle camera
- ✅ Runs as a background Windows service (survives reboots)
- ✅ Uses your NVIDIA GPU for fast inference
- ✅ Auto-reconnects if camera drops

---

## Quick Start (4 Steps)

### Step 1 — Install dependencies

```bat
setup.bat
```

This installs PyTorch (GPU), YOLOv8, InsightFace, and all other requirements.

---

### Step 2 — Configure camera & employee

Edit `config/settings.yaml`:

```yaml
# Your camera RTSP URL
RTSP_URL: "rtsp://admin:password@192.168.1.100:554/stream1"

# Employee to track
TARGET_EMPLOYEE_NAME: "John Doe"
TARGET_EMPLOYEE_ID: "EMP001"
```

---

### Step 3 — Enroll the employee

Put 5-15 clear photos of the employee in a folder, then run:

```bat
ENROLL_EMPLOYEE.bat
```

Or directly:
```
python main.py --enroll --name "John Doe" --images C:\Photos\john\
```

**Photo tips for best accuracy:**
- Clear face, good lighting
- Multiple angles (front, slight left/right)
- Include some photos taken from above (similar to your camera angle)
- Different expressions are fine
- Avoid blurry or very dark photos

---

### Step 4 — Start monitoring

```bat
START_MONITOR.bat
```

Or:
```
python main.py --run
```

---

## Commands Reference

| Command | Description |
|---|---|
| `python main.py --run` | Start the monitoring service |
| `python main.py --enroll --name "John" --images ./photos/` | Enroll employee |
| `python main.py --test-camera` | Test RTSP connection |
| `python main.py --run --verbose` | Run with debug logging |
| `setup.bat` | Install all dependencies (run once) |

---

## As a Windows Service (Auto-start on Boot)

Install as a Windows Service so it runs automatically:

```
pip install pywin32
python scripts/windows_service.py install
python scripts/windows_service.py start
```

Commands:
```
python scripts/windows_service.py start     # Start service
python scripts/windows_service.py stop      # Stop service  
python scripts/windows_service.py restart   # Restart service
python scripts/windows_service.py status    # Check if running
python scripts/windows_service.py remove    # Uninstall service
```

---

## How It Works

```
RTSP Camera
    │
    ▼
[CameraReader]          Thread 1: Reads frames at 25fps, puts in queue
    │
    ▼
[PersonDetector]        YOLOv8 on GPU → detects all person bounding boxes
    │
    ▼
[ByteTracker]          Assigns stable Track IDs (Track #42 stays Track #42)
    │
    ▼
[FaceRecognizer]        Every 5 frames: crop each person, run InsightFace,
    │                   compare 512-D ArcFace embedding against enrolled data
    │                   Cosine similarity ≥ 0.45 → it's the target
    ▼
[EntryDetector]         Virtual tripwire: did the target's bbox cross ENTRY_LINE_Y?
    │                   Direction-aware: only triggers outside→inside
    ▼
[EntryLogger]           Writes to logs/entry_events.csv
```

---

## Entry Log Format

Entries are logged to `logs/entry_events.csv`:

```csv
timestamp_unix,date,time,employee_name,employee_id,track_id,confirmed_frames,note
1737654321.234,2026-01-23,09:15:21,John Doe,EMP001,42,18,
1737654901.876,2026-01-23,09:25:01,John Doe,EMP001,45,12,
```

---

## Configuration Reference

All settings in `config/settings.yaml`:

| Setting | Default | Description |
|---|---|---|
| `RTSP_URL` | — | Your camera stream URL |
| `TARGET_EMPLOYEE_NAME` | "John Doe" | Name logged in CSV |
| `FACE_RECOGNITION_THRESHOLD` | 0.45 | Match confidence (lower = stricter, 0.3–0.6) |
| `ENTRY_LINE_Y` | 0.5 | Tripwire position (0=top, 1=bottom of frame) |
| `ENTRY_COOLDOWN_SECONDS` | 30 | Prevent duplicate entries within N seconds |
| `PROCESS_EVERY_N_FRAMES` | 2 | Skip frames (2=process every other frame) |
| `FACE_DETECTION_INTERVAL` | 5 | Run face recognition every N frames |
| `PERSON_DETECTION_MODEL` | yolov8n.pt | YOLOv8 model (n/s/m/l/x = faster/accurate) |

---

## GPU Requirements

- **NVIDIA GPU**: Any CUDA-capable GPU (GTX 1060+ recommended, RTX series ideal)
- **CUDA Toolkit**: Version 11.8 or 12.x
- **VRAM**: 4GB minimum, 8GB+ recommended for yolov8m/l/x models
- **Your 12GB GPU**: Can comfortably run yolov8x (most accurate) + InsightFace simultaneously

### Verify GPU is working:
```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Tuning Guide

**False negatives (missing the employee):**
- Lower `FACE_RECOGNITION_THRESHOLD` (try 0.4)
- Add more enrollment photos
- Add photos from the same camera angle

**False positives (wrong person triggered):**
- Raise `FACE_RECOGNITION_THRESHOLD` (try 0.55)
- Increase `ENTRY_CONFIRMATION_FRAMES`

**Performance issues:**
- Switch to `yolov8n.pt` (fastest)
- Increase `PROCESS_EVERY_N_FRAMES` to 3 or 4
- Increase `FACE_DETECTION_INTERVAL` to 8 or 10

**Entry line not triggering correctly:**
- Adjust `ENTRY_LINE_Y` to match where people physically enter
- For a top-angle camera where entrance is at top of frame, try `ENTRY_LINE_Y: 0.3`

---

## Log Files

| File | Contents |
|---|---|
| `logs/entrance_monitor.log` | Full system log (rotates at 10MB) |
| `logs/entry_events.csv` | Entry events only (timestamp, name, ID) |

---

## Troubleshooting

**"No enrolled faces found"**
→ Run the enrollment step first: `python main.py --enroll ...`

**"Cannot open stream"**
→ Run `python main.py --test-camera` and check the URL
→ Test URL in VLC: Media → Open Network Stream → paste RTSP URL

**"CUDA not available"**
→ Install CUDA Toolkit from nvidia.com
→ Reinstall PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu121`

**"insightface import error"**
→ Run: `pip install insightface onnxruntime-gpu`

---

## Requirements

```
Python 3.10+
NVIDIA GPU with CUDA
CUDA Toolkit 11.8 or 12.x
cuDNN (recommended)
```

Python packages: see `requirements.txt`
