# Helmet & Vest PPE Detection — Intrusion Detection

This project provides a practical pipeline to detect mandatory PPE (helmet and safety vest) and use it for intrusion detection in restricted or hazardous zones. It builds on YOLO models
(provided weights: `yolov8n.pt`, `yolov8m.pt`, `yolo11n.pt`, `yolo11m.pt`) and includes scripts for training, inference, and a Streamlit UI.

## Overview

- Detects helmets and vests on people from images/videos/streams.
- Flags non-compliant personnel (no helmet and/or no vest).
- Intrusion detection: raises alerts when a person enters a restricted zone without required PPE.
- Comes with dataset structure (`data/`) and training labels (`data/labels/`).

## Key Features

- Fast inference with YOLOv8/YOLO11.
- Zone-based intrusion detection using simple polygons.
- Compliance logic: configurable rules for required PPE.
- Streamlit dashboard for quick testing and demos.
- Reproducible training via `train.py` and `data.yaml`.

## Project Layout

```
fix_labels.py          # Label utilities
requirements.txt       # Python dependencies
streamlit_app.py       # Streamlit UI for live/demo
train.py               # Training entrypoint
*.pt                   # Pretrained/finetuned YOLO weights

data/
  data.yaml            # YOLO dataset config
  images/{train,val,test}
  labels/{train,val,test}  # YOLO txt labels (class cx cy w h)

runs/                  # Training and inference outputs
```

## Setup

Use PowerShell (`pwsh`) and a virtual environment.

```powershell
# From the repo root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

If you use GPU, install the matching CUDA dependencies for your PyTorch build (see PyTorch docs).

## Quickstart (Inference)

Run detection on an image or video using the Streamlit app or a CLI snippet.

### Streamlit

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run streamlit_app.py
```

In the UI, choose a model (e.g., `yolov8m.pt`), upload an image/video, and enable "Intrusion detection" with a zone.

### CLI (example)

If you prefer a minimal script, adapt this snippet inside `streamlit_app.py` or create one-off code using ultralytics:

```python
from ultralytics import YOLO
import cv2

model = YOLO("yolov8m.pt")
frame = cv2.imread("data/images/test/example.jpg")
# results = model.predict(source=frame, conf=0.25)
# post-process boxes/classes for PPE compliance and zones
```

## Intrusion Detection

Intrusion detection combines two checks:

1. Person inside a restricted zone (polygon/ROI).
2. Person not wearing required PPE (helmet and vest).

Recommended logic:

- Define a polygonal zone in image coordinates (e.g., via Streamlit drawing or preset points).
- For each detected `person`, compute the point-in-polygon test using the person box centroid.
- Evaluate PPE compliance by associating `helmet` and `vest` detections to the nearest person (IoU or proximity).
- Raise an alert when `(in_zone == True) and (helmet == False or vest == False)`.

Suggested thresholds:

- Detection confidence: 0.25–0.5 depending on camera quality.
- Association IoU threshold: 0.3–0.5.
- NMS IoU: 0.45.

Alerting examples:

- Visual: draw red box and label `INTRUSION: PPE MISSING`.
- Log: append JSON to `runs/detect/predict/intrusions.json` with timestamp and frame ID.
- Action hooks: trigger webhook/HTTP call (add in app config).

## Dataset and Labels

- `data/data.yaml` should reference `images/train`, `images/val`, and class names, e.g. `[person, helmet, vest]`.
- Labels follow YOLO format per line: `class cx cy w h` (normalized floats). See `data/labels/*/*.txt`.
- Use `fix_labels.py` to sanity-check or convert labels (e.g., reindex classes or normalize).

## Training

Train a model on the provided dataset.

```powershell
.\.venv\Scripts\Activate.ps1
python train.py --data data/data.yaml --weights yolov8n.pt --img 640 --epochs 50 --batch 16 --project runs/detect/train
```

Notes:

- Choose weights: `yolov8n.pt` (small, fast), `yolov8m.pt` (more accurate), `yolo11*` for latest.
- Adjust `img`, `epochs`, and `batch` to your hardware.
- Outputs are written under `runs/detect/train*/`.

## Streamlit App Usage

- Launch via `streamlit run streamlit_app.py`.
- Select model and source: webcam, RTSP, file.
- Draw or load a restricted zone polygon.
- Toggle compliance rules (helmet/vest required) and alerting options.
- Review detections and intrusion events in the right panel.

## Results & Outputs

- Inference images/videos: `runs/detect/predict/`.
- Training artifacts: `runs/detect/train*/` (weights, metrics, confusion matrices).
- Optional intrusion logs: `runs/detect/predict/intrusions.json`.

## Troubleshooting

- No GPU found: ensure PyTorch CUDA build matches your CUDA runtime, or run CPU-only.
- Poor detections: increase `img` size to 640–960, bump confidence to 0.25–0.35, use `yolov8m.pt`.
- Label mismatches: verify class order in `data.yaml` aligns with label files; use `fix_labels.py`.
- RTSP/stream issues: check codec and latency; try `ffmpeg` install.

## Roadmap

- Multi-zone support with per-zone policies.
- Hardhat class vs generic helmet classification.
- Tracking-based association for stable PPE compliance across frames.
- Alert integrations (MQTT, webhooks, email).

## License

See `data/LICENSE` for dataset licensing. Code is provided for research/demonstration; review and adapt for production safety use.
