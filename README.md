# Table Cleaning Detection — Prototype

Detects whether a restaurant table is **empty** or **occupied** in a video
and reports how long it takes for the next person to approach after guests leave.

---

## Quick start

```bash
pip install -r requirements.txt
python main.py --video video1.mp4
```

On first run **YOLOv8n** weights (~6 MB) are downloaded automatically by
Ultralytics.  If `ultralytics` is not installed the script falls back to
**MOG2** background subtraction (no extra downloads needed, but less accurate).

---

## CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--video` | *(required)* | Path to input video |
| `--output` | `output.mp4` | Path for annotated video |
| `--roi` | *(interactive)* | `x,y,w,h` of the table zone; skip the GUI selector |
| `--headless` | off | Run without preview window (CI / remote servers) |
| `--conf` | `0.4` | YOLO confidence threshold |
| `--iou` | `0.15` | Min overlap fraction (detection box ∩ ROI / ROI area) |
| `--min-secs` | `1.5` | Debounce: seconds a state must hold before it is recorded |

### Example with fixed ROI (no GUI)

```bash
python main.py --video video1.mp4 \
               --roi 420,310,180,120 \
               --headless \
               --output result.mp4
```

---

## How it works

### 1. Person detection

**Primary** — YOLOv8n (`ultralytics`):
COCO class 0 ("person") detections above `--conf` threshold.

**Fallback** — MOG2 (`cv2.createBackgroundSubtractorMOG2`):
Foreground blobs larger than 2 000 px² are treated as "people".
Accuracy is lower but requires no additional downloads.

### 2. Table zone (ROI)

A single rectangular ROI is chosen **once** — either interactively via
`cv2.selectROI` or via `--roi x,y,w,h`.

A person is considered **in the zone** when the intersection of their
detection bounding box with the ROI covers ≥ `--iou` of the ROI area.

### 3. State machine

Two states: **empty** / **occupied**.
A debounce of `--min-secs` (default 1.5 s) prevents single-frame noise
from generating spurious events.

```
empty ──(person appears, holds ≥ 1.5 s)──► occupied
occupied ──(no person, holds ≥ 1.5 s)────► empty
```

### 4. Analytics

Every confirmed state transition is stored in a Pandas DataFrame with
columns `frame`, `timestamp`, `event`.

For every **empty → occupied** pair the gap (seconds) is measured.
Aggregate statistics (mean / median / min / max) are printed to the
console and saved to `<output>.txt`.

---

## Output files

| File | Contents |
|------|----------|
| `output.mp4` | Input video with ROI box (green = empty, red = occupied) and person bounding boxes |
| `output.csv` | Event log: frame index, timestamp, event name |
| `output.txt` | Plain-text report with statistics |

---

## ROI visualisation

The table zone rectangle changes colour by state:

| Colour | State |
|--------|-------|
| 🟢 Green | Empty — ready to be cleaned or re-used |
| 🔴 Red | Occupied — guest present |

---

## Typical result (example)

> Filled in after running against the actual video.

```
Input video : video1.mp4
ROI         : x=420  y=310  w=180  h=120

Delay statistics (empty → next person):
  transitions           8
  mean_delay_sec        47.30
  median_delay_sec      42.15
  min_delay_sec         18.60
  max_delay_sec         94.10
```

---

## Known limitations

* Only **one** table is tracked per run.
* MOG2 fallback cannot distinguish a waiter from a guest.
* Heavily occluded persons (e.g. someone walking past the camera close-up)
  may briefly trigger a false "occupied" event; the debounce reduces but
  does not eliminate this.
* Camera must be stationary; a moving or shaking camera breaks MOG2.

---

## Dependencies

```
opencv-python >= 4.8
numpy         >= 1.24
pandas        >= 2.0
ultralytics   >= 8.0   # optional — comment out in requirements.txt to use MOG2
```
