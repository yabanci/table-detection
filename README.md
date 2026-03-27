# Table Cleaning Detection

Detects whether restaurant tables are **empty** or **occupied** from a
surveillance video and reports how long it takes for the next person
to approach after guests leave.

---

## Quick start

```bash
pip install -r requirements.txt

# Interactive ROI selection (single table)
python main.py --video video1.mp4

# Multiple tables via inline args
python main.py --video video1.mp4 \
    --roi "Table 1:420,310,180,120" \
    --roi "Table 2:650,290,170,130"

# Multiple tables via JSON config
python main.py --video video1.mp4 --config tables_example.json --headless

# Streamlit dashboard
streamlit run streamlit_app.py
```

On first run, **YOLOv8n** weights (~6 MB) are downloaded automatically.
If `ultralytics` is not installed, the script falls back to **MOG2**
background subtraction (no extra downloads, lower accuracy).

---

## Architecture

```
pipeline.py          Core logic (shared by CLI and UI)
├── PersonDetector   YOLOv8n + ByteTrack  /  MOG2 fallback
├── TableZone        Per-table state + dwell tracking
├── TableStateMachine  Debounced empty ↔ occupied FSM
├── VideoProcessor   Frame loop, annotation, heatmap accumulation
└── compute_stats    Delay + dwell analytics

main.py              CLI entry point
streamlit_app.py     Browser UI (upload → define zones → run → results)
tables_example.json  Sample multi-table config
```

---

## CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--video` | *(required)* | Input video path |
| `--output` | `output.mp4` | Annotated output video |
| `--roi` | *(interactive)* | `"Name:x,y,w,h"` — repeatable |
| `--config` | — | JSON file with table zones |
| `--headless` | off | No preview window |
| `--conf` | `0.4` | YOLO confidence threshold |
| `--iou` | `0.15` | Min overlap fraction (box ∩ ROI / ROI area) |
| `--min-secs` | `1.5` | Debounce: seconds a state must hold to register |

---

## How it works

### 1. Detection & tracking

**Primary — YOLOv8n + ByteTrack** (`ultralytics`):
- COCO class 0 ("person") detections above `--conf`.
- `model.track(persist=True)` assigns stable track IDs across frames
  via ByteTrack — prevents a walking bystander from counting as
  "someone at the table" when only their foot briefly overlaps the zone.

**Fallback — MOG2** (`cv2.createBackgroundSubtractorMOG2`):
- Foreground blobs > 2 000 px² are treated as persons.
- No track IDs → dwell time stats are unavailable.

### 2. Zone occupancy

A person is counted **in a zone** when the intersection of their
bounding box with the ROI covers ≥ `--iou` of the ROI area (default 15%).
This asymmetric overlap handles tall people whose box extends above the
table zone.

### 3. Debounced state machine

```
empty ──(person present ≥ min_secs)──► occupied
occupied ──(no person ≥ min_secs)────► empty
```

The `min_secs` debounce suppresses flicker from momentary occlusions or
detection misses.

### 4. Dwell tracking (ByteTrack only)

Each track ID is timestamped when it enters / leaves a zone.
Exit events are stored as `event = "dwell"` with a `duration_sec` field,
giving per-person stay duration independent of table state.

### 5. Analytics

For every **empty → occupied** transition the gap (seconds) is measured.
The report includes: transitions count, mean / median / min / max delay,
and mean dwell time per person.

### 6. Heatmap

A float32 accumulator is incremented inside every detection bounding box
each frame.  After processing it is normalised and colourised with
`cv2.COLORMAP_JET` → `output_heatmap.jpg`.

---

## Output files

| File | Contents |
|------|----------|
| `output.mp4` | Annotated video — ROI box (green = empty, red = occupied), person boxes with track IDs |
| `output.csv` | Full event log: table, frame, timestamp_sec, event, duration_sec (dwell rows) |
| `output.txt` | Plain-text statistics report |
| `output_heatmap.jpg` | Person presence density map |

---

## Streamlit dashboard

```bash
streamlit run streamlit_app.py
```

Features:
- Upload any video from the browser
- First-frame preview with ROI overlay for coordinate reference
- Add / remove table zones dynamically
- Import / export zone config as JSON
- Live progress bar during processing
- Results: stats table, Altair timeline chart, dwell table, heatmap
- One-click download for video, CSV, heatmap

---

## Typical result (fill in after running)

```
Input video : video1.mp4
ROI         : Table 1 — x=420  y=310  w=180  h=120

Delay statistics (empty → next person):
  transitions           8
  mean_delay_sec        47.30
  median_delay_sec      42.15
  min_delay_sec         18.60
  max_delay_sec         94.10
  mean_dwell_sec        14.20
```

---

## Known limitations

- MOG2 cannot distinguish waiters from guests; ByteTrack cannot either
  without fine-tuning on uniform classification.
- Camera must be stationary (moving camera breaks MOG2; YOLO still works
  but ROI coordinates become incorrect).
- The `avc1` codec is tried first for browser compatibility; falls back
  to `mp4v` if unavailable.
- Heavily occluded persons may miss detection frames; the debounce
  reduces but does not eliminate false `empty` pulses.

---

## Dependencies

```
opencv-python >= 4.8
numpy         >= 1.24
pandas        >= 2.0
ultralytics   >= 8.0    # optional — comment out to use MOG2
altair        >= 5.0    # Streamlit timeline chart
streamlit     >= 1.35
```
