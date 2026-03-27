"""
Table cleaning detection prototype.

Tracks a single table ROI in a video, classifies its state
(empty / occupied), and reports average time between a guest
leaving and the next person approaching.

Usage:
    python main.py --video video1.mp4 [--output output.mp4] [--headless]

Options:
    --video     Path to input video file (required)
    --output    Path for annotated output video (default: output.mp4)
    --roi       Comma-separated x,y,w,h of the table ROI (skip interactive selection)
    --headless  Run without displaying a preview window (useful on servers)
    --conf      YOLO confidence threshold, 0.0-1.0 (default: 0.4)
    --iou       Minimum IoU of detection box vs ROI to count as "in zone" (default: 0.15)
    --min-secs  Minimum seconds a state must persist before being recorded (default: 1.5)
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video",    required=True, help="Input video path")
    p.add_argument("--output",   default="output.mp4", help="Output annotated video path")
    p.add_argument("--roi",      default=None,
                   help="x,y,w,h of table ROI; if omitted, an interactive window opens")
    p.add_argument("--headless", action="store_true",
                   help="Disable preview window (write output.mp4 only)")
    p.add_argument("--conf",     type=float, default=0.4,
                   help="YOLO detection confidence threshold (default: 0.4)")
    p.add_argument("--iou",      type=float, default=0.15,
                   help="Minimum IoU of person box with ROI to count as 'in zone' (default: 0.15)")
    p.add_argument("--min-secs", type=float, default=1.5,
                   help="Min seconds a state must hold before registering (default: 1.5)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Detector abstraction — YOLO preferred, falls back to MOG2
# ---------------------------------------------------------------------------

class PersonDetector:
    """Wraps YOLOv8n (Ultralytics) or falls back to MOG2 background subtraction."""

    def __init__(self, conf: float = 0.4):
        self.conf = conf
        self._model = None
        self._bg_sub = None
        self._use_yolo = False
        self._init(conf)

    def _init(self, conf: float) -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import]
            print("[detector] Loading YOLOv8n …")
            self._model = YOLO("yolov8n.pt")   # auto-downloads on first run
            self._use_yolo = True
            print("[detector] YOLOv8n ready.")
        except ImportError:
            print("[detector] Ultralytics not found — falling back to MOG2 motion detector.")
            self._bg_sub = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=50, detectShadows=True
            )
            self._use_yolo = False

    # Returns list of (x1, y1, x2, y2) bounding boxes for detected persons.
    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self._use_yolo:
            return self._detect_yolo(frame)
        return self._detect_mog2(frame)

    def _detect_yolo(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        results = self._model(frame, conf=self.conf, classes=[0], verbose=False)
        boxes = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                boxes.append((x1, y1, x2, y2))
        return boxes

    def _detect_mog2(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """
        With MOG2 we can't classify 'person' specifically, so we return
        contour bounding boxes of significant foreground blobs as proxies.
        """
        mask = self._bg_sub.apply(frame)
        # Remove shadows (value 127) — keep only definite foreground (255)
        _, thresh = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  kernel)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            if cv2.contourArea(c) < 2000:   # ignore tiny noise blobs
                continue
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((x, y, x + w, y + h))
        return boxes


# ---------------------------------------------------------------------------
# IoU helper
# ---------------------------------------------------------------------------

def iou_box_roi(box: tuple[int, int, int, int],
                roi: tuple[int, int, int, int]) -> float:
    """
    Returns the fraction of the ROI area that overlaps with the detection box.
    (intersection / roi_area  — intentionally asymmetric so a person partially
     in the zone still counts.)
    """
    bx1, by1, bx2, by2 = box
    rx, ry, rw, rh = roi
    rx2, ry2 = rx + rw, ry + rh

    ix1 = max(bx1, rx)
    iy1 = max(by1, ry)
    ix2 = min(bx2, rx2)
    iy2 = min(by2, ry2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    roi_area = rw * rh
    return inter / roi_area if roi_area > 0 else 0.0


# ---------------------------------------------------------------------------
# ROI selection
# ---------------------------------------------------------------------------

def select_roi_interactive(video_path: str) -> tuple[int, int, int, int]:
    """Show the first frame and let the user draw a rectangle."""
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print("[error] Cannot read first frame for ROI selection.", file=sys.stderr)
        sys.exit(1)

    print("\n[ROI] Draw a rectangle around the TABLE, then press ENTER or SPACE.")
    print("      Press C to cancel and restart selection.\n")
    roi = cv2.selectROI("Select table ROI — press ENTER when done", frame,
                        showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    if roi == (0, 0, 0, 0):
        print("[error] No ROI selected. Exiting.", file=sys.stderr)
        sys.exit(1)

    print(f"[ROI] Selected: x={roi[0]}, y={roi[1]}, w={roi[2]}, h={roi[3]}")
    return roi   # (x, y, w, h)


def parse_roi(roi_str: str) -> tuple[int, int, int, int]:
    parts = [int(v.strip()) for v in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must be x,y,w,h (4 integers)")
    return tuple(parts)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

# State constants
STATE_EMPTY    = "empty"
STATE_OCCUPIED = "occupied"

# Colour for the ROI rectangle: BGR
COLOUR = {
    STATE_EMPTY:    (0, 200, 0),    # green
    STATE_OCCUPIED: (0, 0, 220),    # red
}


class TableStateMachine:
    """
    Simple debounced state machine.

    A state change is only committed once the candidate state persists for
    at least `min_seconds`.  This prevents single-frame flickers from
    creating spurious events.
    """

    def __init__(self, min_seconds: float = 1.5):
        self.min_seconds  = min_seconds
        self.state        = STATE_EMPTY       # confirmed state
        self._candidate   = STATE_EMPTY       # tentative next state
        self._candidate_since: float | None = None

    def update(self, person_in_zone: bool, timestamp: float) -> str | None:
        """
        Feed one frame's occupancy verdict.

        Returns the NEW confirmed state string if a transition just happened,
        otherwise None.
        """
        new_candidate = STATE_OCCUPIED if person_in_zone else STATE_EMPTY

        if new_candidate != self._candidate:
            # Candidate switched — reset the debounce clock
            self._candidate       = new_candidate
            self._candidate_since = timestamp
            return None

        # Same candidate — check if it has held long enough
        if (self._candidate != self.state
                and self._candidate_since is not None
                and (timestamp - self._candidate_since) >= self.min_seconds):
            self.state = self._candidate
            return self.state

        return None


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

def compute_analytics(events: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(events)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    return df


def compute_delay_stats(events_df: pd.DataFrame) -> dict:
    """
    For each EMPTY → OCCUPIED transition, measure the gap (seconds).
    Returns dict with count / mean / median / min / max.
    """
    if events_df.empty:
        return {}

    # Convert back to float seconds for arithmetic
    ts = events_df.copy()
    ts["ts_sec"] = ts["timestamp"].astype("int64") / 1e9

    delays = []
    prev_empty_ts = None
    for _, row in ts.iterrows():
        if row["event"] == STATE_EMPTY:
            prev_empty_ts = row["ts_sec"]
        elif row["event"] == STATE_OCCUPIED and prev_empty_ts is not None:
            delays.append(row["ts_sec"] - prev_empty_ts)
            prev_empty_ts = None   # consume it

    if not delays:
        return {}

    s = pd.Series(delays)
    return {
        "transitions":    len(delays),
        "mean_delay_sec": round(s.mean(), 2),
        "median_delay_sec": round(s.median(), 2),
        "min_delay_sec":  round(s.min(), 2),
        "max_delay_sec":  round(s.max(), 2),
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    # ── open video ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"[error] Cannot open video: {args.video}", file=sys.stderr)
        sys.exit(1)

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[video] {width}x{height}  {fps:.1f} fps  {total} frames  → {args.video}")

    # ── ROI ─────────────────────────────────────────────────────────────────
    if args.roi:
        roi = parse_roi(args.roi)
    else:
        roi = select_roi_interactive(args.video)

    rx, ry, rw, rh = roi
    print(f"[roi]   x={rx}  y={ry}  w={rw}  h={rh}")

    # ── detector & state machine ─────────────────────────────────────────────
    detector = PersonDetector(conf=args.conf)
    fsm      = TableStateMachine(min_seconds=args.min_secs)

    # ── output writer ────────────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    # ── event log ────────────────────────────────────────────────────────────
    events: list[dict] = []
    # Log the initial state
    events.append({"frame": 0, "timestamp": 0.0, "event": STATE_EMPTY})

    frame_idx   = 0
    t_start     = time.perf_counter()

    print("\n[run]   Processing — press Q in preview to stop early.\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        timestamp = frame_idx / fps   # seconds from start

        # ── detect persons ───────────────────────────────────────────────────
        boxes = detector.detect(frame)

        # ── check ROI occupancy ──────────────────────────────────────────────
        person_in_zone = any(iou_box_roi(b, roi) >= args.iou for b in boxes)

        # ── state machine ────────────────────────────────────────────────────
        new_state = fsm.update(person_in_zone, timestamp)
        if new_state is not None:
            events.append({"frame": frame_idx, "timestamp": timestamp, "event": new_state})
            label = "OCCUPIED" if new_state == STATE_OCCUPIED else "EMPTY"
            print(f"  t={timestamp:7.2f}s  frame={frame_idx:6d}  → {label}")

        # ── draw annotations ─────────────────────────────────────────────────
        colour = COLOUR[fsm.state]

        # ROI rectangle
        cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), colour, 3)

        # State label above ROI
        label_text = f"TABLE: {fsm.state.upper()}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (rx, ry - th - 12), (rx + tw + 8, ry), colour, -1)
        cv2.putText(frame, label_text, (rx + 4, ry - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # Draw all detection boxes (thin, semi-transparent feel via alpha blend not available
        # in VideoWriter; just draw thin boxes)
        for bx1, by1, bx2, by2 in boxes:
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (200, 200, 0), 1)

        # Timestamp overlay
        ts_text = f"{int(timestamp // 60):02d}:{timestamp % 60:05.2f}"
        cv2.putText(frame, ts_text, (10, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

        writer.write(frame)

        if not args.headless:
            cv2.imshow("Table Detection — Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[run]   Stopped early by user.")
                break

        frame_idx += 1

        if frame_idx % 300 == 0:
            elapsed = time.perf_counter() - t_start
            pct = 100 * frame_idx / total if total > 0 else 0
            print(f"  … {frame_idx}/{total} frames ({pct:.0f}%)  "
                  f"elapsed {elapsed:.0f}s")

    cap.release()
    writer.release()
    if not args.headless:
        cv2.destroyAllWindows()

    print(f"\n[done]  Annotated video saved → {args.output}")

    # ── analytics ────────────────────────────────────────────────────────────
    events_df = compute_analytics(events)
    stats     = compute_delay_stats(events_df)

    print("\n── Event log ────────────────────────────────")
    print(events_df.to_string(index=False))

    print("\n── Delay statistics (empty → next person) ───")
    if stats:
        for k, v in stats.items():
            print(f"  {k:<22} {v}")
    else:
        print("  Not enough transitions to compute statistics.")

    # Save CSV alongside output
    csv_path = Path(args.output).with_suffix(".csv")
    events_df.to_csv(csv_path, index=False)
    print(f"\n[csv]   Events saved → {csv_path}")

    # Save plain-text report
    report_path = Path(args.output).with_suffix(".txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Table detection report\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Input video : {args.video}\n")
        f.write(f"ROI         : x={rx}  y={ry}  w={rw}  h={rh}\n\n")
        f.write("Event log:\n")
        f.write(events_df.to_string(index=False))
        f.write("\n\nDelay statistics (empty → next person):\n")
        if stats:
            for k, v in stats.items():
                f.write(f"  {k:<22} {v}\n")
        else:
            f.write("  Not enough transitions.\n")
    print(f"[txt]   Report saved → {report_path}")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run(parse_args())
