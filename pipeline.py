"""
Core pipeline: detection/tracking, multi-table state machines, analytics.
Shared by main.py (CLI) and streamlit_app.py (UI).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────

STATE_EMPTY    = "empty"
STATE_OCCUPIED = "occupied"

COLOUR = {
    STATE_EMPTY:    (0, 200, 0),   # green
    STATE_OCCUPIED: (0, 0, 220),   # red
}


# ── Geometry ──────────────────────────────────────────────────────────────────

def overlap_fraction(
    box: tuple[int, int, int, int],
    roi: tuple[int, int, int, int],
) -> float:
    """Fraction of ROI area covered by detection box (asymmetric IoU)."""
    bx1, by1, bx2, by2 = box
    rx, ry, rw, rh = roi
    rx2, ry2 = rx + rw, ry + rh

    ix1, iy1 = max(bx1, rx), max(by1, ry)
    ix2, iy2 = min(bx2, rx2), min(by2, ry2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    roi_area = rw * rh
    return ((ix2 - ix1) * (iy2 - iy1)) / roi_area if roi_area else 0.0


# ── State machine ─────────────────────────────────────────────────────────────

class TableStateMachine:
    """
    Debounced two-state machine (empty ↔ occupied).
    A transition is only committed once the candidate state persists
    for at least `min_seconds` — suppresses single-frame flickers.
    """

    def __init__(self, min_seconds: float = 1.5) -> None:
        self.min_seconds         = min_seconds
        self.state               = STATE_EMPTY
        self._candidate          = STATE_EMPTY
        self._candidate_since: Optional[float] = None

    def update(self, person_in_zone: bool, timestamp: float) -> Optional[str]:
        """
        Feed one frame's occupancy verdict.
        Returns the new confirmed state if a transition just fired, else None.
        """
        new_candidate = STATE_OCCUPIED if person_in_zone else STATE_EMPTY

        if new_candidate != self._candidate:
            self._candidate       = new_candidate
            self._candidate_since = timestamp
            return None

        if (
            self._candidate != self.state
            and self._candidate_since is not None
            and (timestamp - self._candidate_since) >= self.min_seconds
        ):
            self.state = self._candidate
            return self.state

        return None


# ── Table zone ────────────────────────────────────────────────────────────────

@dataclass
class TableZone:
    name: str
    roi:  tuple[int, int, int, int]            # x, y, w, h
    fsm:  TableStateMachine = field(default_factory=TableStateMachine)
    # ByteTrack IDs currently inside the zone
    _active_ids:   set   = field(default_factory=set,  repr=False)
    # {track_id: entry_timestamp_sec}
    _dwell_starts: dict  = field(default_factory=dict, repr=False)

    def reset(self) -> None:
        self.fsm          = TableStateMachine(self.fsm.min_seconds)
        self._active_ids  = set()
        self._dwell_starts = {}


# ── Person detector ───────────────────────────────────────────────────────────

class PersonDetector:
    """
    Primary:  YOLOv8n + ByteTrack (ultralytics).
    Fallback: MOG2 background subtraction (no extra install).

    Returns list of (track_id_or_None, x1, y1, x2, y2).
    """

    def __init__(self, conf: float = 0.4) -> None:
        self.conf      = conf
        self._model    = None
        self._bg_sub   = None
        self._use_yolo = False
        self._setup()

    def _setup(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import]
            print("[detector] Loading YOLOv8n …")
            self._model    = YOLO("yolov8n.pt")
            self._use_yolo = True
            print("[detector] YOLOv8n + ByteTrack ready.")
        except ImportError:
            print("[detector] ultralytics not found — using MOG2 fallback.")
            self._bg_sub = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=50, detectShadows=True
            )

    @property
    def backend(self) -> str:
        return "yolov8n+bytetrack" if self._use_yolo else "mog2"

    def detect(
        self, frame: np.ndarray
    ) -> list[tuple[Optional[int], int, int, int, int]]:
        return self._yolo(frame) if self._use_yolo else self._mog2(frame)

    def _yolo(self, frame):
        results = self._model.track(
            frame, conf=self.conf, classes=[0], persist=True, verbose=False
        )
        out = []
        for r in results:
            ids = r.boxes.id
            for i, box in enumerate(r.boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                tid = int(ids[i].item()) if ids is not None else None
                out.append((tid, x1, y1, x2, y2))
        return out

    def _mog2(self, frame):
        mask = self._bg_sub.apply(frame)
        _, thresh = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  k)
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        out = []
        for c in contours:
            if cv2.contourArea(c) < 2000:
                continue
            x, y, w, h = cv2.boundingRect(c)
            out.append((None, x, y, x + w, y + h))
        return out


# ── Frame annotation ──────────────────────────────────────────────────────────

def annotate_frame(
    frame: np.ndarray,
    zones: list[TableZone],
    detections: list[tuple],
    timestamp: float,
) -> np.ndarray:
    h = frame.shape[0]

    # Person bounding boxes — thin yellow, with track ID label
    for tid, x1, y1, x2, y2 in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 200), 1)
        if tid is not None:
            cv2.putText(
                frame, f"#{tid}", (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 200), 1, cv2.LINE_AA,
            )

    # Table zone rectangles
    for zone in zones:
        rx, ry, rw, rh = zone.roi
        colour = COLOUR[zone.fsm.state]
        cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), colour, 3)
        label = f"{zone.name}: {zone.fsm.state.upper()}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (rx, ry - th - 10), (rx + tw + 8, ry), colour, -1)
        cv2.putText(
            frame, label, (rx + 4, ry - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
        )

    # Timestamp overlay
    mm, ss = int(timestamp // 60), timestamp % 60
    cv2.putText(
        frame, f"{mm:02d}:{ss:05.2f}", (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA,
    )

    return frame


# ── Video processor ───────────────────────────────────────────────────────────

class VideoProcessor:
    """
    Runs the full pipeline on a video file.

    Returns:
        events_df  — DataFrame(table, frame, timestamp_sec, event)
        heatmap    — np.ndarray BGR image (same size as video) showing
                     accumulated person presence density
    """

    def __init__(
        self,
        zones: list[TableZone],
        detector: PersonDetector,
        iou_thresh: float = 0.15,
    ) -> None:
        self.zones      = zones
        self.detector   = detector
        self.iou_thresh = iou_thresh

    # Reset all zone state machines so the processor can be reused
    def reset_zones(self) -> None:
        for z in self.zones:
            z.reset()

    def process(
        self,
        video_path: str,
        output_path: str,
        headless: bool = False,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Try h264 first (browser-compatible); fall back to mp4v
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Heatmap accumulator (float32)
        heatmap_acc = np.zeros((height, width), dtype=np.float32)

        events: list[dict] = []
        for zone in self.zones:
            events.append({
                "table": zone.name, "frame": 0,
                "timestamp_sec": 0.0, "event": STATE_EMPTY,
            })

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp  = frame_idx / fps
            detections = self.detector.detect(frame)

            # Accumulate heatmap from detection boxes
            for _, x1, y1, x2, y2 in detections:
                x1c, y1c = max(0, x1), max(0, y1)
                x2c, y2c = min(width, x2), min(height, y2)
                heatmap_acc[y1c:y2c, x1c:x2c] += 1.0

            for zone in self.zones:
                in_zone_ids: set = set()
                for tid, x1, y1, x2, y2 in detections:
                    if overlap_fraction((x1, y1, x2, y2), zone.roi) >= self.iou_thresh:
                        # Use track ID if available; otherwise use a unique sentinel
                        in_zone_ids.add(tid if tid is not None else object())

                person_in_zone = bool(in_zone_ids)

                # Dwell time bookkeeping (only works with track IDs)
                if self.detector._use_yolo:
                    real_ids = {t for t in in_zone_ids if isinstance(t, int)}
                    for tid in real_ids - zone._active_ids:
                        zone._dwell_starts[tid] = timestamp
                    for tid in zone._active_ids - real_ids:
                        entry_ts = zone._dwell_starts.pop(tid, None)
                        if entry_ts is not None:
                            events.append({
                                "table": zone.name, "frame": frame_idx,
                                "timestamp_sec": round(timestamp, 3),
                                "event": "dwell",
                                "duration_sec": round(timestamp - entry_ts, 2),
                                "track_id": tid,
                            })
                    zone._active_ids = real_ids

                new_state = zone.fsm.update(person_in_zone, timestamp)
                if new_state is not None:
                    events.append({
                        "table": zone.name, "frame": frame_idx,
                        "timestamp_sec": round(timestamp, 3),
                        "event": new_state,
                    })

            frame = annotate_frame(frame, self.zones, detections, timestamp)
            writer.write(frame)

            if not headless:
                cv2.imshow("Table Detection — Q to quit", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if progress_cb:
                progress_cb(frame_idx, total)

            frame_idx += 1

        cap.release()
        writer.release()
        if not headless:
            cv2.destroyAllWindows()

        # Build colourised heatmap overlay
        if heatmap_acc.max() > 0:
            norm = (heatmap_acc / heatmap_acc.max() * 255).astype(np.uint8)
        else:
            norm = heatmap_acc.astype(np.uint8)
        heatmap_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

        df = pd.DataFrame(events)
        return df, heatmap_bgr


# ── Analytics ─────────────────────────────────────────────────────────────────

def compute_stats(events_df: pd.DataFrame) -> dict[str, dict]:
    """
    Per-table statistics:
      - Number of empty→occupied transitions
      - Mean / median / min / max gap (seconds) between table becoming empty
        and next person arriving
      - Average dwell time per person (if dwell events present)
    """
    if events_df.empty:
        return {}

    result: dict[str, dict] = {}
    for table_name, grp in events_df.groupby("table"):
        grp = grp.sort_values("timestamp_sec")

        # Delay stats
        delays     = []
        prev_empty = None
        for _, row in grp.iterrows():
            if row["event"] == STATE_EMPTY:
                prev_empty = row["timestamp_sec"]
            elif row["event"] == STATE_OCCUPIED and prev_empty is not None:
                delays.append(row["timestamp_sec"] - prev_empty)
                prev_empty = None

        s = pd.Series(delays, dtype=float)

        # Dwell stats
        dwell_rows = grp[grp["event"] == "dwell"]
        dwell_s    = dwell_rows["duration_sec"].dropna() if "duration_sec" in grp.columns else pd.Series([], dtype=float)

        result[table_name] = {
            "transitions":         len(delays),
            "mean_delay_sec":      round(s.mean(),   2) if len(s) else None,
            "median_delay_sec":    round(s.median(), 2) if len(s) else None,
            "min_delay_sec":       round(s.min(),    2) if len(s) else None,
            "max_delay_sec":       round(s.max(),    2) if len(s) else None,
            "mean_dwell_sec":      round(dwell_s.mean(), 2) if len(dwell_s) else None,
        }

    return result


# ── Config helpers ────────────────────────────────────────────────────────────

def zones_from_config(
    config: list[dict], min_secs: float = 1.5
) -> list[TableZone]:
    """
    Load zones from a list of dicts:
        [{"name": "Table 1", "roi": [x, y, w, h]}, ...]
    """
    zones = []
    for item in config:
        roi = tuple(int(v) for v in item["roi"])
        if len(roi) != 4:
            raise ValueError(f"ROI must be [x, y, w, h]: {item}")
        zones.append(TableZone(
            name=item["name"],
            roi=roi,       # type: ignore[arg-type]
            fsm=TableStateMachine(min_seconds=min_secs),
        ))
    return zones
