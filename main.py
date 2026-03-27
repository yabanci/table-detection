"""
Table cleaning detection — CLI entry point.

Usage:
    # Interactive ROI selection (single table)
    python main.py --video video1.mp4

    # Inline multi-table ROIs
    python main.py --video video1.mp4 \\
        --roi "Table 1:420,310,180,120" \\
        --roi "Table 2:650,200,160,110"

    # JSON config file
    python main.py --video video1.mp4 --config tables.json --headless
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

from pipeline import (
    PersonDetector,
    TableZone,
    TableStateMachine,
    VideoProcessor,
    compute_stats,
    zones_from_config,
)


# ── CLI args ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--video",    required=True, help="Input video path")
    p.add_argument("--output",   default="output.mp4", help="Annotated output video")
    p.add_argument(
        "--roi", action="append", metavar="NAME:x,y,w,h",
        help="Table zone (repeatable). Format: 'Table 1:420,310,180,120'",
    )
    p.add_argument(
        "--config", default=None,
        help="JSON file with table zones: [{name, roi:[x,y,w,h]}, ...]",
    )
    p.add_argument("--headless",  action="store_true", help="No preview window")
    p.add_argument("--conf",      type=float, default=0.4,   help="YOLO confidence")
    p.add_argument("--iou",       type=float, default=0.15,  help="Min ROI overlap fraction")
    p.add_argument("--min-secs",  type=float, default=1.5,   help="Debounce seconds")
    return p.parse_args()


# ── ROI helpers ───────────────────────────────────────────────────────────────

def _parse_roi_arg(s: str) -> tuple[str, tuple[int, int, int, int]]:
    """Parse 'Table 1:420,310,180,120' → ('Table 1', (420,310,180,120))."""
    if ":" not in s:
        raise ValueError(
            f"--roi must be 'Name:x,y,w,h', got: {s!r}"
        )
    name, coords = s.split(":", 1)
    parts = tuple(int(v.strip()) for v in coords.split(","))
    if len(parts) != 4:
        raise ValueError(f"Expected 4 integers in ROI coords, got: {coords!r}")
    return name.strip(), parts  # type: ignore[return-value]


def select_roi_interactive(video_path: str) -> tuple[int, int, int, int]:
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print("[error] Cannot read first frame.", file=sys.stderr)
        sys.exit(1)
    print("\n[ROI] Draw rectangle around the table — ENTER/SPACE to confirm, C to redo.")
    roi = cv2.selectROI(
        "Select table ROI — press ENTER when done",
        frame, showCrosshair=True, fromCenter=False,
    )
    cv2.destroyAllWindows()
    if roi == (0, 0, 0, 0):
        print("[error] No ROI selected.", file=sys.stderr)
        sys.exit(1)
    return roi  # type: ignore[return-value]


def build_zones(args: argparse.Namespace) -> list[TableZone]:
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            config = json.load(f)
        print(f"[config] Loaded {len(config)} table(s) from {args.config}")
        return zones_from_config(config, min_secs=args.min_secs)

    if args.roi:
        zones = []
        for raw in args.roi:
            name, roi = _parse_roi_arg(raw)
            zones.append(TableZone(
                name=name, roi=roi,
                fsm=TableStateMachine(min_seconds=args.min_secs),
            ))
        return zones

    # Interactive single-table fallback
    roi = select_roi_interactive(args.video)
    return [TableZone(
        name="Table 1", roi=roi,
        fsm=TableStateMachine(min_seconds=args.min_secs),
    )]


# ── Report ────────────────────────────────────────────────────────────────────

def print_report(events_df: pd.DataFrame, stats: dict, video_path: str, zones) -> None:
    print("\n── Event log ────────────────────────────────────────")
    state_events = events_df[events_df["event"].isin(["empty", "occupied"])]
    print(state_events[["table", "timestamp_sec", "event"]].to_string(index=False))

    print("\n── Statistics ───────────────────────────────────────")
    for table, s in stats.items():
        print(f"\n  {table}")
        for k, v in s.items():
            if v is not None:
                print(f"    {k:<22} {v}")


def save_report(
    events_df: pd.DataFrame,
    stats: dict,
    output_stem: Path,
) -> None:
    csv_path = output_stem.with_suffix(".csv")
    events_df.to_csv(csv_path, index=False)
    print(f"[csv]    {csv_path}")

    txt_path = output_stem.with_suffix(".txt")
    lines = ["Table detection report", "=" * 40, ""]
    for table, s in stats.items():
        lines.append(f"Table: {table}")
        for k, v in s.items():
            lines.append(f"  {k:<22} {v}")
        lines.append("")
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {txt_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args  = parse_args()
    zones = build_zones(args)

    print(f"\n[zones]  {len(zones)} table(s): {[z.name for z in zones]}")

    detector  = PersonDetector(conf=args.conf)
    processor = VideoProcessor(zones, detector, iou_thresh=args.iou)

    total_frames = [0]

    def progress(idx: int, total: int) -> None:
        total_frames[0] = total
        if idx % 300 == 0 and total > 0:
            print(f"  … {idx}/{total} ({100*idx//total}%)")

    print(f"[run]    Processing {args.video} …\n")
    events_df, heatmap = processor.process(
        args.video, args.output,
        headless=args.headless,
        progress_cb=progress,
    )

    print(f"\n[video]  Saved → {args.output}")

    # Save heatmap image
    heatmap_path = Path(args.output).with_name(
        Path(args.output).stem + "_heatmap.jpg"
    )
    cv2.imwrite(str(heatmap_path), heatmap)
    print(f"[heatmap] Saved → {heatmap_path}")

    stats = compute_stats(events_df)
    print_report(events_df, stats, args.video, zones)
    save_report(events_df, stats, Path(args.output))


if __name__ == "__main__":
    main()
