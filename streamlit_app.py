"""
Streamlit dashboard for table cleaning detection.

Run:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from pipeline import (
    PersonDetector,
    TableZone,
    TableStateMachine,
    VideoProcessor,
    compute_stats,
    STATE_EMPTY,
    STATE_OCCUPIED,
)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Table Detection",
    page_icon="🍽️",
    layout="wide",
)

st.title("Table Cleaning Detection")
st.caption("Upload a video, define table zones, run detection.")


# ── Session state defaults ────────────────────────────────────────────────────

def _init_state() -> None:
    defaults = {
        "zones_cfg": [{"name": "Table 1", "roi": [0, 0, 200, 150]}],
        "processed": False,
        "events_df": pd.DataFrame(),
        "stats":     {},
        "output_path": None,
        "heatmap":   None,
        "video_info": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Sidebar — settings ────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Settings")
    conf     = st.slider("YOLO confidence",   0.1, 0.9, 0.4, 0.05)
    iou      = st.slider("Min ROI overlap",   0.05, 0.5, 0.15, 0.05)
    min_secs = st.slider("Debounce (s)",       0.5, 5.0, 1.5, 0.5)

    st.divider()
    st.header("About")
    st.markdown(
        "**Backend**: YOLOv8n + ByteTrack  \n"
        "**Fallback**: MOG2 background subtraction  \n"
        "[GitHub](https://github.com)"
    )


# ── Step 1: upload video ──────────────────────────────────────────────────────

st.header("1 · Upload video")

uploaded = st.file_uploader(
    "Choose a video file", type=["mp4", "avi", "mov", "mkv"]
)

if uploaded:
    # Save to temp file so OpenCV can read it
    tmp_dir   = Path(tempfile.mkdtemp())
    video_path = tmp_dir / uploaded.name
    video_path.write_bytes(uploaded.read())

    # Read metadata & first frame
    cap = cv2.VideoCapture(str(video_path))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first_frame = cap.read()
    cap.release()

    st.session_state["video_info"] = {
        "path": str(video_path), "fps": fps,
        "width": width, "height": height, "total": total,
    }

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Width",  f"{width} px")
    col2.metric("Height", f"{height} px")
    col3.metric("FPS",    f"{fps:.1f}")
    col4.metric("Frames", f"{total}")

    if ok:
        st.image(
            cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB),
            caption="First frame — use pixel coordinates below to define table zones",
            use_container_width=True,
        )


# ── Step 2: define table zones ────────────────────────────────────────────────

st.header("2 · Define table zones")

st.info(
    "Use the first frame above as a reference. "
    "Enter the pixel coordinates of each table rectangle (x = left edge, y = top edge)."
)

zones_cfg: list[dict] = st.session_state["zones_cfg"]

# Add / remove table buttons
col_add, col_remove, _ = st.columns([1, 1, 5])
if col_add.button("＋ Add table"):
    zones_cfg.append({"name": f"Table {len(zones_cfg) + 1}", "roi": [0, 0, 200, 150]})
    st.session_state["zones_cfg"] = zones_cfg
    st.rerun()
if col_remove.button("－ Remove last") and len(zones_cfg) > 1:
    zones_cfg.pop()
    st.session_state["zones_cfg"] = zones_cfg
    st.rerun()

# Render editors for each zone
for i, zone_cfg in enumerate(zones_cfg):
    with st.expander(f"**{zone_cfg['name']}**", expanded=True):
        c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
        zone_cfg["name"] = c1.text_input(
            "Name", value=zone_cfg["name"], key=f"name_{i}"
        )
        x = c2.number_input("x",  value=int(zone_cfg["roi"][0]), min_value=0, key=f"x_{i}")
        y = c3.number_input("y",  value=int(zone_cfg["roi"][1]), min_value=0, key=f"y_{i}")
        w = c4.number_input("w",  value=int(zone_cfg["roi"][2]), min_value=1, key=f"w_{i}")
        h = c5.number_input("h",  value=int(zone_cfg["roi"][3]), min_value=1, key=f"h_{i}")
        zone_cfg["roi"] = [x, y, w, h]

st.session_state["zones_cfg"] = zones_cfg

# Preview ROI overlay on first frame
if uploaded and ok:
    preview = first_frame.copy()
    colours = [(0, 200, 0), (220, 0, 0), (0, 0, 220), (200, 200, 0), (200, 0, 200)]
    for i, z in enumerate(zones_cfg):
        rx, ry, rw, rh = z["roi"]
        c = colours[i % len(colours)]
        cv2.rectangle(preview, (rx, ry), (rx + rw, ry + rh), c, 3)
        cv2.putText(preview, z["name"], (rx + 4, ry + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2, cv2.LINE_AA)
    st.image(
        cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
        caption="ROI preview — adjust coordinates above if needed",
        use_container_width=True,
    )

# JSON config export / import
with st.expander("Import / Export JSON config"):
    st.download_button(
        "Download tables.json",
        data=json.dumps(zones_cfg, indent=2),
        file_name="tables.json",
        mime="application/json",
    )
    uploaded_cfg = st.file_uploader("Upload tables.json", type="json", key="cfg_upload")
    if uploaded_cfg:
        st.session_state["zones_cfg"] = json.load(uploaded_cfg)
        st.rerun()


# ── Step 3: run detection ─────────────────────────────────────────────────────

st.header("3 · Run detection")

run_btn = st.button(
    "▶ Process video",
    type="primary",
    disabled=not bool(uploaded),
)

if run_btn:
    info = st.session_state["video_info"]

    zones = [
        TableZone(
            name=z["name"],
            roi=tuple(z["roi"]),      # type: ignore[arg-type]
            fsm=TableStateMachine(min_seconds=min_secs),
        )
        for z in zones_cfg
    ]

    detector  = PersonDetector(conf=conf)
    processor = VideoProcessor(zones, detector, iou_thresh=iou)

    output_path = str(Path(info["path"]).parent / "output.mp4")

    progress_bar = st.progress(0, text="Processing …")
    status_text  = st.empty()

    def progress_cb(idx: int, total: int) -> None:
        if total > 0:
            frac = min(idx / total, 1.0)
            progress_bar.progress(frac, text=f"Frame {idx} / {total}")

    with st.spinner("Running detection …"):
        events_df, heatmap = processor.process(
            info["path"], output_path,
            headless=True, progress_cb=progress_cb,
        )

    progress_bar.progress(1.0, text="Done!")

    st.session_state.update({
        "processed":   True,
        "events_df":   events_df,
        "stats":       compute_stats(events_df),
        "output_path": output_path,
        "heatmap":     heatmap,
    })
    st.rerun()


# ── Step 4: results ───────────────────────────────────────────────────────────

if st.session_state["processed"]:
    st.header("4 · Results")

    events_df   = st.session_state["events_df"]
    stats       = st.session_state["stats"]
    output_path = st.session_state["output_path"]
    heatmap     = st.session_state["heatmap"]

    # ── Summary stats ────────────────────────────────────────────────────────
    st.subheader("Summary statistics")

    if stats:
        rows = []
        for table, s in stats.items():
            rows.append({"Table": table, **s})
        stats_df = pd.DataFrame(rows).set_index("Table")
        st.dataframe(stats_df, use_container_width=True)
    else:
        st.warning("Not enough transitions to compute statistics.")

    # ── Event timeline ────────────────────────────────────────────────────────
    st.subheader("Event timeline")

    state_events = events_df[events_df["event"].isin([STATE_EMPTY, STATE_OCCUPIED])].copy()

    if not state_events.empty:
        # Map state to numeric for chart
        state_events["occupied"] = (state_events["event"] == STATE_OCCUPIED).astype(int)

        import altair as alt  # type: ignore[import]

        chart = (
            alt.Chart(state_events)
            .mark_line(interpolate="step-after")
            .encode(
                x=alt.X("timestamp_sec:Q", title="Time (s)"),
                y=alt.Y("occupied:Q",      title="Occupied (1=yes)",
                        scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("table:N", title="Table"),
                tooltip=["table", "timestamp_sec", "event"],
            )
            .properties(height=250)
        )
        st.altair_chart(chart, use_container_width=True)

    # ── Dwell times ───────────────────────────────────────────────────────────
    dwell_events = events_df[events_df["event"] == "dwell"]
    if not dwell_events.empty:
        st.subheader("Per-person dwell times (ByteTrack)")
        st.dataframe(
            dwell_events[["table", "timestamp_sec", "track_id", "duration_sec"]],
            use_container_width=True,
        )

    # ── Heatmap ───────────────────────────────────────────────────────────────
    st.subheader("Person presence heatmap")
    if heatmap is not None:
        st.image(
            cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB),
            caption="Accumulated person presence (red = most activity)",
            use_container_width=True,
        )

    # ── Raw event log ─────────────────────────────────────────────────────────
    with st.expander("Raw event log"):
        st.dataframe(events_df, use_container_width=True)

    # ── Downloads ─────────────────────────────────────────────────────────────
    st.subheader("Downloads")
    dl1, dl2, dl3 = st.columns(3)

    if output_path and Path(output_path).exists():
        with open(output_path, "rb") as f:
            dl1.download_button(
                "Download output.mp4",
                data=f.read(),
                file_name="output.mp4",
                mime="video/mp4",
            )

    csv_bytes = events_df.to_csv(index=False).encode()
    dl2.download_button(
        "Download events.csv",
        data=csv_bytes,
        file_name="events.csv",
        mime="text/csv",
    )

    if heatmap is not None:
        _, heatmap_buf = cv2.imencode(".jpg", heatmap)
        dl3.download_button(
            "Download heatmap.jpg",
            data=heatmap_buf.tobytes(),
            file_name="heatmap.jpg",
            mime="image/jpeg",
        )
