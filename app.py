
import torch
# torch.set_num_interop_threads(2)   # Must be before ANY torch operations
torch.set_num_threads(14)

# NOW import everything else
# import cv2
# import numpy as np
from fastapi import FastAPI


import av
import cv2
import time
import psutil
import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
from tracker_core.tracker import ObjectTracker

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YOLO11 Live Webcam Tracker",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Live Webcam Object Tracking")
st.caption("Camera: your laptop browser  |  Inference: Azure ML D16v5 CPU  |  YOLO11")

# ── Sidebar Controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Model & Tracker")

    model_choice = st.selectbox(
        "Model",
        ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolov8n.pt", "yolov8s.pt"],
        index=1
    )
    tracker_choice = st.radio("Tracker", ["botsort", "bytetrack"], index=0)

    st.divider()
    st.subheader("🎛️ Inference Settings")
    conf_threshold = st.slider("Confidence",      0.10, 1.00, 0.40, 0.05)
    iou_threshold  = st.slider("IoU (NMS)",        0.10, 1.00, 0.45, 0.05)
    imgsz          = st.select_slider(
        "Input Resolution", options=[320, 416, 480, 640], value=480,
        help="Keep ≤640 for smooth webcam FPS"
    )
    num_threads    = st.slider("CPU Threads", 4, 16, 14)

    st.divider()
    st.subheader("🎯 Class Filter")
    CLASS_OPTIONS = {
        "All Classes":          None,
        "👤 Person":            [0],
        "🚗 Vehicles":          [2, 3, 5, 7],
        "🐾 Animals":           list(range(14, 24)),
    }
    class_label      = st.selectbox("Filter", list(CLASS_OPTIONS.keys()))
    selected_classes = CLASS_OPTIONS[class_label]

    st.divider()
    st.subheader("🖥️ System")
    cpu_metric = st.empty()
    ram_metric = st.empty()

# ── WebRTC STUN Config ─────────────────────────────────────────────────────────
# Google's public STUN — works for most home/office networks
# If connection fails, you need a TURN server (see note below)
import os
from dotenv import load_dotenv

load_dotenv()

# NEW — paste this in its place
RTC_CONFIG = RTCConfiguration({
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun.relay.metered.ca:80"]},
        {
            "urls":       "turn:standard.relay.metered.ca:80",
            "username":   "YOUR_METERED_USERNAME",
            "credential": "YOUR_METERED_CREDENTIAL"
        },
        {
            "urls":       "turn:standard.relay.metered.ca:80?transport=tcp",
            "username":   "YOUR_METERED_USERNAME",
            "credential": "YOUR_METERED_CREDENTIAL"
        },
        {
            "urls":       "turn:standard.relay.metered.ca:443",
            "username":   "YOUR_METERED_USERNAME",
            "credential": "YOUR_METERED_CREDENTIAL"
        },
        {
            "urls":       "turns:standard.relay.metered.ca:443",
            "username":   "YOUR_METERED_USERNAME",
            "credential": "YOUR_METERED_CREDENTIAL"
        }
    ]
})
# ── YOLO Video Processor ───────────────────────────────────────────────────────
# This class lives on the SERVER (Azure ML)
# recv() is called for every webcam frame that arrives via WebRTC

class YOLOProcessor(VideoProcessorBase):

    # Use Streamlit session values via class attributes
    # (streamlit-webrtc runs this in a separate thread)
    conf:    float = 0.40
    iou:     float = 0.45
    imgsz:   int   = 480
    classes: list  = None

    def __init__(self):
        self.tracker = ObjectTracker(
            model_name   = model_choice,
            tracker_type = tracker_choice,
            conf         = self.conf,
            iou          = self.iou,
            imgsz        = self.imgsz,
            classes      = self.classes,
            num_threads  = num_threads,
            use_compile  = False    # Disable torch.compile for webcam
                                    # (compile latency hurts live streams)
        )
        self._last_stats = {}

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Called per frame. Runs on server. Returns annotated frame."""

        # WebRTC frame → numpy BGR
        img = frame.to_ndarray(format="bgr24")

        # Update thresholds live from sidebar
        self.tracker.conf    = self.conf
        self.tracker.iou     = self.iou
        self.tracker.classes = self.classes

        # Run YOLO tracking
        annotated, stats = self.tracker.process_frame(img)
        self._last_stats = stats

        # Return annotated frame back to browser
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


# ── Main Panel ─────────────────────────────────────────────────────────────────
col_stream, col_stats = st.columns([3, 1])

with col_stream:
    st.subheader("📷 Webcam Feed")

    # This renders the WebRTC video widget in the browser
    ctx = webrtc_streamer(
        key="yolo-webcam-tracker",
        video_processor_factory=YOLOProcessor,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={
            "video": {
                "width":     {"ideal": 1280},
                "height":    {"ideal": 720},
                "frameRate": {"ideal": 30}
            },
            "audio": False
        },
        async_processing=True,   # Non-blocking — critical for CPU inference
        video_html_attrs={
            "style": {"width": "100%"},
            "autoPlay": True,
            "controls": False,
            "muted": True
        }
    )

with col_stats:
    st.subheader("📊 Live Stats")

    fps_m   = st.empty()
    count_m = st.empty()
    frame_m = st.empty()
    st.divider()
    st.subheader("🆔 Tracked Objects")
    obj_table = st.empty()

# ── Live Stats Update Loop ─────────────────────────────────────────────────────
# Poll the processor's stats while the stream is active

if ctx.state.playing:
    st.success("🟢 Webcam stream active — YOLO running on Azure ML")

    # Sync sidebar controls → processor in real time
    if ctx.video_processor:
        ctx.video_processor.conf    = conf_threshold
        ctx.video_processor.iou     = iou_threshold
        ctx.video_processor.imgsz   = imgsz
        ctx.video_processor.classes = selected_classes

        stats = ctx.video_processor._last_stats
        if stats:
            fps_m.metric("🚀 FPS",      stats.get("fps", 0))
            count_m.metric("📦 Objects", stats.get("object_count", 0))
            frame_m.metric("🎞️ Frames",  stats.get("frame", 0))

            if stats.get("track_ids"):
                df = pd.DataFrame({
                    "ID":    stats["track_ids"],
                    "Class": stats["class_names"],
                    "Conf":  stats["confidences"]
                })
                obj_table.dataframe(df, use_container_width=True, hide_index=True)

        # System metrics
        cpu_metric.metric("🖥️ CPU", f"{psutil.cpu_percent()}%")
        ram = psutil.virtual_memory()
        ram_metric.metric("💾 RAM", f"{ram.used/1e9:.1f}/{ram.total/1e9:.0f} GB")

elif ctx.state.playing is False:
    st.info("👆 Click **START** to begin — your browser will ask for camera permission")