# tracker_core/tracker.py

import torch

# def configure_cpu(num_threads: int = 14):
#     try:
#         torch.set_num_interop_threads(2)
#     except RuntimeError:
#         pass  # Already started — skip silently, not critical

#     torch.set_num_threads(num_threads)

# tracker_core/tracker.py
import torch   # ← must keep this import
import cv2
import time
import numpy as np
from ultralytics import YOLO
from .cpu_config import configure_cpu

class ObjectTracker:
    def __init__(
        self,
        model_name: str = "yolo11s.pt",   # 's' model — your D16v5 can handle it
        tracker_type: str = "botsort",
        conf: float = 0.40,
        iou: float  = 0.45,
        imgsz: int  = 640,
        classes: list = None,
        num_threads: int = 14,
        use_compile: bool = True          # torch.compile JIT — big speedup on CPU
    ):
        configure_cpu(num_threads)

        print(f"Loading {model_name}...")
        self.model = YOLO(model_name)

        # torch.compile (PyTorch 2.x) — 20-40% CPU speedup after warmup
        if use_compile:
            try:
                self.model.model = torch.compile(
                    self.model.model,
                    backend="openvino",   # Best CPU backend on Intel Xeon
                    mode="reduce-overhead"
                )
                print("✅ torch.compile with OpenVINO backend active")
            except Exception:
                # Fallback if OpenVINO not available
                self.model.model = torch.compile(
                    self.model.model,
                    backend="inductor",
                    mode="reduce-overhead"
                )
                print("✅ torch.compile with inductor backend active")

        self.tracker_cfg  = f"{tracker_type}.yaml"
        self.conf         = conf
        self.iou          = iou
        self.imgsz        = imgsz
        self.classes      = classes
        self.frame_count  = 0
        self.fps          = 0.0
        self._fps_t       = time.perf_counter()
        self._fps_window  = 15   # Rolling FPS over 15 frames

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        self.frame_count += 1

        results = self.model.track(
            source=frame,
            persist=True,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=self.classes,
            tracker=self.tracker_cfg,
            device="cpu",
            verbose=False,
            half=False    # FP16 not supported on CPU — keep FP32
        )

        # Rolling FPS
        if self.frame_count % self._fps_window == 0:
            elapsed = time.perf_counter() - self._fps_t
            self.fps = self._fps_window / elapsed
            self._fps_t = time.perf_counter()

        annotated = results[0].plot(
            line_width=2,
            font_size=0.5,
            labels=True,
            conf=True
        )

        # Overlay
        cv2.putText(annotated, f"FPS: {self.fps:.1f}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 230, 0), 2)
        cv2.putText(annotated, f"Model: {self.model.ckpt_path.split('/')[-1]}",
                    (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

        boxes = results[0].boxes
        stats = {
            "fps":          round(self.fps, 1),
            "frame":        self.frame_count,
            "object_count": len(boxes) if boxes is not None else 0,
            "track_ids":    (boxes.id.cpu().numpy().astype(int).tolist()
                             if boxes is not None and boxes.id is not None else []),
            "class_names":  ([self.model.names[int(c)] for c in boxes.cls.cpu().numpy()]
                             if boxes is not None else []),
            "confidences":  ([round(float(s), 2) for s in boxes.conf.cpu().numpy()]
                             if boxes is not None else []),
        }
        return annotated, stats

    def warmup(self):
        """Run 3 dummy frames through YOLO to trigger torch.compile JIT compilation."""
        print("Warming up model (torch.compile JIT)...")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(3):
            self.model.track(source=dummy, persist=False,
                             device="cpu", verbose=False)
        print("✅ Warmup complete")

    def reset(self):
        self.frame_count = 0
        self.fps = 0.0
        self._fps_t = time.perf_counter()