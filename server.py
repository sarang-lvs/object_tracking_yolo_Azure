# server.py
# Run with: python server.py
# Open browser at: http://localhost:8501

import os
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

# ── Must be set before any torch operations ────────────────────────────────
os.environ["PYTORCH_NUM_INTEROP_THREADS"] = "2"
os.environ["PYTORCH_NUM_THREADS"]         = "14"
os.environ["OMP_NUM_THREADS"]             = "14"
os.environ["MKL_NUM_THREADS"]             = "14"

# ── Now safe to import tracker ─────────────────────────────────────────────
from tracker_core.tracker import ObjectTracker

# ── FastAPI app ────────────────────────────────────────────────────────────
app = FastAPI()

# ── Single shared tracker instance ────────────────────────────────────────
tracker = ObjectTracker(
    model_name   = "yolo11s.pt",
    tracker_type = "botsort",
    conf         = 0.4,
    use_compile  = False
)


# ── HTML Frontend ──────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>YOLO11 Live Tracker</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            background: #0e0e0e;
            color: #f0f0f0;
            font-family: 'Segoe UI', sans-serif;
        }

        header {
            background: #1a1a2e;
            padding: 16px 30px;
            display: flex;
            align-items: center;
            gap: 12px;
            border-bottom: 2px solid #00c853;
        }

        header h1 { font-size: 22px; color: #00e676; }
        header span { font-size: 13px; color: #888; }

        .main {
            display: flex;
            gap: 20px;
            padding: 20px;
        }

        /* ── Video Panel ── */
        .video-panel { flex: 3; }

        .video-panel img {
            width: 100%;
            border-radius: 10px;
            border: 2px solid #222;
            background: #1a1a1a;
            min-height: 400px;
        }

        .placeholder {
            width: 100%;
            min-height: 400px;
            background: #1a1a1a;
            border-radius: 10px;
            border: 2px dashed #333;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #555;
            font-size: 16px;
        }

        /* ── Controls Panel ── */
        .controls-panel {
            flex: 1;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .card {
            background: #1a1a2e;
            border-radius: 10px;
            padding: 16px;
            border: 1px solid #222;
        }

        .card h3 {
            font-size: 13px;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 12px;
        }

        .metric {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 6px 0;
            border-bottom: 1px solid #222;
        }

        .metric:last-child { border-bottom: none; }
        .metric-label { font-size: 13px; color: #aaa; }
        .metric-value { font-size: 18px; font-weight: bold; color: #00e676; }

        .btn {
            width: 100%;
            padding: 12px;
            font-size: 15px;
            font-weight: bold;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: opacity 0.2s;
        }
        .btn:hover { opacity: 0.85; }
        .btn-start { background: #00c853; color: #000; }
        .btn-stop  { background: #d50000; color: #fff; }

        .status {
            padding: 8px 12px;
            border-radius: 6px;
            font-size: 13px;
            text-align: center;
        }
        .status.connected    { background: #1b5e20; color: #69f0ae; }
        .status.disconnected { background: #1a1a1a; color: #666; }
        .status.error        { background: #b71c1c; color: #ff8a80; }

        label  { font-size: 13px; color: #aaa; display: block; margin-bottom: 4px; }
        select, input[type=range] { width: 100%; margin-bottom: 10px; }

        select {
            background: #111;
            color: #fff;
            border: 1px solid #333;
            padding: 6px;
            border-radius: 6px;
        }

        .slider-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
        }
        .slider-row input { flex: 1; }
        .slider-val { 
            color: #00e676; 
            font-size: 13px; 
            min-width: 36px; 
            text-align: right; 
        }

        #objectList {
            max-height: 200px;
            overflow-y: auto;
            font-size: 12px;
        }
        .obj-row {
            display: flex;
            justify-content: space-between;
            padding: 4px 0;
            border-bottom: 1px solid #1a1a1a;
            color: #ccc;
        }
        .obj-id   { color: #00e676; font-weight: bold; }
        .obj-conf { color: #888; }
    </style>
</head>
<body>

<header>
    <div>
        <h1>🎯 YOLO11 Live Object Tracker</h1>
        <span>FastAPI · WebSocket · Azure ML D16v5 · CPU Inference</span>
    </div>
</header>

<div class="main">

    <!-- ── Video Panel ── -->
    <div class="video-panel">
        <div class="placeholder" id="placeholder">
            👆 Click <strong>&nbsp;Start&nbsp;</strong> to begin webcam tracking
        </div>
        <img id="annotatedFrame" style="display:none" alt="Live Feed"/>
        <!-- Hidden elements for capture -->
        <video  id="localVideo"    autoplay playsinline muted style="display:none"></video>
        <canvas id="captureCanvas" style="display:none"></canvas>
    </div>

    <!-- ── Controls Panel ── -->
    <div class="controls-panel">

        <!-- Status -->
        <div class="card">
            <h3>Status</h3>
            <div class="status disconnected" id="statusBadge">⚫ Not connected</div>
        </div>

        <!-- Controls -->
        <div class="card">
            <h3>Controls</h3>
            <button class="btn btn-start" onclick="startStream()">▶️ Start</button>
            <br><br>
            <button class="btn btn-stop"  onclick="stopStream()">⏹️ Stop</button>
        </div>

        <!-- Settings -->
        <div class="card">
            <h3>Settings</h3>

            <label>Confidence Threshold</label>
            <div class="slider-row">
                <input type="range" id="conf" min="0.1" max="1.0" step="0.05" value="0.4"
                       oninput="document.getElementById('confVal').textContent=this.value;
                                sendSettings()">
                <span class="slider-val" id="confVal">0.4</span>
            </div>

            <label>IoU Threshold</label>
            <div class="slider-row">
                <input type="range" id="iou" min="0.1" max="1.0" step="0.05" value="0.45"
                       oninput="document.getElementById('iouVal').textContent=this.value;
                                sendSettings()">
                <span class="slider-val" id="iouVal">0.45</span>
            </div>

            <label>Class Filter</label>
            <select id="classFilter" onchange="sendSettings()">
                <option value="all">All Classes</option>
                <option value="0">👤 Person</option>
                <option value="2,3,5,7">🚗 Vehicles</option>
                <option value="0,2,3,5,7">👤 Person + Vehicles</option>
                <option value="14,15,16,17,18,19,20,21,22,23">🐾 Animals</option>
            </select>

            <label>Frame Rate (sends/sec)</label>
            <div class="slider-row">
                <input type="range" id="fps_send" min="5" max="30" step="1" value="20"
                       oninput="document.getElementById('fpsVal').textContent=this.value">
                <span class="slider-val" id="fpsVal">20</span>
            </div>
        </div>

        <!-- Live Stats -->
        <div class="card">
            <h3>Live Stats</h3>
            <div class="metric">
                <span class="metric-label">🚀 FPS</span>
                <span class="metric-value" id="statFps">--</span>
            </div>
            <div class="metric">
                <span class="metric-label">📦 Objects</span>
                <span class="metric-value" id="statCount">--</span>
            </div>
            <div class="metric">
                <span class="metric-label">🎞️ Frames</span>
                <span class="metric-value" id="statFrames">--</span>
            </div>
        </div>

        <!-- Tracked Objects -->
        <div class="card">
            <h3>Tracked Objects</h3>
            <div id="objectList"><span style="color:#555">No objects yet</span></div>
        </div>

    </div>
</div>

<script>
    let ws        = null;
    let stream    = null;
    let running   = false;
    let frameCount = 0;
    let lastFpsTime = Date.now();
    let sendInterval = null;

    // ── Start Stream ──────────────────────────────────────────────────────
    async function startStream() {
        try {
            stream = await navigator.mediaDevices.getUserMedia({
    video: {
        width:           { ideal: 1280 },
        height:          { ideal: 720  },
        frameRate:       { ideal: 30   },
        facingMode:      "environment",   // use rear camera if available
        focusMode:       "continuous",    // continuous autofocus
        zoom:            1.0,
        whiteBalanceMode: "continuous",
        exposureMode:    "continuous"
    },
    audio: false
});

// After stream is assigned, apply advanced focus constraints
const videoTrack = stream.getVideoTracks()[0];
const capabilities = videoTrack.getCapabilities();
console.log("Camera capabilities:", capabilities);

// Apply focus if supported
if (capabilities.focusMode && capabilities.focusMode.includes("continuous")) {
    await videoTrack.applyConstraints({
        advanced: [{ focusMode: "continuous" }]
    });
    console.log("✅ Continuous autofocus enabled");
} else {
    console.log("⚠️ Autofocus not supported by this camera");
}

// Optionally force focus distance if autofocus not available
if (capabilities.focusDistance) {
    await videoTrack.applyConstraints({
        advanced: [{ 
            focusMode:     "manual",
            focusDistance: capabilities.focusDistance.min  // focus to infinity
        }]
    });
    console.log("✅ Manual focus set to max distance");
}
        } catch (e) {
            setStatus('error', '❌ Camera access denied');
            return;
        }

        const video = document.getElementById('localVideo');
        video.srcObject = stream;
        await video.play();

        // Connect WebSocket
        ws = new WebSocket(`ws://${window.location.host}/ws`);
        ws.binaryType = 'blob';

        ws.onopen = () => {
            setStatus('connected', '🟢 Connected — tracking active');
            running = true;
            document.getElementById('placeholder').style.display    = 'none';
            document.getElementById('annotatedFrame').style.display = 'block';
            sendSettings();   // send initial settings
            startSendLoop();  // start frame sending
        };

        ws.onmessage = (event) => {
            // Annotated JPEG frame from server
            const url = URL.createObjectURL(event.data);
            const img = document.getElementById('annotatedFrame');
            // Revoke old blob URL to avoid memory leak
            if (img.src.startsWith('blob:')) URL.revokeObjectURL(img.src);
            img.src = url;

            // FPS counter
            frameCount++;
            const now = Date.now();
            if (now - lastFpsTime >= 1000) {
                document.getElementById('statFps').textContent = frameCount;
                frameCount  = 0;
                lastFpsTime = now;
            }
        };

        ws.onerror = () => setStatus('error', '❌ WebSocket error');
        ws.onclose = () => {
            setStatus('disconnected', '⚫ Disconnected');
            running = false;
        };
    }

    // ── Frame Send Loop ───────────────────────────────────────────────────
    function startSendLoop() {
        const video  = document.getElementById('localVideo');
        const canvas = document.getElementById('captureCanvas');
        canvas.width  = 640;
        canvas.height = 480;
        const ctx = canvas.getContext('2d');

        function loop() {
            if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;

            const fpsTarget = parseInt(document.getElementById('fps_send').value);
            const interval  = 1000 / fpsTarget;

            ctx.drawImage(video, 0, 0, 640, 480);
            canvas.toBlob((blob) => {
                if (blob && ws.readyState === WebSocket.OPEN) {
                    ws.send(blob);
                }
            }, 'image/jpeg', 0.75);

            sendInterval = setTimeout(loop, interval);
        }
        loop();
    }

    // ── Send Settings to Server ───────────────────────────────────────────
    function sendSettings() {
        if (!ws || ws.readyState !== WebSocket.OPEN) return;

        const classVal = document.getElementById('classFilter').value;
        const settings = {
            type:    'settings',
            conf:    parseFloat(document.getElementById('conf').value),
            iou:     parseFloat(document.getElementById('iou').value),
            classes: classVal === 'all' ? null : classVal.split(',').map(Number)
        };
        ws.send(JSON.stringify(settings));
    }

    // ── Stop Stream ───────────────────────────────────────────────────────
    function stopStream() {
        running = false;
        if (sendInterval) clearTimeout(sendInterval);
        if (ws)     ws.close();
        if (stream) stream.getTracks().forEach(t => t.stop());

        document.getElementById('annotatedFrame').style.display = 'none';
        document.getElementById('placeholder').style.display    = 'flex';
        document.getElementById('placeholder').innerHTML        = 
            '⏹️ Stream stopped — click <strong>&nbsp;Start&nbsp;</strong> to resume';
        setStatus('disconnected', '⚫ Stopped');
    }

    // ── Update Stats from Server ──────────────────────────────────────────
    function updateStats(stats) {
        document.getElementById('statCount').textContent  = stats.object_count ?? '--';
        document.getElementById('statFrames').textContent = stats.frame        ?? '--';

        // Tracked objects list
        const list = document.getElementById('objectList');
        if (stats.track_ids && stats.track_ids.length > 0) {
            list.innerHTML = stats.track_ids.map((id, i) => `
                <div class="obj-row">
                    <span class="obj-id">#${id}</span>
                    <span>${stats.class_names[i] ?? ''}</span>
                    <span class="obj-conf">${stats.confidences[i] ?? ''}</span>
                </div>
            `).join('');
        } else {
            list.innerHTML = '<span style="color:#555">No objects detected</span>';
        }
    }

    // ── Status Helper ─────────────────────────────────────────────────────
    function setStatus(type, text) {
        const el = document.getElementById('statusBadge');
        el.className = `status ${type}`;
        el.textContent = text;
    }
</script>
</body>
</html>
"""

# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/")
async def index():
    return HTMLResponse(HTML)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("✅ Client connected")

    try:
        while True:
            # Receive message — either bytes (frame) or text (settings)
            message = await websocket.receive()

            # ── Settings update from UI sliders ──────────────────────────
            if "text" in message:
                import json
                settings = json.loads(message["text"])
                if settings.get("type") == "settings":
                    tracker.conf    = settings.get("conf",    0.4)
                    tracker.iou     = settings.get("iou",     0.45)
                    tracker.classes = settings.get("classes", None)
                continue

            # ── Video frame (JPEG bytes) ──────────────────────────────────
            if "bytes" in message:
                data  = message["bytes"]
                arr   = np.frombuffer(data, np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

                if frame is None:
                    continue

                # Run YOLO inference
                annotated, stats = tracker.process_frame(frame)

                # Send annotated frame back as JPEG bytes
                _, buffer = cv2.imencode(
                    '.jpg', annotated,
                    [cv2.IMWRITE_JPEG_QUALITY, 80]
                )
                await websocket.send_bytes(buffer.tobytes())

                # Send stats as JSON text
                import json
                await websocket.send_text(json.dumps(stats))

    except WebSocketDisconnect:
        print("🔌 Client disconnected")
    except Exception as e:
        print(f"❌ Error: {e}")


# ── Entry Point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        app,
        host    = "0.0.0.0",
        port    = 8501,
        reload  = False,
        workers = 1       # Single worker — tracker is stateful
    )