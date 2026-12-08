# SignBridge

**An open-source, offline-first computer-vision foundation for two-way Greek Sign Language (GSL / Ελληνική Νοηματική Γλώσσα) communication.**

SignBridge's long-term goal is to help deaf people take part in online meetings: speech → subtitles → sign avatar in one direction, and webcam signing → text/speech in the other, while respecting the *grammar* of sign language rather than mapping words to gestures.

> **Status: v0.1.0 — Stage 1 only.** This release is a native desktop tool that tracks both hands from your webcam, shows the 21 landmarks per hand live, and records landmark data for future machine-learning training. **It does not recognise signs yet.** See the [roadmap](#roadmap).

## Features (Stage 1)

- Native desktop app (PySide6) — no browser, no cloud; everything runs locally.
- Live webcam feed with MediaPipe **Hand Landmarker** (Tasks API): up to two hands, 21 landmarks each, skeleton overlay, Left = cyan / Right = amber.
- Live panels: hands detected, per-hand confidence, FPS, camera resolution, and a table of all 21 landmarks (index, name, x, y, z).
- Landmark recording with timestamps → **JSON** and **CSV** export. Raw video is never recorded or stored.
- Camera work runs in a background thread; the GUI never freezes. The webcam is released on Stop and on exit.
- Settings: camera index, max hands, detection/presence/tracking confidence, resolution, mirror preview.

## Requirements

- **Python 3.10 – 3.12** (3.11 recommended). Developed and tested on 3.12.
- A webcam, and about 100 MB of disk space for dependencies plus the model.
- macOS (Intel / Apple Silicon), Windows 10+, or Linux (X11/Wayland with a working Qt platform plugin).

## Installation

```bash
git clone https://github.com/<your-username>/signbridge.git
cd signbridge
```

### 1. Create and activate a virtual environment

| OS | Create | Activate |
|---|---|---|
| macOS / Linux | `python3 -m venv .venv` | `source .venv/bin/activate` |
| Windows (PowerShell) | `py -3.11 -m venv .venv` | `.venv\Scripts\Activate.ps1` |
| Windows (cmd) | `py -3.11 -m venv .venv` | `.venv\Scripts\activate.bat` |

Your prompt should now start with `(.venv)`. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### 2. Install SignBridge

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

### 3. Download the hand model (the only step that needs internet)

```bash
python scripts/setup_model.py
```

This saves Google's official `hand_landmarker.task` (float16) to `assets/models/`. Afterwards SignBridge works fully offline. Behind a proxy or offline machine? Download the file manually from the URL printed by the script and place it at `assets/models/hand_landmarker.task`, or point `SIGNBRIDGE_MODEL_PATH` at it.

### 4. Run

```bash
signbridge            # installed entry point
# or
python -m signbridge
```

### 5. Run the tests

```bash
pytest
```

One test (`test_real_model_runs_on_blank_frame`) is skipped until the model has been downloaded.

## Using the app

1. Click **Start Camera**. The top bar shows camera and detection status.
2. Hold one or both hands in view. You'll see skeletons, the live coordinate table (Left / Right tabs), confidence and FPS.
3. Click **Start Recording** to capture landmarks (frames without hands are recorded as empty frames by default, so timing gaps are preserved). **Stop Recording** ends it.
4. **Export JSON** / **Export CSV** write the last recording; the file dialog defaults to `datasets/exports/`.
5. **Stop Camera** or closing the window releases the webcam. If you have unexported data, the app asks before quitting.

A recording stops automatically at 18,000 frames (~10 minutes at 30 FPS) to protect memory; this is configurable in `AppConfig.max_recording_frames`.

### Mirror view and left/right hands

The preview is mirrored by default, like a selfie camera. MediaPipe is always fed the **unmirrored** camera image, for which it reports the *subject's own* left and right hand (per the [official docs](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python); mirrored input would swap the labels). Therefore:

- "Left" always means **your** left hand.
- Exported coordinates are in the **unmirrored camera image**, normalised to `[0, 1]`. Only the on-screen preview is flipped (drawing handles this).

## Camera permission troubleshooting

**macOS**
- The first launch should trigger a camera prompt for the app you started it from (Terminal, iTerm, VS Code, PyCharm…). If you clicked *Don't Allow*, go to **System Settings → Privacy & Security → Camera**, enable that app, and **fully quit and restart** it.
- If no prompt ever appears: `tccutil reset Camera` in Terminal, then try again.
- Camera shows black / "delivered no frames": another app (Zoom, FaceTime, a browser tab) may be using it. Close it.
- Multiple cameras (including iPhone Continuity Camera): change **Camera index** in *Settings*.

**Windows**
- **Settings → Privacy & security → Camera**: turn on *Camera access* and *Let desktop apps access your camera*.
- Close other apps that hold the camera (Teams, Zoom, Camera app).

**Linux**
- Check `ls /dev/video*`. Add yourself to the `video` group: `sudo usermod -aG video $USER`, then log out/in.
- If the app fails with *"could not load the Qt platform plugin xcb"*: `sudo apt install libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0` (Debian/Ubuntu names).

**All platforms:** a "camera disconnected" message appears if the device stops delivering frames (e.g. unplugged). Press **Start Camera** again after reconnecting.

## Exported data formats

Format version: `schema_version = "1.0"`. Coordinates are rounded to 6 decimals. `z` is depth relative to the wrist (smaller = closer to the camera).

### JSON (lossless; includes empty frames and metadata)

```jsonc
{
  "schema_version": "1.0",
  "metadata": {
    "session_id": "3f2c…",
    "created_at": "2026-12-08T10:15:00+00:00",
    "app": "SignBridge", "app_version": "0.1.0",
    "schema_version": "1.0",
    "modalities": ["hands"],
    "source": { "camera_index": 0, "resolution": "1280 × 720", "display_mirrored": true, "...": "..." },
    "dataset": { "participant_id": null, "sign_label": null, "video_id": null, "consent": null, "notes": null },
    "frame_count": 412
  },
  "frames": [
    {
      "timestamp": 1730000004.166667,
      "frame_number": 125,
      "hands": [
        {
          "handedness": "Left",
          "confidence": 0.98,
          "landmarks": [
            { "index": 0, "name": "WRIST",     "x": 0.2,  "y": 0.3,  "z": -0.0 },
            { "index": 1, "name": "THUMB_CMC", "x": 0.22, "y": 0.31, "z": -0.001 }
            // … all 21 landmarks are present in the real file
          ]
        }
      ]
    }
  ]
}
```

A frame without hands has `"hands": []`. `timestamp` is Unix time in seconds; `frame_number` counts from 1 since the camera started.

### CSV (long format: one row per landmark)

```csv
timestamp,frame_number,modality,hand_index,handedness,confidence,landmark_index,landmark_name,x,y,z
1730000004.166667,125,hand,0,Left,0.98,0,WRIST,0.2,0.3,-0.0
1730000004.166667,125,hand,0,Left,0.98,1,THUMB_CMC,0.22,0.31,-0.001
...
1730000004.166667,125,hand,1,Right,0.91,0,WRIST,0.3,0.3,-0.0
```

Frames with no hands produce no CSV rows; use the JSON export when you need them. The `modality` column exists so body/face rows can be added later without breaking readers.

## Architecture

```
src/signbridge/
├── main.py                 Entry point (QApplication, theme, logging)
├── core/                   config.py (validated settings), constants.py (landmark names, edges, palette)
├── camera/
│   ├── camera_manager.py   cv2.VideoCapture wrapper: open/read/release, permission-aware errors
│   └── camera_worker.py    QThread: capture → detect → draw → Qt signals
├── vision/
│   ├── landmarks.py        Immutable Landmark / HandData / FrameData (Qt-free contract between layers)
│   ├── hand_tracker.py     MediaPipe Hand Landmarker (Tasks API, VIDEO mode)
│   └── drawing.py          OpenCV skeleton overlay
├── data/
│   ├── schemas.py          JSON/CSV format, session metadata, serialisation
│   ├── recorder.py         In-memory landmark recorder (no Qt)
│   └── exporter.py         Streaming, atomic JSON/CSV writers
├── ui/                     main_window, camera_widget, status_panel, landmark_panel,
│                           recording_panel, settings_dialog, styles (navy theme)
└── utils/logger.py
```

**Data flow**

```
Webcam → CameraManager → [worker thread] HandTracker → FrameData ──result_ready (every frame)──▶ Recorder / panels
                                         └─ draw_hands → QImage ──frame_ready (throttled)────▶ CameraWidget
```

Key decisions: only small immutable `FrameData` objects cross threads; images are throttled so a slow GUI drops *display* frames but never *recorded* frames; tables are built once and only changed cells are updated; `vision/` and `data/` have no Qt dependency so Stage 3+ training code can reuse them. See [`docs/architecture.md`](docs/architecture.md) for extension points per roadmap stage.

## Privacy

SignBridge never records or stores video. Only landmark coordinates are recorded, and only after you press **Start Recording**; files are written only when you export. Everything in `datasets/` (except `.gitkeep`) is git-ignored so recordings are not committed by accident. Landmark data of a person can still be personal data — follow consent rules when you collect data from others (Stage 2 will add consent and provenance tracking; use anonymous participant IDs only).

## Roadmap

| Stage | Goal | Status |
|---|---|---|
| 1 | Desktop UI, webcam, 21 landmarks per hand, live coordinates, export | **this release** |
| 2 | Dataset collection tool: labels, multiple signers, consent & provenance | planned |
| 3 | First ML models (Random Forest, MLP) on ~10 GSL signs | planned |
| 4 | Dynamic recognition (LSTM / GRU / Transformer) | planned |
| 5 | Full-body: hands + pose + face (Holistic or separate Tasks) | planned |
| 6 | GSL translation to Greek sentences | planned |
| 7 | Sign-language avatar (validated with GSL experts) | planned |
| 8 | Full integration: subtitles, speech, meetings | planned |

Realistic note: Stages 6–7 need linguistic input from Deaf GSL signers and interpreters, not just code.

## Packaging (future)

PyInstaller is listed as an optional extra (`pip install -e ".[packaging]"`); a build recipe is not part of v0.1.0.

## Credits & license

Built on [MediaPipe](https://ai.google.dev/edge/mediapipe), [OpenCV](https://opencv.org/), [PySide6 / Qt](https://doc.qt.io/qtforpython-6/) and NumPy. Released under the MIT License (see `LICENSE`).
