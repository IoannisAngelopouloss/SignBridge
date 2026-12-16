# SignBridge

**An offline-first, open-source computer-vision foundation for Greek
Sign Language (GSL) communication.**

SignBridge is an early-stage desktop project exploring how computer
vision and machine learning can support more accessible communication
between Deaf and hearing people. Its long-term vision is two-way
communication in online meetings: speech-to-text and sign-language
output in one direction, and sign recognition with text or speech output
in the other.

> SignBridge tracks hands, one body, and faces through a webcam or a shared
> screen or window. It overlays landmarks in real time and records labeled
> signing sequences and static poses in one Train dataset. Track Mode can
> import the dataset ZIP and match both static hand poses and practiced signing
> sequences in the preview. Train Mode can also fit a local model for still
> hand poses.

------------------------------------------------------------------------

## Project at a glance

-   **Platform:** Native desktop application
-   **Language:** Python
-   **Interface:** PySide6
-   **Computer vision:** OpenCV and MediaPipe Tasks
-   **Data:** JSON and CSV landmark exports; ZIP datasets with JSON Lines
-   **Execution:** Local and offline after the model files are installed
-   **Current focus:** Hand, body and face tracking and dataset collection

## Current features

-   Live webcam capture with support for up to two hands.
-   Screen and window capture on Windows, macOS and Linux through Qt
    Multimedia. SignBridge lists displays and open windows in its own
    picker; Linux Wayland uses the desktop portal's sharing dialog.
-   MediaPipe Tasks VIDEO tracking: 21 landmarks per hand, 33 body
    landmarks, and 478 landmarks per face. The face model also provides
    expression scores and a transform matrix when available.
-   Preview overlays show hand and body skeletons and facial contours.
-   The inspector shows detection status, named coordinates, hand scores,
    and per-point body visibility and presence. Select a face and page to view
    coordinates, or select a blendshape to see its score.
-   Recording of synchronized landmark data with wall and monotonic capture timestamps
    in signing sequences.
-   **Track and Train modes:** switch workspaces without interrupting live
    capture or tracking.
-   **Train Mode dataset collection:** capture the current one- or two-hand
    pose with any body and face data from the same frame. Assign one of
    24 uppercase Greek letters or a custom label and monitor per-label counts.
-   **Signing sequences:** capture labeled motion with configurable sampling,
    handle missed detections and pauses, and derive hand, body and facial
    features. Inspect, validate, or delete saved sequences.
-   One Train dataset table for poses and signing sequences, with full ZIP
    export and import in Track Mode.
-   Local still-pose model training from the working dataset or a Train export.
    Track can switch between the saved model and matching examples.
-   JSON and CSV export for landmark recordings and pose-only training datasets.
-   Background camera processing so the interface remains responsive.
-   Camera and tracking settings, including camera index, maximum hands and faces,
    confidence thresholds, resolution and mirrored preview.
-   Local processing. Signing sequences can optionally retain unmirrored JPEG
    frames. Images are off by default, and exports omit them unless requested.

## Screenshots

Screenshots will be added here as the application interface is prepared
for public release.

Suggested captures: 1. Main window with the live webcam feed and hand
skeleton. 2. Landmark panel showing the 21 points for a detected hand.
3. Recording and export workflow.

## Technology stack

  Component              Technology                  Purpose
  ---------------------- --------------------------- ------------------------------------
  Desktop UI             PySide6                     Native application interface
  Landmark tracking      MediaPipe Tasks             Detects hands, body and face
  Camera and drawing     OpenCV                      Webcam frames and skeleton overlay
  Screen capture         Qt Multimedia               Display and window frames, with an
                                                     in-app picker (system portal on
                                                     Wayland)
  Numerical operations   NumPy                       Image and landmark operations
  Data export            Python JSON / CSV           Stores recorded landmark data
  Testing                pytest                      Automated test suite

## Architecture

The codebase is organised into layers so that computer-vision and data
components can be reused by future training tools without depending on
the desktop UI.

``` text
src/signbridge/
├── main.py                 # Application entry point
├── core/                   # Configuration and shared constants
├── camera/
│   ├── camera_manager.py   # Camera lifecycle and frame capture
│   ├── screen_capture.py   # Display and window capture via Qt Multimedia
│   └── camera_worker.py    # Background processing thread
├── vision/
│   ├── landmarks.py        # Immutable landmark and frame data models
│   ├── hand_tracker.py     # Hand Landmarker
│   ├── pose_tracker.py     # Pose Landmarker
│   ├── face_tracker.py     # Face Landmarker
│   ├── pipeline.py         # Runs all detectors on one image and capture timestamp
│   ├── video_tracker.py    # Shared MediaPipe image and timestamp handling
│   └── drawing.py          # Preview overlays
├── data/
│   ├── schemas.py          # Export schemas and session metadata
│   ├── recorder.py         # In-memory landmark recording
│   ├── exporter.py         # JSON and CSV export
│   ├── training_dataset.py # Labeled pose types and persistent store
│   ├── sequence.py         # Signing sequence and raw frame schema
│   ├── sequence_recorder.py # Bounded sampled capture and optional JPEG frames
│   ├── sequence_store.py   # Persistent sequence storage, validation and ZIP export
│   ├── preprocessing.py    # Motion and normalized feature extraction
│   └── training_exporter.py # Training dataset JSON and CSV export
├── ui/                     # Main window, panels, settings and styles
└── utils/
    └── logger.py           # Logging utilities
```

### Data flow

``` text
Webcam or screen
  |
  v
CameraManager or ScreenCapture / QtScreenCapture
  |
  v
CameraWorker (background thread)
  |
  v
TrackingPipeline (MediaPipe hand, body and face)
  |
  v
FrameData  --> Sequence recorder --> Local samples --> ZIP + features
  |------------------------------|
  v                              v
Recorder / UI panels        Skeleton drawing
                                 |
                                 v
                            Camera preview
```

### Design principles

-   **Separation of concerns:** UI, camera, vision and data
    responsibilities are kept separate.
-   **Thread safety:** Camera and tracking resources are owned by the
    worker thread. Immutable frame data and detached image copies cross
    thread boundaries through Qt signals.
-   **Reusable foundations:** The `vision/` and `data/` layers do not
    depend on Qt.
-   **Responsive interface:** Preview updates can be throttled without
    intentionally dropping recorded frame results.
-   **Privacy-conscious collection:** Recording begins on request. Optional
    sequence images are captured without overlays or audio.

For more detail, see [`docs/architecture.md`](docs/architecture.md).

## Installation

### Requirements

-   Python **3.10--3.12** (Python 3.12 is the tested version for this
    release).
-   A working webcam for camera input.
-   macOS, Windows 10+, or Linux with a supported Qt environment.
-   Screen and window capture requires Windows 10 version 1809 or later,
    macOS with Screen Recording permission, or Linux with a supported Qt
    Multimedia backend. Linux Wayland also requires `xdg-desktop-portal`
    and PipeWire.
-   Internet access for the initial model downloads.

### 1. Clone the repository

``` bash
git clone --branch dev https://github.com/SignBridge-org/SignBridge.git
cd SignBridge
```

### 2. Create and activate a virtual environment

**macOS / Linux**

``` bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

``` powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install the project

``` bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

The sequence pipeline uses the existing MediaPipe Tasks, OpenCV, NumPy and
PySide6 dependencies; JSON Lines and ZIP use the Python standard library.

### 4. Download the tracking models

``` bash
python scripts/setup_model.py
```

The script downloads and verifies these official MediaPipe Tasks bundles.
Once installed, tracking runs offline.

| Tracker | Default path | Optional path override |
| --- | --- | --- |
| Hand | `assets/models/hand_landmarker.task` | `SIGNBRIDGE_MODEL_PATH` |
| Body | `assets/models/pose_landmarker_lite.task` | `SIGNBRIDGE_POSE_MODEL_PATH` |
| Face | `assets/models/face_landmarker.task` | `SIGNBRIDGE_FACE_MODEL_PATH` |

For a single model, use `python scripts/setup_model.py --model hand` (or
`pose` or `face`). Use `--force` to replace an installed model. With just the
hand model installed, hand tracking remains available and the inspector marks
the missing models. Downloaded models are excluded from Git.

### 5. Launch SignBridge

``` bash
signbridge
```

Alternatively:

``` bash
python -m signbridge
```

## Prebuilt downloads

Each successful push to `main` creates a separate prerelease under GitHub
**Releases**. Download and extract the archive that matches your system:

- **Windows x64:** open `SignBridge.exe` and keep its supporting files in place.
- **Linux x64:** run `./SignBridge` from the extracted directory. The build
  targets Ubuntu 22.04; other distributions may need additional system
  libraries. On Debian/Ubuntu, a `libpulse.so.0`, `libva-drm.so.2` or
  `libva.so.2` error means the media and VA-API runtimes are missing: install
  `libpulse0`, `libva2` and `libva-drm2`.
- **macOS Apple Silicon:** open `SignBridge.app` and allow camera and screen
  recording access when prompted. Screen and window capture need **Screen
  Recording** permission: grant it in System Settings → Privacy & Security →
  Screen Recording and restart SignBridge, otherwise no windows are listed and
  capturing a display fails. The app is not notarized, so Gatekeeper may block
  it.

No Python or uv installation is required. New releases bundle all three
models and can start offline. Recordings are exported outside the application
bundle.

## Running tests

From the repository root, run `python -m pytest -v`. The tests use mocked
detections and synthetic frames for camera and UI coverage. With the models
installed, also run `python -m signbridge --smoke-test` to start the UI and run
all three real detectors on a blank frame without opening a camera.

## Using the application

1.  Launch SignBridge and choose **Track** or **Train** in the top bar.
    Switching modes does not stop an active camera source.
2.  Choose **Camera** or **Screen**, then select **Start camera** or
    **Start screen capture**. The same button stops capture.
3.  With screen capture, choose a display or an open window in the Share
    dialog. Linux Wayland opens the system sharing dialog instead. On
    macOS, allow Screen Recording when prompted.
4.  Position the signer in frame, or select shared content with the signer visible.
5.  Inspect the live overlay and the **Left Hand**, **Right Hand**, **Body**,
    and **Face** tabs. Settings lets you adjust the body and face detection
    thresholds and track up to four faces. The default is one face. To hide
    the overlay during capture, turn off **Show landmarks on the preview**.
    Detection and recording keep running. Try **Stabilize hand overlay** if
    points jitter while your hand is still. See the [hand tracking benchmark](docs/hand-tracking-benchmark.md)
    to compare sources and detection settings.
6.  In **Track Mode**, select **Start recording** to record a landmark
    session. The same button stops recording.
7.  In **Train Mode**, select **Capture current pose**, then choose a
    Greek letter or enter a custom label. Cancelling the label dialog
    discards the capture.
8.  Export a Track recording as JSON or CSV. In Train, select
    **Export dataset ZIP** to export the entire dataset. JSON and CSV are
    also available when the Train dataset contains only poses.
9.  Switch to **Track Mode** to match live poses against the saved Train
    dataset. To use a different dataset, select **Import training data**
    and open a Train ZIP or pose JSON export. Track shows how many poses
    and sequences it loaded. Live matching uses the pose and motion examples
    and shows the detected label in the preview. The import lasts for the
    current session and leaves the saved Train dataset unchanged.

To try a trained still-pose model, select **Train → Train recognition
model…** and choose the current dataset or a Train JSON or ZIP export.
Capture each pose at least five times, with at least two eligible labels
using the same number of hands. Make each capture a fresh performance and
vary the angle or distance a little. The app lists which labels it trained
on and which need more examples.

After training, Track uses **Trained model** for still poses. Switch to
**Match examples** at any time. New app sessions start in **Match examples**;
select **Trained model** to use the saved model again. The model stays on
the device under the SignBridge user data directory at
`models/static_pose.json`. Training replaces that file when it succeeds.
Model selection does not change how Track matches moving signs. See the
[still-pose benchmark](docs/pose-recognition-benchmark.md) to compare the
two recognizers on clips they haven't seen.

To collect motion in **Train Mode**, open **Signing sequences…** while
capture is live. Enter a sign label, choose how often to keep frames and when
to break motion across pauses, then select **Start sequence**. Perform one sign
and select **Stop and save**. Each recording counts as one sequence under
its label in the Train dataset table. Repeat the sign with capture still
running to see **Sequence: [label]** in the preview when it matches.
The dialog offers **Inspect**,
**Validate**, and **Delete…**, and can be reopened without a camera.
See the [sequence format and
feature reference](docs/signing-sequences.md) for export and preprocessing details.

The application releases the webcam and stops screen capture when capture is
stopped or the window closes. If there is unexported recording data, the
application asks before quitting.

## Landmark data and exports

Train dataset ZIPs contain the static pose data and the original landmarks,
quality summaries, and derived motion features for all signing sequences.
If you saved JPEGs, you can choose to include them in the ZIP.

-   **Track JSON** preserves session metadata and timestamps, including
    frames without detections. Frames can also contain body landmarks, optional
    world coordinates, and face landmarks, blendshapes and transforms.
-   **Train JSON** preserves labeled samples and their metadata. Train Mode
    still requires at least one hand and stores any body and face data from
    the same frame. Existing version 1.0 datasets can still be imported.
-   **CSV** keeps the original headers for hand-only exports. When other
    modalities are present, columns are appended and rows identify pose,
    world pose, face, blendshape or transform values. JSON with body or face
    data uses schema version 1.1.

See the [export field reference](docs/architecture.md#data-formats) for details.
The working dataset is saved locally after every accepted label at:

``` text
<user data directory>/datasets/gsl_alphabet/dataset.json
```

On Windows and macOS, `<user data directory>` is the per-user SignBridge
application-data directory. On Linux, it follows `XDG_DATA_HOME` and
defaults to `~/.local/share/SignBridge`. The working dataset is outside the
repository. **Clear dataset** asks for confirmation before removing its
persisted samples.

Coordinates are normalised to the source image. The camera preview is
mirrored by default, but MediaPipe receives the unmirrored image so that
left/right labels remain consistent with the subject's own hands. Screen
capture is never mirrored.

Landmark coordinates can still be personal data. Obtain informed consent
before collecting data from other people, use appropriate access
controls, and avoid publishing identifiable recordings or datasets
without permission.

## Privacy and limitations

SignBridge processes camera and screen frames locally. Track mode and static
pose collection store only landmarks. When enabled for a signing sequence,
unmirrored source frames are stored locally as JPEGs at the selected sampling
rate. No audio is recorded. An export includes those images only if explicitly
selected. Exported landmarks and images can both contain personal data.

Current limitations include:

-   **Example-based recognition:** Track compares single frames with saved
    static poses. Train and Track can also match hand motion over time
    against saved signing sequences. Record several examples per label to
    cover natural variations.
    Older training exports lack the capture aspect ratio and may match
    less reliably on sources with a different aspect ratio.
-   **No translation yet:** the current release does not translate GSL
    into Greek sentences.
-   **Hands-only matching:** the application captures body and face signals.
    Live pose and motion matching both use hand landmarks.
-   **Single signer for motion features:** all detected faces are preserved in
    the raw landmarks, but facial motion features are computed only when
    exactly one face is visible. Blendshapes describe model coefficients and
    do not establish facial expression semantics or grammatical meaning.
-   **Detection scores:** MediaPipe Tasks does not expose a frame-level body
    or face detection score. The thresholds in Settings control detection;
    body visibility and presence are reported per landmark when available.
-   **Environment sensitivity:** lighting, occlusion and overlapping
    hands can affect tracking.
-   **Hardware dependence:** processing speed depends on the computer
    and camera settings.
-   **Screen capture updates:** the captured content produces frames only
    when it changes, so a still window updates less often than a camera.
-   **Platform differences:** Wayland uses the system sharing dialog. On
    X11, only the visible part of a window is captured, and minimized
    window behaviour depends on the window manager.

Sign languages have their own grammar and structure. A useful GSL system
cannot be built by simply mapping individual Greek words to hand
gestures. Future recognition and translation work must be developed and
validated with Deaf GSL signers and qualified language experts.

## Roadmap

The roadmap shows what is available today and what is planned.

  -----------------------------------------------------------------------
  Stage                   Goal                    Status
  ----------------------- ----------------------- -----------------------
  1                       Desktop UI, webcam      **Current release**
                          tracking and screen
                          capture, 21 hand
                          landmarks, live
                          coordinates and export

  2                       Labeled signing         Capture and export available;
                          sequences and motion    participant management planned
                          features

  3                       Initial                 Still-pose training available;
                          machine-learning models 
                          for a small set of GSL  
                          signs                   validation across signers planned

  4                       Dynamic sign            Planned
                          recognition using       
                          temporal models         

  5                       Use body and facial     Planned
                          cues in recognition

  6                       GSL-aware translation   Planned
                          into Greek sentences    

  7                       Sign-language avatar    Planned

  8                       Meeting integration,    Planned
                          subtitles, speech and   
                          sign output             
  -----------------------------------------------------------------------

Progress through these stages will depend on high-quality data, careful
evaluation and collaboration with the Deaf community and GSL experts.

## Contributing

Contributions, issue reports and constructive feedback are welcome.

Before opening a pull request:

1.  Check existing issues and discussions to avoid duplicating work.

2.  Create a focused branch for your change.

3.  Keep the existing separation between UI, camera, vision and data
    layers.

4.  Add or update tests for changed behaviour.

5.  Run the test suite:

    ``` bash
    python -m pytest -v
    ```

6.  Describe the change, how it was tested and any known limitations in
    your pull request.

Please do not commit webcam recordings, personal landmark datasets or
other private participant data. Follow the consent and privacy
requirements that apply to any data you collect.

## License

SignBridge is released under the **MIT License**. See the
[`LICENSE`](LICENSE) file for details.

## Acknowledgements

SignBridge builds on the work of:

-   [MediaPipe](https://ai.google.dev/edge/mediapipe)
-   [OpenCV](https://opencv.org/)
-   [PySide6 / Qt for Python](https://doc.qt.io/qtforpython-6/)
-   [NumPy](https://numpy.org/)

------------------------------------------------------------------------

**SignBridge is a work in progress.** The goal is not only to detect
hand movement, but to help build a technically responsible foundation
for accessible communication in Greek Sign Language.
