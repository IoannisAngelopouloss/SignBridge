# SignBridge

**An offline-first, open-source computer-vision foundation for Greek
Sign Language (GSL) communication.**

SignBridge is an early-stage desktop project exploring how computer
vision and machine learning can support more accessible communication
between Deaf and hearing people. Its long-term vision is two-way
communication in online meetings: speech-to-text and sign-language
output in one direction, and sign recognition with text or speech output
in the other.

> **Current release: v0.1.0 --- Stage 1.** SignBridge currently tracks
> hands through a webcam, or through a shared screen or window, visualises
> their 21 landmarks in real time, records landmark sessions, and collects
> labeled current-pose samples in Train Mode. Track Mode can match live
> hand poses against these examples and show the recognized label in the
> preview. **It does not train a separate model or translate sign language.**

------------------------------------------------------------------------

## Project at a glance

-   **Platform:** Native desktop application
-   **Language:** Python
-   **Interface:** PySide6
-   **Computer vision:** OpenCV and MediaPipe Hand Landmarker
-   **Data:** JSON and CSV landmark exports
-   **Execution:** Local and offline after the hand model is downloaded
-   **Current focus:** Reliable hand tracking and dataset foundations

## Current features

-   Live webcam capture with support for up to two hands.
-   Screen and window capture on Windows, macOS and Linux through Qt
    Multimedia. SignBridge lists displays and open windows in its own
    picker; Linux Wayland uses the desktop portal's sharing dialog.
-   MediaPipe Hand Landmarker detection using the Tasks API in VIDEO
    mode.
-   Visual hand-skeleton overlay with 21 landmarks per detected hand.
-   Live hand-detection status, confidence, FPS and camera-resolution
    indicators.
-   Landmark table showing each point's index, name and normalised `x`,
    `y` and `z` coordinates.
-   Recording of landmark data with timestamps.
-   **Track and Train modes:** switch workspaces without interrupting live
    camera capture or hand tracking.
-   **Train Mode dataset collection:** capture the current one- or two-hand
    pose, assign one of 24 uppercase Greek letters or a custom label, and
    monitor per-label sample counts.
-   Persistent local working dataset, saved after every accepted label.
-   JSON and CSV export for both landmark recordings and labeled training
    datasets.
-   Background camera processing so the interface remains responsive.
-   Camera and tracking settings, including camera index, maximum hands,
    confidence thresholds, resolution and mirrored preview.
-   Local-first processing: raw webcam and screen video is not recorded
    or stored by the application.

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
  Hand tracking          MediaPipe Hand Landmarker   Detects hand landmarks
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
│   ├── hand_tracker.py     # MediaPipe Hand Landmarker integration
│   └── drawing.py          # Hand skeleton visualisation
├── data/
│   ├── schemas.py          # Export schemas and session metadata
│   ├── recorder.py         # In-memory landmark recording
│   ├── exporter.py         # JSON and CSV export
│   ├── training_dataset.py # Labeled pose types and persistent store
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
HandTracker (MediaPipe)
  |
  v
FrameData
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
-   **Privacy-conscious collection:** Video is not saved; landmark
    recording begins only when the user starts a recording.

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
-   Internet access for the initial hand-model download.

### 1. Clone the repository

Replace the placeholder URL with the repository's actual GitHub URL.

``` bash
git clone https://github.com/<your-username>/signbridge.git
cd signbridge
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

### 4. Download the hand model

``` bash
python scripts/setup_model.py
```

The script downloads the MediaPipe Hand Landmarker model to
`assets/models/`. This is the only required internet-dependent setup
step; the application can then run locally.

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

No Python or uv installation is required. The first time you select **Start
camera**, SignBridge downloads the MediaPipe hand model to your user data
folder. After that it can run offline. Recordings are exported outside the
application bundle.

## Running tests

Run the automated test suite from the repository root:

``` bash
python -m pytest -v
```

**Previously reported baseline:** 32 tests passed in 1.85 seconds on
Python 3.12.10 before the Train Mode dataset-collection changes.

  Test area                     Passed
  --------------------------- --------
  Camera                             3
  Constants & configuration         11
  Data                               5
  UI                                 3
  UI workspace                       5
  Vision                             5
  **Total**                     **32**

The real-model blank-frame test is skipped until the model has been
downloaded. Test results can vary as the codebase changes; run the suite
locally to verify the current checkout. The Train Mode tests are part of
the current checkout and are included in that local verification step.

## Using the application

1.  Launch SignBridge and choose **Track** or **Train** in the top bar.
    Switching modes does not stop an active camera source.
2.  Choose **Camera** or **Screen**, then select **Start camera** or
    **Start screen capture**. The same button stops capture.
3.  With screen capture, choose a display or an open window in the Share
    dialog. Linux Wayland opens the system sharing dialog instead. On
    macOS, allow Screen Recording when prompted.
4.  Position one or both hands in the camera view, or in the shared screen
    content.
5.  Inspect the live skeleton overlay, confidence indicators and
    landmark table.
6.  In **Track Mode**, select **Start recording** to record a landmark
    session. The same button stops recording.
7.  In **Train Mode**, select **Capture current pose**, then choose a
    Greek letter or enter a custom label. Cancelling the label dialog
    discards the capture.
8.  Export the Track session or the labeled Train dataset as JSON or CSV.
9.  Switch to **Track Mode** to match live poses against the saved Train
    dataset. To use a different dataset, select **Import training data**
    and open a Train JSON export. The detected label appears on the camera
    or screen preview and disappears when no pose matches. Importing uses
    the file for the current session without changing the saved Train dataset.

The application releases the webcam and stops screen capture when capture is
stopped or the window closes. If there is unexported recording data, the
application asks before quitting.

## Landmark data and exports

SignBridge exports landmark recordings and labeled training datasets in
JSON and CSV formats.

-   **Track JSON** preserves session metadata, frame timestamps, frame
    numbers, hand labels, confidence values and landmark coordinates. It
    also preserves frames in which no hands were detected.
-   **Track CSV** uses a long format with one row per landmark, making it
    convenient for data analysis and future machine-learning pipelines.
-   **Train JSON** preserves the canonical labeled dataset, including its
    schema version, anonymous participant identifier, total and per-label
    counts, timestamps, source, handedness, confidence and all landmarks.
-   **Train CSV** contains one row per landmark and repeats the sample ID
    and label on every row.

Train Mode stores only the current one- or two-hand landmarks. It never
stores raw images or video, and does not train a separate recognition model.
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

SignBridge is designed to process camera and screen frames locally. It
does not record or store raw video. Track Mode records landmark sessions
only after the user starts recording. Train Mode stores a current landmark
pose only after the user confirms a non-empty label, and persists that
labeled sample locally. Exported datasets remain sensitive even though no
raw video is included.

Current limitations include:

-   **Static pose matching only:** recognition compares individual frames
    with saved examples. It does not recognize signs that depend on motion.
    Save several examples per letter to cover natural variations.
    Older training exports lack the capture aspect ratio and may match
    less reliably on sources with a different aspect ratio.
-   **No translation yet:** the current release does not translate GSL
    into Greek sentences.
-   **Hands only:** hand landmarks cannot represent all grammatical
    information in sign languages, including facial expressions and body
    or head movement.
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

The roadmap below describes planned work, not features available in the
current release.

  -----------------------------------------------------------------------
  Stage                   Goal                    Status
  ----------------------- ----------------------- -----------------------
  1                       Desktop UI, webcam      **Current release**
                          tracking and screen
                          capture, 21 hand
                          landmarks, live
                          coordinates and export

  2                       Dataset collection,     In progress
                          sign labels,            
                          participant management, 
                          consent and provenance  

  3                       Initial                 Planned
                          machine-learning models 
                          for a small set of GSL  
                          signs                   

  4                       Dynamic sign            Planned
                          recognition using       
                          temporal models         

  5                       Full-body, pose and     Planned
                          facial features         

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
