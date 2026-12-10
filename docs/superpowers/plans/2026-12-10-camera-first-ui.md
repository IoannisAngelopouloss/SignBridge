# SignBridge Camera-First UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give SignBridge a black-and-blue desktop workspace centered on the hand-tracking preview without changing capture or export behavior.

**Architecture:** Keep `MainWindow` and the existing Qt panels. Centralize visual tokens in `styles.py`, draw the idle visual in `CameraWidget`, and leave the capture and recording pipeline untouched.

**Tech Stack:** Python 3.10–3.12, PySide6 Qt Widgets, QPainter, Qt style sheets, pytest.

**Spec:** [Camera-first UI design](../specs/2026-12-10-camera-first-ui-design.md)

## Global Constraints

- No new runtime dependencies. Keep the existing PySide6 workspace and its adjustable splitter.
- Preserve camera, tracking, recording, JSON/CSV export, settings, and privacy behavior. Keep the inspector order: detection, recording, landmarks.
- Use near-black surfaces and one blue accent for actionable or selected UI. Use semantic color sparingly and never as the only status cue.
- Use sentence case, visible keyboard focus, a 4 px spacing grid, and consistent control heights. Keep the preview and inspector usable at the current 900 × 600 minimum window size.
- Show a schematic only when the camera is off; starting, live, and no-hands states must remain distinct. Do not imply sign recognition or translation.

## Review Focus

- At 900 × 600, the camera controls and coordinate columns fit horizontally; below-fold inspector content remains scrollable.
- When the camera is off, recording remains disabled and the preview shows the schematic instead of a pretend feed.
- Stopping the camera clears the last frame and leaves the idle state intact.
- A user tabbing through controls can see which control has focus, including in settings.
- Landmark coordinate precision and the JSON/CSV action wiring do not change.

### Task 1: Refine the native workspace

**Files:** Modify `src/signbridge/ui/styles.py`, `main_window.py`, `status_panel.py`, `recording_panel.py`, `landmark_panel.py`, and `settings_dialog.py` in the same directory. Add `tests/test_ui_workspace.py`.

**Interfaces:** Keep upstream-facing constructor and signal signatures. Keep `styles.STYLESHEET: str` and preserve theme color imports used by `CameraWidget`.

- [ ] Add an offscreen Qt test that creates `MainWindow(AppConfig())` at 900 × 600 and asserts `window.start_btn.text() == "Start camera"`, `window.start_btn.isEnabled()`, `not window.recording_panel.start_btn.isEnabled()`, and no horizontal overflow in either landmark table. Check export and settings actions stay present.
- [ ] Run `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_ui_workspace.py -q` and confirm the new label assertion fails on the original UI.
- [ ] Apply unslop passes for spacing, color, icons, copy, type, layout, and details: neutral surfaces, blue primary/selection, quiet status text, consistent button heights, explicit panel spacing, compact right-aligned readouts, and visible keyboard focus. Keep the inspector order and original signals.
- [ ] Run the offscreen test again. Render the minimum-size window and settings dialog to verify focus and check for clipped text, inputs, and coordinate columns.

### Task 2: Make the preview the focal point

**Files:** Modify `src/signbridge/ui/camera_widget.py`; extend `tests/test_ui_workspace.py`.

**Interfaces:** Preserve `CameraWidget.set_camera_active(active: bool)`, `set_hands_detected(detected: bool)`, and `set_frame(image: QImage)`.

- [ ] Extend the offscreen test with a `CameraWidget` grab sequence for off, starting, live without hands, live with hands, and stopped. Use a solid fixture image to assert that a live frame fills the center, the hands flag changes only the no-hands treatment, and the stopped capture matches the initial capture.
- [ ] Add an assertion that the idle schematic uses 21 points and run the test to confirm it fails before the schematic is added.
- [ ] Apply the visuals and motion passes: draw a static schematic with the existing hand-landmark topology, show it only in the camera-off state, preserve live aspect ratio and tracking overlay, and keep the no-hands treatment readable. Add no loops or decorative animation.
- [ ] Run `QT_QPA_PLATFORM=offscreen python -m pytest` and `git diff --check`. Compare rendered desktop and minimum-size views against the audit; verify the settings and landmark inspector are legible. Report live webcam validation separately if no camera is available.
