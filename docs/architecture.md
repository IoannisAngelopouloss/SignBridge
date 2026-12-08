# Architecture and extension points

## Layering rule

`ui → camera → vision → (core, utils)` and `ui → data → vision`. `vision` and `data` never import Qt. This keeps the CV and dataset code reusable from training scripts and tests.

## Threading model

- **GUI thread**: widgets, recorder, exports.
- **CameraWorker (QThread)**: owns `CameraManager` and `HandTracker` (both created *inside* `run()`), so native resources are used from a single thread.
- Cross-thread traffic is Qt signals carrying immutable objects (`FrameData`) or detached `QImage` copies.
- Back-pressure: `frame_ready` is only emitted after the GUI calls `frame_consumed()`. `result_ready` is emitted for every frame and is tiny, so recording never drops frames.
- Shutdown: `requestInterruption()` + `wait()`; the `finally` block in `run()` closes the tracker and releases the camera.

## Timestamps and frame numbers

`FrameData.timestamp` is wall-clock Unix seconds. MediaPipe VIDEO mode receives a separate strictly increasing millisecond counter (monotonic clock since camera start). `frame_number` restarts at 1 each time the camera starts.

## Extension points by stage

| Stage | Where to extend |
|---|---|
| 2 Dataset collection | New `ui/collection_window.py` + `data/dataset.py`; fill `SessionMetadata.dataset` (`participant_id`, `sign_label`, `video_id`, `consent`); reuse `Recorder` and exporters. Bump `SCHEMA_VERSION` only if existing fields change. |
| 3–4 ML | New `ml/` package consuming exported JSON/CSV or `FrameData` directly; add `scikit-learn`/`torch` as an optional extra. |
| 5 Body & face | Add `PoseData` / `FaceData` to `vision/landmarks.py`, optional fields on `FrameData`, new trackers next to `HandTracker`, extra keys in `frame_to_dict`, extra `modality` values in the CSV, and `"pose"`/`"face"` in `metadata.modalities`. |
| 6 Translation | New `translation/` package operating on label sequences; independent of the camera. |
| 7 Avatar | New `avatar/` package and widget; consumes translated sign sequences. |
| 8 Integration | Audio/STT/TTS and meeting adapters as separate packages talking to the core via signals. |

## Known limitations of Stage 1

- Hand landmarks alone cannot capture non-manual signals (facial expression, head/body movement) that are grammatical in sign languages; Stage 5 addresses this.
- Detection quality depends on lighting, background and occlusion; two hands overlapping can swap or lose tracking.
- Frames are processed one at a time on the CPU; FPS depends on hardware and camera resolution (lower the resolution in Settings if needed).
