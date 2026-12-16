# Landmark architecture

The camera worker owns the source, MediaPipe detectors and a
`TrackingPipeline` for one capture session. The pipeline converts each
unmirrored BGR frame to one MediaPipe RGB image and sends it to all detectors
with the same strictly increasing monotonic timestamp in milliseconds.
`FrameData` carries a capture ID, frame number, that timestamp, and the Unix
timestamp measured before inference. Preview backpressure drops image updates
while every processed result remains available to both recorders. The worker
releases the source and all initialized detectors when capture ends, including
when a later detector fails to initialize.

- `HandTracker` keeps the existing 21-point hand representation and sorts
  results left first. Hand confidence is the handedness classification score.
- `PoseTracker` tracks one body. It returns 33 named points and, when available,
  33 points in world coordinates (meters, hip midpoint origin). Visibility and
  presence are optional per-point values for both sets.
- `FaceTracker` returns 478 indexed points per face, optional named expression
  scores (52 with the bundled model), and an optional 4×4 canonical-face
  transformation. Face indices follow detector result order within a frame and
  do not identify people across frames. MediaPipe smooths faces only when the
  configured maximum is one.
- MediaPipe's Tasks results do not expose an overall pose or face detection
  score. The minimum detection thresholds in Settings affect which detections
  are accepted. They are separate from visibility, presence, and blendshape scores.

The renderer uses green body joints, pink facial contours (eyes, brows, lips,
oval and irises), and the existing cyan and amber hands. It filters pose joints
with low visibility or presence and mirrors only the preview. The inspector
updates the selected body or face tab and shows at most 24 face points at a time.
All detected points are available for recording, including points omitted from
the overlay.

Train Mode's **Signing sequences** dialog records motion independently of
Track recordings and single-frame pose capture. The worker feeds it before
drawing overlays. The recorder samples landmarks, notes interruptions between
retained frames, and optionally encodes the same source frame as a JPEG. Its
lock covers only capture state; the GUI can detach a recording while the
camera is processing the next frame. The dialog saves, reads, and validates
sequences in a background thread. The Train table summarizes both sample
types, and its ZIP export packages them together in the background. Motion
features are calculated from the original points on export or via the Python
preprocessing API.
See [signing sequences](signing-sequences.md) for the schema, limits, and
feature definitions.

## Data formats

`FrameData.hands` remains a tuple of `HandData`. `pose` defaults to `None`
and `faces` to an empty tuple. Image coordinates refer to the unmirrored
source; an occluded or out-of-frame point may extend past the image bounds.

**Track JSON.** The top-level and metadata schema versions are 1.1 if body
or face data is present and 1.0 for hand-only files. The existing `hands` field
and session metadata are preserved. Frames may contain a `pose` object with
`landmarks` and optional `world_landmarks` (empty if unavailable), and a
`faces` list. Each face has `landmarks`, `blendshapes` (name/score pairs)
and `transformation_matrix` (a nested array, or null). Pose points include
`visibility` and `presence`, with null for scores the model did not return.
Modality keys are omitted in frames without the corresponding detections.
With empty frame recording disabled, a frame still counts if it has any
detected modality. The recorder stops at the configured frame limit or two
million stored points, whichever comes first.

**Train JSON.** The loader accepts versions 1.0 and 1.1. The dataset and any
sample with body or face data are marked 1.1, and those samples use the same
`pose` and `faces` fields as Track JSON. Hand-only samples are retained in
their original shape, including their aspect ratio if present. A labeled
sample still requires one or two detected hands. The static matcher uses
the hand points and capture aspect ratio only.

**CSV.** Hand-only Track and Train CSV headers and hand rows retain their
existing layout. For mixed data, both formats append `entity_index`,
`visibility`, `presence`, and `value`; Train also appends `modality`
before those columns. Existing `hand_index`, `handedness` and `confidence`
remain hand-specific.

| Modality | Entity index | Payload |
| --- | --- | --- |
| `hand` | Hand index | Named point, XYZ, handedness and hand score |
| `pose` | 0 | Named body point, image XYZ, optional visibility and presence |
| `pose_world` | 0 | Named body point, world XYZ, optional visibility and presence |
| `face` | Face index | Indexed face point and image XYZ |
| `face_blendshape` | Face index | Category in `landmark_name`, score in `value` |
| `face_transform` | Face index | `MATRIX_<row>_<column>` in `landmark_name`, element in `value` |

See [installation](../README.md#4-download-the-tracking-models) for model names,
paths, and overrides.
