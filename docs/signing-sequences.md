# Signing sequence datasets

In **Train → Signing sequences…**, start a live camera or screen source,
enter a label, and select **Start sequence**. Save one sign per recording.
The language code is `gss` (ISO 639-3, Greek Sign Language). Labels are
trimmed and otherwise saved as typed. The same label can be used for many
samples; each recording gets a separate ID. **Validate** checks the working
dataset, and **Inspect** shows a selected sample's coverage and duration.
Stopping the source or closing the dialog ends and saves the recording.
After a save error, **Retry save** uses the retained frames.

After saving, keep capture running and repeat the sign in Train. The preview
shows **Sequence: [label]** when the observed hand shapes and wrist paths
match a saved example in order. A held hand pose by itself won't count as
motion. Use one complete sign per recording, keep your hands visible, and
record a few examples if you perform it differently. Live matching uses
usable motion segments between roughly a quarter second and twelve seconds.

**Keep every Nth frame** defaults to 1. Sampling starts at the first
processed frame after recording starts, then uses its frame number as the
stride origin. Empty frames remain in the sequence. **Maximum motion gap**
defaults to 300 ms and should allow for the actual time between retained
frames. Lower it to split on shorter pauses; increase it when sampling
sparsely. SignBridge caps each recording at 18,000 frames (or the configured
recording frame limit, if lower), two million landmark points, and 64 MiB of
JPEGs when enabled. The last complete frame is saved when a limit is reached.

## Working dataset and portable export

Samples live outside the repository in
`<user data directory>/datasets/gsl_signing_sequences/<sequence_id>/`.
The base directory is the SignBridge per-user application data directory
on Windows and macOS, or `${XDG_DATA_HOME:-~/.local/share}/SignBridge` on
Linux. Each sample is committed as a directory only after all of its files
have been written successfully. Deleting a sample removes only its local
directory; copies in previous exports remain intact.

The Train table counts each recording as one sequence alongside the pose
counts for its label. **Clear dataset** removes both types of sample.
**Export dataset ZIP** creates a single archive with the static pose dataset,
a `manifest.json`, and one directory per recording under
`samples/<sequence_id>/`. In Track, use **Import training data** to load the
ZIP for the current session, including older sequence-only ZIPs. Track
recognizes the imported signing sequences and can also match any static
poses in the same archive.

| File | Contents |
| --- | --- |
| `manifest.json` | Schema version, dataset type, language, export timestamp, sequence count, per-sequence labels, image flags and quality reports. The `pose_dataset` field identifies the static pose file. The `features` object records the feature version and hand, pose, face, blendshape and fingertip ordering. |
| `dataset.json` | Labeled static pose dataset in the same format as a Train JSON export. |
| `metadata.json` | Sequence schema `1.0`, dataset type `gsl_signing_sequences`, sequence and capture IDs, UTC creation date, app version, language, sign label, source and capture settings, frame count, stride, gap threshold and image flag. |
| `frames.jsonl` | One UTF-8 JSON object per retained frame. The order and precision of the original detections are preserved. |
| `features.jsonl` | One derived feature object per retained frame, aligned by `frame_number`. Included by default in exports; the working dataset stores raw frames. |
| `images/<frame_number>.jpg` | Optional unmirrored JPEG for each retained frame, with the frame number padded to at least eight digits. Captured before overlays, without audio. |

Image capture and image export are independent opt-ins. If saved images are
omitted from an export, the exported sample's metadata flag is false and the
per-frame image references are removed. A raw frame includes:

- `frame_number`: positive index of the processed source frame since capture
  began. Gaps can indicate sampling or unobserved frames; a backend does not
  always expose how many frames it dropped.
- `capture_ms`: strictly increasing milliseconds on the capture session's
  monotonic clock, shared by every detector. `timestamp` is the Unix time in
  seconds when the worker received the frame, useful for provenance. Wall
  time can be adjusted by the system; velocity uses only `capture_ms`.
- `aspect_ratio`: width divided by height, from the actual source frame.
- `hands`: zero to two hand results, each with subject-relative handedness,
  its confidence, and 21 ordered named points.
- `pose` when detected: 33 named points and, when available, 33 world points
  in meters. Visibility and presence are nullable per-point scores.
- `faces` when detected: 478 indexed points per face, optional named scores,
  and an optional 4×4 canonical face transform. Face array order is local
  to a frame.
- `motion_breaks`: track keys whose continuity was interrupted during
  capture. They can record a skipped frame with an absent or ambiguous
  detection, a source gap, or a change in image aspect ratio.
- `image_sha256` when images are included: SHA-256 of the matching JPEG.

Raw coordinates are relative to the unmirrored source image. Points can
fall outside its bounds. Image depth is model relative; it is not measured
camera depth or interchangeable between models. The loader checks format,
counts, point order, numeric fields, timeline, and agreement between JPEGs
and their references. Validation reports include empty frames, single
left/right hand coverage, incomplete body observations, face and blendshape
coverage, ambiguous hands, multiple faces, and timeline and recorded track
breaks. These are capture quality signals, not language annotations.

## Preprocessing and motion

Feature version **1.0** uses these rules:

- Each frame has fixed `left_hand`, `right_hand`, `pose`, and `face` slots.
  An undetected or ambiguous slot is `null`. If multiple faces are present,
  all remain in the raw data; the derived face slot is `null`. Body points
  with visibility or presence below 0.5 are masked as `null` in features.
  Nullable points and missing blendshape names can be used as masks when
  creating a tensor. No frame or point is filled in by interpolation.
- Each landmark block provides `position`, `normalized`, `displacement`,
  `velocity`, and unit `direction` in the same model order as the raw
  points. Position converts XY to image-height units and scales the model's
  Z by aspect ratio. Normalization subtracts a wrist, the shoulder midpoint,
  or a nose anchor and divides by the XY span of the palm, shoulders, or
  outer eye corners respectively. If the scale cannot be measured, normalized
  points are `null`. Zero motion has zero displacement and velocity and a
  `null` direction. Motion arrays are `null` at unlinked points.
- Hand features add palm direction and a palm normal, all ten fingertip
  pair distances and offsets (second tip minus first in manifest order),
  and changes in normalized configuration per joint. Body features add
  the shoulder axis and torso up vector. Face geometry includes brow, eye,
  and lip distances scaled by eye span, plus their changes over time.
  Blendshapes and changes are keyed by name; use the manifest order and a
  missing-value mask for the standard 52 coefficients. Differences are
  emitted only for coefficients measured in both linked frames.
- Same-frame XY offsets relate the wrists to one another and to the
  shoulders and face. These offsets share an image coordinate system
  across modalities. No cross-model depth difference is calculated.
- `elapsed_ms` is relative to the first retained frame. `linked_tracks` lists
  slots with a valid preceding observation. Links require adjacent samples
  at the configured stride, acceptable time and spatial separation, and
  no recorded interruption. Anatomical handedness defines the hand slots.
  Duplicate sides, a likely label swap, multiple faces, and large anchor
  jumps suppress questionable links. These rules assume one signer in
  view; they cannot identify people who replace one another between
  observations.

For example, load a local sample and stream its derived frames without Qt:

```python
from signbridge.data.preprocessing import iter_features, quality
from signbridge.data.sequence_store import SequenceStore

store = SequenceStore()
for sample in store.list_samples().samples:
    sequence = store.load(sample.sequence_id)
    print(sample.options.label, quality(sequence))
    for frame in iter_features(sequence):
        if "left_hand" in frame.linked_tracks:
            print(frame.elapsed_ms, frame.left_hand.landmarks.velocity[0])
```

For offline analysis of an archive you created, extract it and point
`SequenceStore` at its `samples/` directory. Raw landmarks and optional
images can still identify people. Get the signer's consent and control
access to recordings and exports.

**Train recognition model…** learns from at least three usable recordings
per label with the same hand or hands. It resamples hand shape and wrist
travel at 16 points in time, so the order of the movement stays intact.
Track tests short windows near the learned sign durations and rejects
windows with too little motion, unfamiliar landmarks, or an ambiguous
label. This recognizes isolated moving signs from hand landmarks. It does
not translate continuous signing or interpret facial grammar.
