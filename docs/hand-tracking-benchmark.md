# Compare hand tracking on your sources

Use the same routine on two affected sources. Keep the signer, distance, and
lighting consistent when comparing camera settings. Hold an open hand still for
five seconds, open and close it quickly, cross both hands, then leave and
reenter the frame. Include a short section with no hands. Note the actual
resolution and processed FPS shown in SignBridge.

To compare the preview while capture is running, toggle **Settings → Stabilize
hand overlay**. It starts off. It smooths small movements and passes fast
movements through. A hand that drops out disappears immediately. This only
changes the drawing; recordings and training still use the original detections.

For repeatable measurements, record short clips locally with the overlay off
and mirroring off, or use existing unannotated source footage. Keep the clips
local; the benchmark never uploads them, writes annotated footage, or changes
your settings. Run from the checkout with the usual dependencies and models
installed:

```bash
python scripts/benchmark_hands.py camera.mov --annotations camera.json --compare
python scripts/benchmark_hands.py screen.mov --annotations screen.json --compare
```

Video frame numbers start at 1. Mark a few ranges where you know how many
hands should be detected, counting a hand only when it is visible enough to
track. Use `still` and `motion` for holds and fast movements, and `other` for
entry, exit, or no hands. Add optional wrist and fingertip reference points
on the original frame, with XY normalized by width and height:

```json
{
  "segments": [
    {"start": 1, "end": 45, "hands": 0, "action": "other"},
    {"start": 46, "end": 145, "hands": 1, "action": "still"},
    {"start": 160, "end": 220, "hands": 1, "action": "motion"}
  ],
  "joints": [
    {"frame": 60, "side": "Right", "joint": "WRIST", "xy": [0.43, 0.72]},
    {"frame": 60, "side": "Right", "joint": "INDEX_TIP", "xy": [0.49, 0.35]}
  ]
}
```

Without annotations, the benchmark can report detection counts and pipeline
speed but cannot tell whether a detection was correct. With annotations, check
missed and extra hands and matched joint coverage before comparing joint error.
Error and jitter are reported in fractions of the source frame height. Estimated
motion lag compares the stabilized output with the raw trajectory, so confirm
it in the live preview as well. Pipeline FPS excludes video decoding, drawing,
and display; use the live FPS to compare capture resolutions.

Each threshold comparison changes one setting from the saved baseline.
Presence and tracking settings in the app also affect body and face detection.
Only adopt a threshold change if it improves coverage or joint placement without
adding false hands or noticeably slowing capture. Enable stabilization for your
setup if it cuts still jitter by at least 20% without trailing fast motion by
more than one processed frame.
