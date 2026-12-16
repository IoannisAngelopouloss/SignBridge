# Compare the still-pose recognizers

Export the Train dataset that was used to train the saved model. Record
separate evaluation clips in later sessions with unmirrored video and no
overlays. Include each target pose, similar-looking poses, different angles
and distances, and ordinary movement or empty frames that should produce
no label. Use signers absent from the training data before drawing
conclusions about recognition of new people. Keep clips local.

Create a JSON manifest with one entry per clip. Paths are relative to the
manifest. Frame ranges are one-based and inclusive. Use the same labels
as the Train dataset, and use `null` for frames that should produce no label.
Leave uncertain frames outside the ranges.

```json
[
  {
    "clip": "held-out/session-2.mov",
    "segments": [
      {"start": 1, "end": 45, "label": null},
      {"start": 52, "end": 80, "label": "Α"},
      {"start": 92, "end": 115, "label": "Β"},
      {"start": 120, "end": 170, "label": null}
    ]
  }
]
```

From the repository root, with the usual dependencies and MediaPipe
models installed:

```bash
python scripts/benchmark_poses.py training.zip evaluation.json
```

Use `--model` to point to a different saved model. The script runs both
recognizers on the same MediaPipe output and reports per-label precision
and recall by annotated frame. False labels per minute counts runs of a
wrong displayed label, including labels displayed during a `null` range.
It also reports recognition latency and estimated tracking plus recognition
throughput, excluding video decoding, drawing, and display. Compare actual
preview FPS in Track with each recognizer on the same live source before
changing the default. Keep **Match examples** as the default until the
trained model misses fewer poses without adding false labels or visibly
slowing the preview.
