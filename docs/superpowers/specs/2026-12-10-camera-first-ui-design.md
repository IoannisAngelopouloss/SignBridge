# SignBridge camera-first UI

## Direction

- **Product:** SignBridge is a desktop workspace for capturing and inspecting hand landmarks for Greek Sign Language research and dataset work.
- **Character:** Precise, calm, practical.
- **World:** An optical capture station: near-black graphite, cool neutral text, and one clear blue accent.
- **Moments:** The live camera feed and landmark overlay lead. When the camera is off, a schematic of the 21 hand landmarks explains what the workspace captures.
- **Signature:** Connected landmark points, used in the camera-off schematic and the existing live overlay.

## Approaches

- A palette-and-polish pass has the smallest diff but leaves the preview empty at launch and the inspector visually crowded.
- The approved camera-first redesign rebalances the existing split workspace, quiets the inspector, and gives the idle preview a useful visual. It stays in native PySide6 rather than rebuilding the app.

## Scope and constraints

- No new runtime dependencies. Keep the existing PySide6 workspace and its adjustable splitter.
- Preserve camera, tracking, recording, JSON/CSV export, settings, and privacy behavior. Keep the inspector order: detection, recording, landmarks.
- Use near-black surfaces and one blue accent for actionable or selected UI. Use semantic color sparingly and never as the only status cue.
- Use sentence case, visible keyboard focus, a 4 px spacing grid, and consistent control heights. Keep the preview and inspector usable at the current 900 × 600 minimum window size.
- Show a schematic only when the camera is off; starting, live, and no-hands states must remain distinct. Do not imply sign recognition or translation.

Redesign workflow: unslop by Damir Sokolovsky ([@heydamir](https://x.com/heydamir)), CC BY 4.0.
