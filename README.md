# ✋ Hand Gesture Mouse Control System

Control your laptop's mouse cursor using hand gestures captured through
your webcam. OpenCV captures video, MediaPipe tracks your hand landmarks,
and pyautogui drives the real OS cursor.

## Features

- **Cursor control** — point your index finger; the red dot on the
  fingertip is where the cursor goes (mapped to full screen resolution).
- **Left click** — pinch thumb tip + index tip together.
- **Right click** — pinch thumb tip + middle finger tip together.
- **Scroll** — pinch index tip + middle finger tip, then move up / down.
- Live HUD with FPS, cursor coordinates and gesture status.
- **Small fixed corner preview** — the camera window is compact (420×315)
  and pinned to the bottom-right of the desktop (changeable via
  `--window-position`); it re-pins itself every few frames and, on X11,
  stays above other windows.
- **Magnified bottom-right PiP panel** — a small live window that follows
  and zooms in on your index fingertip ("INDEX FINGERTIP"), with its own
  red cursor dot, for precise aiming.
- `--debug` flag overlaying raw (orange) vs smoothed (red) trajectories.
- Robust: handles missing camera, lost hand, pyautogui failures, and
  always releases the camera / tracker on exit.

## Requirements

- Python 3.9+ (tested on 3.12)
- A webcam
- **Linux:** an X11 session (pyautogui cannot move the cursor on Wayland).
- **macOS:** grant *Accessibility* permission to Terminal / your IDE.
- **Windows:** works out of the box.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> `mediapipe` is pinned to **0.10.21** because the newer 1.x release
> removed the legacy `mp.solutions.hands` API this app uses.

## Run

```bash
python hand_mouse.py            # normal mode
python hand_mouse.py --debug    # show raw vs smoothed cursor trajectory
```

Hold **Q** or **ESC** (with the video window focused) to quit.

## Gesture cheat sheet

| Action       | Gesture                                                |
|--------------|--------------------------------------------------------|
| Move cursor  | Point with the index finger, slide it around            |
| Left click   | Pinch **thumb + index fingertip**                       |
| Right click  | Pinch **thumb + middle fingertip**                      |
| Scroll       | Pinch **index + middle fingertips**, move up / down     |
| Quit         | `Q` or `ESC`                                            |

A **green halo** around your thumb tip means a click is armed; a big green
banner confirms when one actually fires (duplicates are suppressed by a
0.3 s cooldown).

## How it works

1. Frames are captured at 640×480, mirrored, and passed to MediaPipe
   Hands (`min_detection_confidence=0.7`, `min_tracking_confidence=0.6`).
2. Landmark **8** (index tip) is smoothed exponentially
   (`smoothed = prev*0.5 + curr*0.5`) to kill jitter.
3. The fingertip is mapped from the camera's active region (frame minus a
   100 px margin on every side) onto the full screen resolution with
   `np.interp`, then sent to `pyautogui.moveTo()`.
4. Distances between thumb tip (4), index tip (8) and middle tip (12)
   classify pinch gestures; a 0.3 s cooldown prevents double clicks. The
   cursor is briefly frozen while a click-pinch closes, so the fingers
   sliding together can't drag the pointer away from the target.
5. Pinch scroll uses an anchor: every 60 px of vertical pinch travel
   triggers one `pyautogui.scroll()` event.
6. A bottom-right PiP panel (`PIP_SRC_W`×`PIP_SRC_H` crop upscaled by
   `PIP_SCALE`) tracks the fingertip so you always see what you're aiming.

## Tuning

| Constant             | Effect                                                        |
|----------------------|---------------------------------------------------------------|
| `SMOOTH_ALPHA`       | Higher (0.6–0.7) = less jitter, more lag; lower (0.3–0.4) = snappier |
| `MARGIN`             | Smaller = you must move your hand closer to the frame edges   |
| `CLICK_THRESHOLD`    | Pinch distance in px; raise it if clicks fire too easily      |
| `CLICK_COOLDOWN`     | Seconds between fired clicks                                  |
| `PIP_SCALE`          | Zoom of the bottom-right fingertip panel (2 = 2× zoom)        |
| `CAMERA_WINDOW_W/H`  | Size of the small corner preview window on your desktop       |
| `WINDOW_MARGIN`      | Gap between the preview window and the screen edge            |
| `WINDOW_LOCK_EVERY`  | Frames between re-pinning the preview window to its corner    |

### Command-line flags

```bash
python hand_mouse.py --window-position br   # br (default) | bl | tr | tl
```

## Troubleshooting

- **`[error] No working camera found`** — check permissions for your
  terminal app, or change `CAMERA_INDEX_CANDIDATES` at the top of the file.
- **Cursor never moves** — you're probably on Wayland; switch to an Xorg
  session (on Ubuntu: log out → gear icon → "Ubuntu on Xorg").
- **Clicks fire while scrolling** — keep your thumb away from the fingers
  when performing the scroll pinch.
- **Low FPS** — the app already uses MediaPipe's lite model
  (`model_complexity=0`). On modern laptops it runs at 25+ FPS; on very
  weak dual-core CPUs it may drop to ~8–10 FPS, which is a hardware limit.
