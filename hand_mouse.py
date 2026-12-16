#!/usr/bin/env python3
"""
========================================================================
 hand_mouse.py — Control your laptop's mouse with hand gestures
========================================================================

Track your index finger tip with your webcam and the OS cursor follows it.
Pinch gestures fire left / right clicks, and an index-middle pinch scrolls.

SETUP
-----
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

RUN
---
    python hand_mouse.py            # normal mode
    python hand_mouse.py --debug    # draws raw (orange) vs smoothed (red)
                                    # cursor trajectory overlay
    python hand_mouse.py --window-position br   # br/bl/tr/tl corner for
                                                # the small preview window

GESTURE CHEAT SHEET
-------------------
    Move cursor ......... Point with your index finger and slide it around.
                          The red dot on your fingertip = cursor position.
    Left click .......... Pinch THUMB TIP + INDEX TIP together.
    Right click ......... Pinch THUMB TIP + MIDDLE FINGER TIP together.
                          (Keep index and middle tips apart, otherwise the
                          scroll gesture wins.)
    Scroll .............. Pinch INDEX TIP + MIDDLE FINGER TIP together with
                          the thumb away, then move the pinch up / down.
    Quit ................ Q or ESC while the video window has focus.

TIPS FOR BEST RESULTS
---------------------
    * Well-lit room, hand clearly visible against a plain background.
    * Keep hand ~40-60 cm from the camera.
    * Cursor jitters?  Increase SMOOTH_ALPHA to 0.6-0.7.
      Cursor laggy?    Decrease SMOOTH_ALPHA to 0.3-0.4.
    * macOS: grant Accessibility permission to Terminal/IDE for pyautogui.
    * Linux (Wayland): use a python-xlib fallback or switch to an Xorg
      session — pyautogui only controls the cursor on X11.

Tested with: Python 3.12, opencv-python 4.11, mediapipe 0.10.21,
             pyautogui 0.9.54, numpy 1.26.
========================================================================
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from collections import deque
from typing import Deque, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# -----------------------------------------------------------------------
# Tunable constants (all in one place — tweak these to taste)
# -----------------------------------------------------------------------

CAMERA_INDEX_CANDIDATES: Tuple[int, ...] = (0, 1)  # try 0 first, then 1
FRAME_WIDTH: int = 640   # processing resolution (small = fast)
FRAME_HEIGHT: int = 480
TARGET_FPS: int = 5      # target camera framerate (lower = less CPU usage)

MARGIN: int = 100         # dead-zone on each frame edge, in pixels
SMOOTH_ALPHA: float = 0.5  # exponential smoothing factor (higher = snappier)

CLICK_THRESHOLD: int = 30        # thumb↔finger px distance = pinch click
SCROLL_TRIGGER: int = 35         # index↔middle px distance = scroll pinch
SCROLL_STEP_PX: int = 60         # vertical pinch travel per scroll event
CLICK_COOLDOWN: float = 0.3      # seconds between registered clicks
DEBUG_TRAIL_LEN: int = 30        # points kept for the --debug trajectory
LOST_LOG_INTERVAL: float = 1.0   # seconds between "hand lost" log lines
HAND_ACTIVATE_FRAMES: int = 3    # hand must be seen this many consecutive
                                 # frames before mouse control activates
                                 # (prevents phantom clicks from noise)

# Bottom-right picture-in-picture (PiP) panel: a live magnified view of
# the area around the index fingertip, so you always see what controls
# the cursor.
PIP_SRC_W: int = 128             # camera region cropped around the fingertip
PIP_SRC_H: int = 96
PIP_SCALE: int = 2               # PiP zoom factor (crop is upscaled by this)
PIP_PAD: int = 10                # gap from the frame edges, in px

# Camera preview window: small, fixed to a corner of the desktop.
# Re-pinned every WINDOW_LOCK_EVERY frames and (on X11) kept above other
# windows so it never gets buried while you look at it.
WINDOW_NAME: str = "Hand Gesture Mouse"
CAMERA_WINDOW_W: int = 420       # preview size on the desktop heuristically sized for 1366x768
CAMERA_WINDOW_H: int = 315
WINDOW_MARGIN: int = 12          # gap between the window and the screen edge
WINDOW_LOCK_EVERY: int = 10      # re-pin size + position every N frames
WINDOW_TOPMOST_AT: Tuple[int, ...] = (4, 30)  # frames at which to apply keep-above

# Colors are always (B, G, R) for OpenCV drawing calls.
RED: Tuple[int, int, int] = (0, 0, 255)
GREEN: Tuple[int, int, int] = (0, 200, 0)
LIGHT_GREEN: Tuple[int, int, int] = (120, 255, 120)
WHITE: Tuple[int, int, int] = (255, 255, 255)
ORANGE: Tuple[int, int, int] = (0, 140, 255)


# -----------------------------------------------------------------------
# Initialization helpers
# -----------------------------------------------------------------------

def init_hand_tracker() -> "mp.solutions.hands.Hands":
    """Create and return a MediaPipe Hands instance for live video."""
    mp_hands = mp.solutions.hands
    return mp_hands.Hands(
        static_image_mode=False,           # video stream, not still photos
        max_num_hands=1,                   # one hand controls the mouse
        min_detection_confidence=0.7,      # strict -> fewer false positives
        min_tracking_confidence=0.6,       # relaxed -> smooth tracking
        model_complexity=0,                # lite model = fastest tracking
    )


def open_camera() -> Optional[cv2.VideoCapture]:
    """Try candidate camera indices and return the first one that works."""
    for index in CAMERA_INDEX_CANDIDATES:
        cap = cv2.VideoCapture(index)
        # Force the small processing resolution for speed.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)  # set target FPS
        ok, _ = cap.read()  # some cameras need one read before usable
        if ok:
            cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            print(f"[init] Camera opened at index {index} ({cap_w}x{cap_h}) "
                  f"targeting {TARGET_FPS} FPS (actual: {actual_fps:.1f})")
            return cap
        cap.release()
        print(f"[init] Camera index {index} unavailable, trying next...")
    return None


# -----------------------------------------------------------------------
# Preview-window helpers (small, corner-pinned, optionally always-on-top)
# -----------------------------------------------------------------------

def apply_window_geometry(
    window_name: str,
    position: str,
    screen_w: int,
    screen_h: int,
) -> None:
    """Resize and pin the preview window to a desktop corner.

    `position` is a two-letter code (t|b)(l|r) — e.g. "br" = bottom-right.
    OpenCV windows have no "lock" API, so this is called once at startup
    and again every WINDOW_LOCK_EVERY frames: if the window manager (or the
    user) nudges it, it gets pulled straight back into place.
    """
    row, col = position[0], position[1]
    x = screen_w - CAMERA_WINDOW_W - WINDOW_MARGIN if col == "r" else WINDOW_MARGIN
    y = screen_h - CAMERA_WINDOW_H - WINDOW_MARGIN if row == "b" else WINDOW_MARGIN
    cv2.resizeWindow(window_name, CAMERA_WINDOW_W, CAMERA_WINDOW_H)
    cv2.moveWindow(window_name, x, y)


def set_window_always_on_top(window_title: str) -> bool:
    """Ask the X11 window manager to keep `window_title` above other windows.

    Uses the EWMH protocol (_NET_WM_STATE_ABOVE) via python-xlib, which all
    mainstream Linux window managers (xfwm4, mutter, kwin, ...) honour.
    Returns True on success; False versions of X11/Wayland/no-library or
    any failure is non-fatal — the app runs fine without the hint.
    """
    try:
        from Xlib import X as _X
        from Xlib.display import Display
        from Xlib.protocol.event import ClientMessage
    except Exception:  # noqa: BLE001 — python-xlib is Linux/X11-only
        return False

    try:
        disp = Display()
        root = disp.screen().root
        net_wm_name = disp.intern_atom("_NET_WM_NAME")
        utf8_type = disp.intern_atom("UTF8_STRING")
        net_client_list = disp.intern_atom("_NET_CLIENT_LIST")
        client_list = root.get_full_property(
            net_client_list, disp.intern_atom("WINDOW")
        )
        if client_list is None:
            disp.close()
            return False
        target = None
        for wid in client_list.value:  # managed top-level windows (EWMH)
            w = disp.create_resource_object("window", wid)
            try:
                prop = w.get_full_property(net_wm_name, utf8_type)
                name = prop.value if prop is not None else None
                if isinstance(name, (bytes, bytearray)):
                    name = name.decode("utf-8", "ignore")
            except Exception:  # noqa: BLE001
                name = None
            if not name:
                try:
                    name = w.get_wm_name()
                except Exception:  # noqa: BLE001
                    name = None
            if name and window_title.lower() in str(name).lower():
                target = w
                break
        if target is None:
            disp.close()
            return False

        state_atom = disp.intern_atom("_NET_WM_STATE")
        above_atom = disp.intern_atom("_NET_WM_STATE_ABOVE")
        # format 32, 5 longs: source(app=1) | ADD(1) | _NET_WM_STATE_ABOVE | 0 | 0
        event = ClientMessage(
            window=target,
            client_type=state_atom,
            data=(32, [1, 1, int(above_atom), 0, 0]),
        )
        mask = _X.SubstructureRedirectMask | _X.SubstructureNotifyMask
        root.send_event(event, event_mask=mask)
        disp.flush()
        disp.close()
        return True
    except Exception:  # noqa: BLE001
        return False


# -----------------------------------------------------------------------
# Landmark helpers
# -----------------------------------------------------------------------

def find_hand_landmarks(
    frame_bgr: np.ndarray,
    hands: "mp.solutions.hands.Hands",
) -> Tuple[Optional[np.ndarray], Optional[object]]:
    """Run hand detection on one frame.

    Args:
        frame_bgr: BGR frame from OpenCV (never modified in place).
        hands:     The MediaPipe Hands object.

    Returns:
        (landmarks, proto) where:
          * landmarks is a float32 array of shape (21, 3) holding the
            normalized (x, y, z) of landmarks #0..#20, or None if no hand;
          * proto is MediaPipe's original landmark message (needed by
            draw_hand_skeleton), or None if no hand.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if not results.multi_hand_landmarks:
        return None, None
    proto = results.multi_hand_landmarks[0]
    landmarks = np.array(
        [(lm.x, lm.y, lm.z) for lm in proto.landmark], dtype=np.float32
    )
    return landmarks, proto


def get_landmark_px(landmarks: np.ndarray, idx: int, w: int, h: int) -> Tuple[int, int]:
    """Convert normalized landmark `idx` to integer pixel (x, y)."""
    return int(landmarks[idx][0] * w), int(landmarks[idx][1] * h)


def distance_px(a: np.ndarray, b: np.ndarray, w: int, h: int) -> float:
    """Euclidean distance between two landmarks, scaled to pixels."""
    return math.hypot((a[0] - b[0]) * w, (a[1] - b[1]) * h)


# -----------------------------------------------------------------------
# Coordinate mapping / smoothing
# -----------------------------------------------------------------------

def smooth_coordinates(
    curr: float, prev: Optional[float], alpha: float = SMOOTH_ALPHA
) -> float:
    """Exponential smoothing: blend the new value with the previous one."""
    if prev is None:
        return curr
    return prev * (1.0 - alpha) + curr * alpha


def map_to_screen(
    x: float,
    y: float,
    frame_w: int,
    frame_h: int,
    screen_w: int,
    screen_h: int,
    margin: int = MARGIN,
) -> Tuple[int, int]:
    """Map a point from the camera's active region (inside `margin` borders)
    onto the full screen. np.interp clamps outside values automatically,
    so the hand never needs to reach the absolute frame edge."""
    screen_x = float(np.interp(x, (margin, frame_w - margin), (0, screen_w)))
    screen_y = float(np.interp(y, (margin, frame_h - margin), (0, screen_h)))
    return int(round(screen_x)), int(round(screen_y))


# -----------------------------------------------------------------------
# Gesture recognition
# -----------------------------------------------------------------------

def detect_gestures(landmarks: np.ndarray, w: int, h: int) -> Optional[str]:
    """Classify the current hand pose into a gesture.

    Returns "left_click", "right_click", "scroll", or None.
    Scroll is checked first because the index-middle touch is the more
    specific pose; a click pinch keeps the middle finger away from the
    index tip, so the two never collide.
    """
    thumb = landmarks[4]
    index = landmarks[8]
    middle = landmarks[12]

    if distance_px(thumb, index, w, h) < CLICK_THRESHOLD:
        return "left_click"
    if distance_px(thumb, middle, w, h) < CLICK_THRESHOLD:
        return "right_click"
    if distance_px(index, middle, w, h) < SCROLL_TRIGGER:
        return "scroll"
    return None


# -----------------------------------------------------------------------
# Drawing / HUD
# -----------------------------------------------------------------------

def draw_fingertip(frame: np.ndarray, point: Tuple[int, int]) -> None:
    """Solid red circle + small white center dot on the index fingertip."""
    cv2.circle(frame, point, radius=11, color=RED, thickness=-1)
    cv2.circle(frame, point, radius=3, color=WHITE, thickness=-1)


def draw_hand_skeleton(
    frame: np.ndarray,
    proto: object,
) -> None:
    """Draw the full 21-point hand skeleton (light green) for context."""
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing.draw_landmarks(
        frame,
        proto,
        mp.solutions.hands.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(
            color=LIGHT_GREEN, thickness=1, circle_radius=2
        ),  # joints
        mp_drawing.DrawingSpec(
            color=LIGHT_GREEN, thickness=1
        ),  # connections
    )


def draw_hud(
    frame: np.ndarray,
    fps: float,
    coords: Tuple[int, int],
    status: str,
    frame_w: int,
    frame_h: int,
) -> None:
    """Overlay FPS, cursor coordinates, hand/gesture status and help text."""
    cv2.rectangle(frame, (0, 0), (frame_w, 24), (40, 40, 40), -1)
    cv2.putText(
        frame, f"FPS: {fps:5.1f}", (8, 17),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1,
    )
    cv2.putText(
        frame,
        f"Cursor: ({coords[0]:4d},{coords[1]:4d})  |  {status}",
        (95, 17),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1,
    )
    cv2.putText(
        frame,
        f"Q/ESC: quit   |   --debug: trajectories",
        (8, frame_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1,
    )


def draw_debug_overlay(
    frame: np.ndarray,
    raw_trail: Deque[Tuple[int, int]],
    smoothed_trail: Deque[Tuple[int, int]],
) -> None:
    """--debug: raw fingertip path (orange) behind smoothed path (red)."""
    for trail, color in ((raw_trail, ORANGE), (smoothed_trail, RED)):
        pts = tuple(trail)
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(frame, a, b, color, 2, lineType=cv2.LINE_AA)


def draw_banner(frame: np.ndarray, text: str, frame_w: int) -> None:
    """Big centered green banner announcing the fired gesture."""
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0]
    origin = ((frame_w - size[0]) // 2, 60)
    cv2.putText(
        frame, text, origin,
        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 6, cv2.LINE_AA,
    )
    cv2.putText(
        frame, text, origin,
        cv2.FONT_HERSHEY_SIMPLEX, 1.1, GREEN, 2, cv2.LINE_AA,
    )


def draw_pip(
    frame: np.ndarray,
    fingertip: Tuple[int, int],
    frame_w: int,
    frame_h: int,
) -> None:
    """Bottom-right PiP panel: a live magnified view centred on the index
    fingertip, with the red cursor dot drawn inside it.

    This shows a small window 'capturing' the index finger so the user can
    aim precisely even when the fingertip goes near the frame border.
    """
    pip_w = PIP_SRC_W * PIP_SCALE
    pip_h = PIP_SRC_H * PIP_SCALE

    # Panel origin: bottom-right corner, sitting just above the help text.
    ox = frame_w - pip_w - PIP_PAD
    oy = frame_h - pip_h - PIP_PAD

    # Crop region centred on the fingertip, clamped to stay inside frame.
    cx = min(max(fingertip[0], PIP_SRC_W // 2),
             frame_w - (PIP_SRC_W - PIP_SRC_W // 2))
    cy = min(max(fingertip[1], PIP_SRC_H // 2),
             frame_h - (PIP_SRC_H - PIP_SRC_H // 2))
    x0, y0 = cx - PIP_SRC_W // 2, cy - PIP_SRC_H // 2
    crop = frame[y0:y0 + PIP_SRC_H, x0:x0 + PIP_SRC_W]
    if crop.shape[0] == 0 or crop.shape[1] == 0:
        return  # degenerate crop (fingertip outside frame) — skip panel

    zoomed = cv2.resize(
        crop, (pip_w, pip_h),
        interpolation=cv2.INTER_LINEAR,
    )

    # Red cursor dot inside the PiP, at the fingertip's relative position.
    dx = (cx - x0) * PIP_SCALE
    dy = (cy - y0) * PIP_SCALE
    cv2.circle(zoomed, (dx, dy), 8, RED, -1)
    cv2.circle(zoomed, (dx, dy), 3, WHITE, -1)

    # Paste the panel and draw its border + label.
    frame[oy:oy + pip_h, ox:ox + pip_w] = zoomed
    cv2.rectangle(frame, (ox, oy), (ox + pip_w, oy + pip_h), GREEN, 2)
    cv2.rectangle(frame, (ox, oy - 16), (ox + pip_w, oy), (40, 40, 40), -1)
    cv2.putText(
        frame, "INDEX FINGERTIP", (ox + 4, oy - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, LIGHT_GREEN, 1, cv2.LINE_AA,
    )


# -----------------------------------------------------------------------
# Mouse actions (all wrapped so a pyautogui failure never kills the loop)
# -----------------------------------------------------------------------

def move_cursor(screen_x: int, screen_y: int) -> None:
    """Move the OS cursor, swallowing multi-monitor / permission errors."""
    try:
        pyautogui.moveTo(screen_x, screen_y, _pause=False)
    except Exception as exc:  # noqa: BLE001 — display errors are non-fatal
        print(f"[warn] moveTo failed: {exc}")


def perform_click(button: str) -> None:
    """Fire a mouse click and log it."""
    try:
        pyautogui.click(button=button, _pause=False)
        print(f"[click] {button.upper()} CLICK fired")
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] click failed: {exc}")


def perform_scroll(direction: int) -> None:
    """Scroll a few ticks; direction is +1 (up) or -1 (down)."""
    try:
        pyautogui.scroll(80 * direction, _pause=False)
        print(f"[scroll] {'up' if direction > 0 else 'down'}")
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] scroll failed: {exc}")


# -----------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------

def main() -> None:
    # ----- CLI ---------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Control the mouse cursor with webcam hand gestures."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="overlay raw (orange) vs smoothed (red) cursor trajectory",
    )
    parser.add_argument(
        "--window-position",
        choices=("tl", "tr", "bl", "br"),
        default="br",
        help="desktop corner for the small camera preview window "
             "(default: br = bottom-right)",
    )
    args = parser.parse_args()

    print("[init] Starting hand-gesture mouse control...")

    # pyautogui needs X11; warn early so a Wayland user isn't mystified.
    if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
        print(
            "[warn] Wayland session detected — pyautogui cannot move the "
            "cursor on Wayland. Log into an X11 (Xorg) session instead."
        )

    # ----- pyautogui global tuning --------------------------------------
    # FAILSAFE: moving to a screen corner would normally raise an abort,
    # but reaching corners is exactly what our gestures do — switch off.
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0  # zero inter-command delay = low-latency cursor

    screen_w, screen_h = pyautogui.size()
    print(f"[init] Screen resolution: {screen_w}x{screen_h}")

    # ----- camera & tracker ---------------------------------------------
    cap = open_camera()
    if cap is None:
        print("[error] No working camera found (tried indices 0 and 1).")
        sys.exit(1)

    hands = init_hand_tracker()

    # ----- preview window: small, corner-pinned --------------------------
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    apply_window_geometry(WINDOW_NAME, args.window_position, screen_w, screen_h)

    # ----- per-loop state ------------------------------------------------
    frame_start = time.perf_counter()  # start of the FPS window
    click_at = 0.0                     # time of the last fired click
    scroll_at = 0.0                    # time of the last scroll event
    anchor_y: Optional[float] = None   # scroll pinch vertical anchor
    smoothed: Tuple[Optional[float], Optional[float]] = (None, None)
    raw_trail: Deque[Tuple[int, int]] = deque(maxlen=DEBUG_TRAIL_LEN)
    smoothed_trail: Deque[Tuple[int, int]] = deque(maxlen=DEBUG_TRAIL_LEN)
    last_screen: Tuple[int, int] = (screen_w // 2, screen_h // 2)
    last_lost_log = 0.0                # throttle the "[lost]" log messages
    hand_seen = 0                      # consecutive frames with a hand
    frame_no = 0                       # total frames shown
    failed_reads = 0                   # consecutive failed cap.read() calls
    topmost_done = False               # keep-above hint already applied
    session_t0 = time.perf_counter()   # for the exit summary
    target_frame_time = 1.0 / TARGET_FPS  # seconds per frame for throttling

    try:
        while True:
            loop_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                failed_reads += 1
                if failed_reads >= 60:
                    print("[error] Camera stopped delivering frames; exiting.")
                    break
                if failed_reads == 1:
                    print("[warn] Camera frame read failed; retrying...")
                time.sleep(0.05)
                continue
            failed_reads = 0
            frame_no += 1

            # Keep the preview glued to its corner ("fixed") and try to
            # keep it above other windows (two attempts beat WM races).
            if frame_no % WINDOW_LOCK_EVERY == 0:
                apply_window_geometry(
                    WINDOW_NAME, args.window_position, screen_w, screen_h
                )
            if not topmost_done and frame_no in WINDOW_TOPMOST_AT:
                if set_window_always_on_top(WINDOW_NAME):
                    topmost_done = True
                    print("[init] Preview window pinned above other windows.")

            frame = cv2.flip(frame, 1)  # mirror view — feels natural
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            frame_h, frame_w = frame.shape[:2]

            landmarks, proto = find_hand_landmarks(frame, hands)

            status = "Hand: Not Detected"
            banner: Optional[str] = None
            gesture = None

            if landmarks is None:
                # No hand: cursor stays at its last position; log sparsely.
                now = time.perf_counter()
                if now - last_lost_log >= LOST_LOG_INTERVAL:
                    print("[lost] Hand not detected")
                    last_lost_log = now
                anchor_y = None          # reset scroll anchor while away
                hand_seen = 0            # deactivate control until stable
            else:
                hand_seen += 1
                status = "Hand: Detected" if hand_seen < HAND_ACTIVATE_FRAMES \
                    else "Hand: Detected ACTIVE"
                draw_hand_skeleton(frame, proto)

                fingertip = get_landmark_px(landmarks, 8, frame_w, frame_h)
                # Paste the PiP panel first, then draw the fingertip dot ON
                # TOP of it, so the red dot is never hidden behind a panel
                # when the hand drifts into the bottom-right corner.
                draw_pip(frame, fingertip, frame_w, frame_h)
                draw_fingertip(frame, fingertip)  # the required red dot

                if args.debug:
                    raw_trail.append(fingertip)

                # Control logic only activates after the hand has been
                # detected for HAND_ACTIVATE_FRAMES consecutive frames —
                # a single noisy detection can never drive the mouse.
                if hand_seen >= HAND_ACTIVATE_FRAMES:
                    # --- cursor control: smooth, map, move ---------------
                    sx = smooth_coordinates(float(fingertip[0]), smoothed[0])
                    sy = smooth_coordinates(float(fingertip[1]), smoothed[1])
                    smoothed = (sx, sy)
                    screen_xy = map_to_screen(
                        sx, sy, frame_w, frame_h, screen_w, screen_h, MARGIN
                    )
                    if args.debug:
                        smoothed_trail.append((int(sx), int(sy)))

                    # --- gesture classification + actions ----------------
                    gesture = detect_gestures(landmarks, frame_w, frame_h)

                    # Freeze the cursor while a click-pinch is being made:
                    # the fingers slide together across the frame, and
                    # moving the cursor during that would drag the pointer
                    # away from the target just before the click fires.
                    if gesture not in ("left_click", "right_click"):
                        move_cursor(*screen_xy)
                        last_screen = screen_xy

                    now = time.perf_counter()

                    if gesture in ("left_click", "right_click"):
                        # Green halo on the thumb tip = "click ready".
                        thumb_px = get_landmark_px(
                            landmarks, 4, frame_w, frame_h
                        )
                        cv2.circle(frame, thumb_px, 16, GREEN, 2)

                        if now - click_at >= CLICK_COOLDOWN:
                            button = (
                                "left" if gesture == "left_click" else "right"
                            )
                            perform_click(button)
                            click_at = now
                            banner = f"{button.upper()} CLICK"
                            status += f" | {banner}"

                    elif gesture == "scroll":
                        status += " | SCROLL (ready)"
                        # Anchor-based scrolling: after the pinch starts,
                        # each SCROLL_STEP_PX of vertical travel scrolls
                        # once, then re-anchors. Moving the pinched fingers
                        # UP scrolls up, DOWN scrolls down.
                        if now - scroll_at >= CLICK_COOLDOWN:
                            if anchor_y is None:
                                anchor_y = float(fingertip[1])
                            elif fingertip[1] < anchor_y - SCROLL_STEP_PX:
                                perform_scroll(+1)
                                scroll_at = now
                                anchor_y = float(fingertip[1])
                            elif fingertip[1] > anchor_y + SCROLL_STEP_PX:
                                perform_scroll(-1)
                                scroll_at = now
                                anchor_y = float(fingertip[1])

            # --- overlays -------------------------------------------------
            fps = 1.0 / (loop_start - frame_start) if loop_start > frame_start else 0.0
            frame_start = loop_start
            draw_hud(frame, fps, last_screen, status, frame_w, frame_h)
            if banner:
                draw_banner(frame, banner, frame_w)
            if args.debug:
                draw_debug_overlay(frame, raw_trail, smoothed_trail)

            cv2.imshow("Hand Gesture Mouse", frame)

            # Throttle to target FPS (5 FPS) to reduce CPU usage
            elapsed = time.perf_counter() - loop_start
            if elapsed < target_frame_time:
                time.sleep(target_frame_time - elapsed)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 'q' or ESC (27)
                print("[exit] Quit key pressed.")
                break

    except KeyboardInterrupt:
        print("\n[exit] Interrupted by user (Ctrl+C).")
    finally:
        # Always release hardware, close MediaPipe, kill windows and any
        # active pressed mouse button so pyautogui is never left stuck.
        try:
            pyautogui.mouseUp()
        except Exception:  # noqa: BLE001
            pass  # nothing was ever pressed — safe to ignore
        cap.release()
        hands.close()
        cv2.destroyAllWindows()
        run_seconds = time.perf_counter() - session_t0
        avg_fps = frame_no / run_seconds if run_seconds > 0 else 0.0
        print(
            f"[init] Camera & tracker released. "
            f"(showed {frame_no} frames in {run_seconds:.1f}s ≈ {avg_fps:.1f} FPS)"
        )


if __name__ == "__main__":
    main()
