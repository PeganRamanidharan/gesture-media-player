"""
Gesture Media Player
Author: Pegan Ramanidharan

Control video playback using hand gestures detected via your webcam.

Gesture Reference:
------------------
Open Palm    (all 5 fingers up)               → Play / Pause
Closed Fist  (all fingers folded)             → Mute / Unmute
Shaka        (thumb + pinky up)               → Volume Up
ILY Sign     (thumb + index + pinky up)       → Volume Down
OK Sign      (index tip touching thumb tip)   → Forward 10s
L Sign       (index up + thumb sideways)      → Backward 10s
V Sign       (index + middle up)              → Next Video
Pointing     (index finger only)              → Previous Video
"""

import cv2
import numpy as np
import time
import urllib.request
import os
import sys
import glob
import threading
import subprocess
import math
from collections import deque


# ---------------------------------------------------------------------------
# App Settings
# ---------------------------------------------------------------------------

CAMERA_INDEX     = 0      # which webcam to use
COOLDOWN_SECONDS = 0.9    # minimum time between gesture triggers
SWIPE_BUFFER     = 14     # frames to buffer for swipe detection
SWIPE_THRESHOLD  = 70     # pixels of horizontal movement to count as swipe

# Window layout dimensions (pixels)
VIDEO_W  = 900
VIDEO_H  = 540
CAM_W    = 320
CAM_H    = 180
SIDEBAR_W = 280
CONTROLS_H = 90
WINDOW_W = VIDEO_W + SIDEBAR_W
WINDOW_H = VIDEO_H

# MediaPipe model
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
VIDEO_DIR  = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Color Palette (OpenCV uses BGR, not RGB)
# ---------------------------------------------------------------------------

COLOR_BG           = (10,  10,  14)    # near-black background
COLOR_PANEL        = (18,  18,  24)    # card / panel background
COLOR_PANEL_LIGHT  = (26,  26,  34)    # slightly lighter panel
COLOR_BORDER       = (45,  45,  58)    # subtle divider lines
COLOR_GREEN        = (120, 220, 80)    # lime green — primary accent
COLOR_BLUE         = (60,  180, 255)   # sky blue — secondary accent
COLOR_DIM          = (70,  70,  90)    # muted / dimmed text
COLOR_TEXT         = (210, 215, 220)   # normal body text
COLOR_TEXT_BRIGHT  = (245, 248, 252)   # headings / highlighted text
COLOR_PROGRESS_BG  = (40,  40,  52)    # progress bar track
COLOR_RED          = (60,  60,  200)   # warning / mute indicator
COLOR_GOLD         = (40,  180, 215)   # volume display

FONT       = cv2.FONT_HERSHEY_SIMPLEX
SIZE_SMALL  = 0.38
SIZE_MEDIUM = 0.50
SIZE_LARGE  = 0.70


# ---------------------------------------------------------------------------
# Download the MediaPipe Hand Landmarker model if it's missing
# ---------------------------------------------------------------------------

def ensure_model_exists():
    if os.path.exists(MODEL_PATH):
        return

    print("[INFO] Downloading hand_landmarker.task (~8 MB)...")
    try:
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = downloaded * 100 // total_size if total_size > 0 else 0
            print(f"\r  {percent}%  ({downloaded // 1024} KB)", end="", flush=True)

        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=show_progress)
        print(f"\n[INFO] Model saved to: {MODEL_PATH}")

    except Exception as error:
        print(f"\n[ERROR] Download failed: {error}")
        print(f"[HELP]  Download manually from:\n  {MODEL_URL}")
        print(f"        Save it as: {MODEL_PATH}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Set up the MediaPipe hand landmarker
# ---------------------------------------------------------------------------

def create_hand_landmarker():
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker, HandLandmarkerOptions
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionTaskRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.9,
        min_hand_presence_confidence=0.9,
        min_tracking_confidence=0.9,
    )
    return HandLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# Hand landmark indices (MediaPipe's 21-point hand model)
# ---------------------------------------------------------------------------

WRIST      = 0
THUMB_TIP  = 4;  THUMB_MCP  = 2
INDEX_TIP  = 8;  INDEX_MCP  = 5
MIDDLE_TIP = 12; MIDDLE_MCP = 9
RING_TIP   = 16; RING_MCP   = 13
PINKY_TIP  = 20; PINKY_MCP  = 17

# Pairs of landmark indices that form the hand skeleton lines
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# ---------------------------------------------------------------------------
# Gesture Recognition
#
# Each gesture requires ALL fingers to be in a definite state (clearly up
# or clearly down). If any finger is ambiguous, the gesture is rejected.
# This prevents false triggers from partial hand shapes.
# ---------------------------------------------------------------------------

FINGER_MARGIN = 0.03   # how far a fingertip must be above its knuckle to count as "up"
THUMB_MARGIN  = 0.03   # how far the thumb tip must be to the side to count as "out"


def is_finger_up(landmarks, tip_idx, mcp_idx):
    """Returns True if the finger is clearly extended upward."""
    return landmarks[tip_idx].y < landmarks[mcp_idx].y - FINGER_MARGIN


def is_finger_down(landmarks, tip_idx, mcp_idx):
    """Returns True if the finger is clearly folded down (or ambiguous — treated as down)."""
    return landmarks[tip_idx].y > landmarks[mcp_idx].y - FINGER_MARGIN


def is_thumb_out(landmarks):
    """Returns True if the thumb is extended sideways (pointing left in mirrored view)."""
    return landmarks[THUMB_TIP].x < landmarks[THUMB_MCP].x - THUMB_MARGIN


def is_thumb_in(landmarks):
    """Returns True if the thumb is tucked in toward the palm."""
    return landmarks[THUMB_TIP].x > landmarks[THUMB_MCP].x - THUMB_MARGIN


def count_extended_fingers(landmarks):
    count = 1 if is_thumb_out(landmarks) else 0
    for tip, mcp in [
        (INDEX_TIP, INDEX_MCP),
        (MIDDLE_TIP, MIDDLE_MCP),
        (RING_TIP, RING_MCP),
        (PINKY_TIP, PINKY_MCP),
    ]:
        if is_finger_up(landmarks, tip, mcp):
            count += 1
    return count


def is_open_palm(lm):
    """All five fingers clearly extended."""
    return (
        is_thumb_out(lm)
        and is_finger_up(lm, INDEX_TIP,  INDEX_MCP)
        and is_finger_up(lm, MIDDLE_TIP, MIDDLE_MCP)
        and is_finger_up(lm, RING_TIP,   RING_MCP)
        and is_finger_up(lm, PINKY_TIP,  PINKY_MCP)
    )


def is_closed_fist(lm):
    """All five fingers clearly folded into the palm."""
    return (
        is_thumb_in(lm)
        and is_finger_down(lm, INDEX_TIP,  INDEX_MCP)
        and is_finger_down(lm, MIDDLE_TIP, MIDDLE_MCP)
        and is_finger_down(lm, RING_TIP,   RING_MCP)
        and is_finger_down(lm, PINKY_TIP,  PINKY_MCP)
    )


def is_shaka(lm):
    """Shaka (hang loose): thumb out + pinky up, middle three fingers folded."""
    return (
        is_thumb_out(lm)
        and is_finger_down(lm, INDEX_TIP,  INDEX_MCP)
        and is_finger_down(lm, MIDDLE_TIP, MIDDLE_MCP)
        and is_finger_down(lm, RING_TIP,   RING_MCP)
        and is_finger_up(lm,   PINKY_TIP,  PINKY_MCP)
    )


def is_ily_sign(lm):
    """ILY (I Love You): thumb + index + pinky up, middle + ring folded."""
    return (
        is_thumb_out(lm)
        and is_finger_up(lm,   INDEX_TIP,  INDEX_MCP)
        and is_finger_down(lm, MIDDLE_TIP, MIDDLE_MCP)
        and is_finger_down(lm, RING_TIP,   RING_MCP)
        and is_finger_up(lm,   PINKY_TIP,  PINKY_MCP)
    )


def is_ok_sign(lm):
    """OK sign: index tip pinched against thumb tip, other three fingers up."""
    dx = lm[INDEX_TIP].x - lm[THUMB_TIP].x
    dy = lm[INDEX_TIP].y - lm[THUMB_TIP].y
    tips_touching = (dx * dx + dy * dy) ** 0.5 < 0.07

    return (
        tips_touching
        and is_finger_up(lm, MIDDLE_TIP, MIDDLE_MCP)
        and is_finger_up(lm, RING_TIP,   RING_MCP)
        and is_finger_up(lm, PINKY_TIP,  PINKY_MCP)
    )


def is_l_sign(lm):
    """L shape: thumb out sideways + index pointing up, other three down."""
    return (
        is_thumb_out(lm)
        and is_finger_up(lm,   INDEX_TIP,  INDEX_MCP)
        and is_finger_down(lm, MIDDLE_TIP, MIDDLE_MCP)
        and is_finger_down(lm, RING_TIP,   RING_MCP)
        and is_finger_down(lm, PINKY_TIP,  PINKY_MCP)
    )


def is_v_sign(lm):
    """Peace / V sign: index + middle up, ring + pinky down, thumb tucked."""
    return (
        is_thumb_in(lm)
        and is_finger_up(lm,   INDEX_TIP,  INDEX_MCP)
        and is_finger_up(lm,   MIDDLE_TIP, MIDDLE_MCP)
        and is_finger_down(lm, RING_TIP,   RING_MCP)
        and is_finger_down(lm, PINKY_TIP,  PINKY_MCP)
    )


def is_pointing(lm):
    """Pointing: only index finger extended, thumb tucked, others down."""
    return (
        is_thumb_in(lm)
        and is_finger_up(lm,   INDEX_TIP,  INDEX_MCP)
        and is_finger_down(lm, MIDDLE_TIP, MIDDLE_MCP)
        and is_finger_down(lm, RING_TIP,   RING_MCP)
        and is_finger_down(lm, PINKY_TIP,  PINKY_MCP)
    )


def classify_gesture(landmarks, hand_x=None, fist_history=None):
    """
    Identify which gesture is being made.
    Returns (gesture_name, action_label) or (None, None) if unrecognized.

    Order matters: more specific checks (OK, L) run before similar ones (V, Pointing).
    """
    if is_ok_sign(landmarks):    return "OK SIGN",     "Forward 10s"
    if is_l_sign(landmarks):     return "L SIGN",      "Backward 10s"
    if is_open_palm(landmarks):  return "OPEN PALM",   "Play / Pause"
    if is_closed_fist(landmarks): return "CLOSED FIST", "Mute / Unmute"
    if is_ily_sign(landmarks):   return "ILY SIGN",    "Volume Down"
    if is_shaka(landmarks):      return "SHAKA",       "Volume Up"
    if is_v_sign(landmarks):     return "V SIGN",      "Next Video"
    if is_pointing(landmarks):   return "POINTING",    "Prev Video"
    return None, None


# ---------------------------------------------------------------------------
# Audio Player (uses ffplay as a subprocess for audio output)
# ---------------------------------------------------------------------------

class AudioPlayer:
    def __init__(self):
        self._process = None
        self._muted   = False
        self._volume  = 80       # 0–100
        self._current_path = None
        self._lock = threading.Lock()

    def _stop_process(self):
        """Kill the current ffplay process if it's running."""
        if self._process and self._process.poll() is None:
            try:
                self._process.terminate()
                self._process.wait(timeout=1)
            except Exception:
                pass
        self._process = None

    def play(self, file_path, seek_to=0.0):
        """Start playing a file, optionally seeking to a position in seconds."""
        with self._lock:
            self._stop_process()
            self._current_path = file_path

            if self._muted:
                return

            cmd = [
                "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
                "-ss", str(seek_to),
                "-volume", str(max(0, min(100, self._volume))),
                file_path,
            ]
            try:
                self._process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    preexec_fn=os.setsid if hasattr(os, "setsid") else None,
                )
            except Exception as e:
                print(f"[AUDIO] Could not start playback: {e}")

    def stop(self):
        with self._lock:
            self._stop_process()

    def seek(self, file_path, position):
        """Jump to a new position in the current file."""
        self.play(file_path, seek_to=position)

    def toggle_mute(self):
        """Toggle mute on/off. Returns the new muted state."""
        self._muted = not self._muted
        if self._muted:
            with self._lock:
                self._stop_process()
        elif self._current_path:
            self.play(self._current_path, seek_to=0)
        return self._muted

    def volume_up(self):
        self._volume = min(100, self._volume + 10)
        print(f"[AUDIO] Volume: {self._volume}%")

    def volume_down(self):
        self._volume = max(0, self._volume - 10)
        print(f"[AUDIO] Volume: {self._volume}%")

    @property
    def muted(self):
        return self._muted

    @property
    def volume(self):
        return self._volume


# ---------------------------------------------------------------------------
# Drawing Helpers
# ---------------------------------------------------------------------------

def draw_rounded_rect(image, x1, y1, x2, y2, color, radius=8, thickness=-1, alpha=1.0):
    """Draw a filled or outlined rounded rectangle, with optional transparency."""
    if alpha < 1.0:
        overlay = image.copy()
        _draw_rounded_rect_solid(overlay, x1, y1, x2, y2, color, radius, thickness)
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    else:
        _draw_rounded_rect_solid(image, x1, y1, x2, y2, color, radius, thickness)


def _draw_rounded_rect_solid(image, x1, y1, x2, y2, color, radius, thickness):
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    if thickness == -1:
        # Filled
        cv2.rectangle(image, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(image, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(image, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(image, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(image, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(image, (x2 - r, y2 - r), r, color, -1)
    else:
        # Outlined
        cv2.line(image, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(image, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(image, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(image, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(image, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(image, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(image, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, thickness)
        cv2.ellipse(image, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, thickness)


def draw_text_centered(image, text, cx, cy, scale, color, thickness=1):
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(image, text, (cx - w // 2, cy + h // 2), FONT, scale, color, thickness, cv2.LINE_AA)


def draw_text(image, text, x, y, scale, color, thickness=1):
    cv2.putText(image, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Control Bar Icons
# ---------------------------------------------------------------------------

def draw_icon_play(image, cx, cy, size, color):
    pts = np.array([[cx - size // 2, cy - size], [cx - size // 2, cy + size], [cx + size, cy]], np.int32)
    cv2.fillPoly(image, [pts], color)


def draw_icon_pause(image, cx, cy, size, color):
    bar_w = max(2, size // 3)
    cv2.rectangle(image, (cx - size + 2, cy - size), (cx - size + 2 + bar_w, cy + size), color, -1)
    cv2.rectangle(image, (cx + 2, cy - size), (cx + 2 + bar_w, cy + size), color, -1)


def draw_icon_prev(image, cx, cy, size, color):
    cv2.rectangle(image, (cx - size - 2, cy - size), (cx - size + 2, cy + size), color, -1)
    pts = np.array([[cx + size // 2, cy - size], [cx + size // 2, cy + size], [cx - size // 2, cy]], np.int32)
    cv2.fillPoly(image, [pts], color)


def draw_icon_next(image, cx, cy, size, color):
    cv2.rectangle(image, (cx + size, cy - size), (cx + size + 4, cy + size), color, -1)
    pts = np.array([[cx - size // 2, cy - size], [cx - size // 2, cy + size], [cx + size // 2, cy]], np.int32)
    cv2.fillPoly(image, [pts], color)


def draw_icon_mute(image, cx, cy, size, color):
    pts = np.array([
        [cx - size, cy - size // 2], [cx - size // 3, cy - size // 2],
        [cx + size // 3, cy - size], [cx + size // 3, cy + size],
        [cx - size // 3, cy + size // 2], [cx - size, cy + size // 2],
    ], np.int32)
    cv2.fillPoly(image, [pts], color)
    s = size // 2
    cv2.line(image, (cx + size // 2, cy - s), (cx + size, cy + s), color, 2)
    cv2.line(image, (cx + size, cy - s), (cx + size // 2, cy + s), color, 2)


def draw_icon_unmute(image, cx, cy, size, color):
    pts = np.array([
        [cx - size, cy - size // 2], [cx - size // 3, cy - size // 2],
        [cx + size // 3, cy - size], [cx + size // 3, cy + size],
        [cx - size // 3, cy + size // 2], [cx - size, cy + size // 2],
    ], np.int32)
    cv2.fillPoly(image, [pts], color)
    for arc_r in [size // 3, size // 2]:
        cv2.ellipse(image, (cx + size // 3, cy), (arc_r, arc_r), 0, -50, 50, color, 1, cv2.LINE_AA)


def draw_icon_hand(image, cx, cy, size, color):
    """Simple open-palm hand icon using line art."""
    cv2.circle(image, (cx, cy + size // 4), size // 3, color, 1, cv2.LINE_AA)
    finger_offsets = [
        (-size // 2, -size),
        (-size // 4, -int(size * 1.2)),
        (0, -int(size * 1.3)),
        (size // 4, -int(size * 1.2)),
        (size // 2, -size // 2),
    ]
    for ox, oy in finger_offsets:
        cv2.line(image, (cx, cy + size // 4), (cx + ox, cy + oy), color, 1, cv2.LINE_AA)
        cv2.circle(image, (cx + ox, cy + oy), 2, color, -1)


# ---------------------------------------------------------------------------
# Sidebar Gesture Icons (small symbolic representations for the legend)
# ---------------------------------------------------------------------------

def draw_gesture_icon(image, gesture_name, cx, cy, size, color):
    """Draw a tiny gesture illustration for the sidebar legend."""
    if gesture_name == "Open Palm":
        draw_icon_hand(image, cx, cy, size, color)

    elif gesture_name == "Closed Fist":
        draw_rounded_rect(image, cx - size, cy - size + 4, cx + size, cy + size, color, radius=4)

    elif gesture_name == "ILY Sign":
        # thumb, index, and pinky up
        cv2.line(image, (cx, cy), (cx - size, cy - size // 2), color, 2, cv2.LINE_AA)
        cv2.line(image, (cx, cy), (cx - size // 3, cy - size), color, 2, cv2.LINE_AA)
        cv2.line(image, (cx, cy), (cx + size // 2, cy - size), color, 2, cv2.LINE_AA)
        for pt in [(cx - size, cy - size // 2), (cx - size // 3, cy - size), (cx + size // 2, cy - size)]:
            cv2.circle(image, pt, 2, color, -1)

    elif gesture_name == "Shaka":
        # thumb out + pinky up
        cv2.line(image, (cx, cy), (cx - size, cy), color, 2, cv2.LINE_AA)
        cv2.line(image, (cx, cy), (cx + size // 3, cy - size), color, 2, cv2.LINE_AA)
        cv2.circle(image, (cx - size, cy), 2, color, -1)
        cv2.circle(image, (cx + size // 3, cy - size), 2, color, -1)

    elif gesture_name == "OK Sign":
        # circle formed by index + thumb, three fingers up
        cv2.circle(image, (cx - size // 2, cy + size // 3), size // 2, color, 1, cv2.LINE_AA)
        cv2.line(image, (cx, cy), (cx + size // 3, cy - size), color, 2, cv2.LINE_AA)
        cv2.line(image, (cx + size // 2, cy), (cx + size // 2 + size // 4, cy - size), color, 2, cv2.LINE_AA)
        cv2.line(image, (cx + size, cy), (cx + size, cy - size + size // 3), color, 2, cv2.LINE_AA)

    elif gesture_name == "L Sign":
        # L shape: index up, thumb pointing left
        cv2.line(image, (cx, cy), (cx, cy - size), color, 2, cv2.LINE_AA)
        cv2.line(image, (cx, cy), (cx - size, cy), color, 2, cv2.LINE_AA)
        cv2.circle(image, (cx, cy - size), 2, color, -1)
        cv2.circle(image, (cx - size, cy), 2, color, -1)

    elif gesture_name == "V Sign":
        # two fingers spread up
        cv2.line(image, (cx - size // 3, cy), (cx - size // 2, cy - size), color, 2, cv2.LINE_AA)
        cv2.line(image, (cx + size // 3, cy), (cx + size // 2, cy - size), color, 2, cv2.LINE_AA)
        cv2.circle(image, (cx - size // 2, cy - size), 2, color, -1)
        cv2.circle(image, (cx + size // 2, cy - size), 2, color, -1)

    elif gesture_name == "Pointing":
        # single finger
        cv2.line(image, (cx, cy), (cx, cy - size), color, 2, cv2.LINE_AA)
        cv2.circle(image, (cx, cy - size), 2, color, -1)


# ---------------------------------------------------------------------------
# Animated Waveform (for the "now playing" indicator)
# ---------------------------------------------------------------------------

def draw_waveform(image, x, y, width, height, is_playing, color):
    """Draw an animated bar waveform. Bars animate when playing, stay flat when paused."""
    num_bars = 7
    bar_w = max(2, width // (num_bars * 2))
    t = time.time()

    for i in range(num_bars):
        bx = x + i * (bar_w * 2)
        amplitude = 0.3 + 0.7 * abs(math.sin(t * 3 + i * 0.9)) if is_playing else 0.2
        bar_h = int(height * amplitude)
        bar_y = y + (height - bar_h)
        draw_rounded_rect(image, bx, bar_y, bx + bar_w, y + height, color, radius=1)


# ---------------------------------------------------------------------------
# Draw Hand Skeleton Overlay on Camera Feed
# ---------------------------------------------------------------------------

def draw_hand_skeleton(frame, landmarks, frame_w, frame_h):
    """Draw the hand skeleton (bones + joint dots) onto the camera preview."""
    points = [(int(lm.x * frame_w), int(lm.y * frame_h)) for lm in landmarks]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], COLOR_GREEN, 2, cv2.LINE_AA)

    fingertip_indices = {4, 8, 12, 16, 20}
    for i, (px, py) in enumerate(points):
        is_tip = i in fingertip_indices
        radius = 5 if is_tip else 3
        color = COLOR_BLUE if is_tip else COLOR_GREEN
        cv2.circle(frame, (px, py), radius, color, -1)


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def fit_frame_to_area(frame, target_w, target_h):
    """Scale a video frame to fit within the target area, letterboxed."""
    fh, fw = frame.shape[:2]
    scale = min(target_w / fw, target_h / fh)
    new_w, new_h = int(fw * scale), int(fh * scale)
    resized = cv2.resize(frame, (new_w, new_h))

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized
    return canvas


def format_time(seconds):
    """Convert seconds to MM:SS string."""
    s = int(max(0, seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def find_video_files(directory):
    """Return a sorted list of video files in the given directory."""
    files = []
    for ext in ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.avi", "*.mkv", "*.webm"):
        files.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(set(files))


# ---------------------------------------------------------------------------
# Gesture reference data (used to build the sidebar legend)
# ---------------------------------------------------------------------------

GESTURE_MAP = [
    ("Open Palm",   "Play / Pause"),
    ("Closed Fist", "Mute / Unmute"),
    ("Shaka",       "Volume Up"),
    ("ILY Sign",    "Volume Down"),
    ("OK Sign",     "Forward 10s"),
    ("L Sign",      "Backward 10s"),
    ("V Sign",      "Next Video"),
    ("Pointing",    "Prev Video"),
]


# ---------------------------------------------------------------------------
# Build the Full UI Frame
# ---------------------------------------------------------------------------

def build_ui_frame(video_frame, camera_frame, state):
    """
    Compose the complete UI by combining the video, camera inset,
    controls bar, and sidebar onto a single canvas.
    """
    canvas = np.full((WINDOW_H, WINDOW_W, 3), COLOR_BG, dtype=np.uint8)

    # --- Video area (left side, above controls bar) ---
    video_area_h = VIDEO_H - CONTROLS_H

    if video_frame is not None:
        video_panel = fit_frame_to_area(video_frame, VIDEO_W, video_area_h)
    else:
        video_panel = np.full((video_area_h, VIDEO_W, 3), COLOR_PANEL, dtype=np.uint8)
        draw_text_centered(video_panel, "No video loaded", VIDEO_W // 2, video_area_h // 2, SIZE_MEDIUM, COLOR_DIM)

    canvas[:video_area_h, :VIDEO_W] = video_panel

    # Gradient fade at the top so the title text is readable
    for row in range(50):
        fade = 0.5 * (1 - row / 50)
        canvas[row, :VIDEO_W] = (canvas[row, :VIDEO_W] * (1 - fade) + np.array(COLOR_BG) * fade).astype(np.uint8)

    # Video title overlay
    if state["video_name"]:
        title = state["video_name"]
        if len(title) > 52:
            title = title[:50] + ".."
        draw_text(canvas, title, 18, 28, SIZE_MEDIUM, COLOR_TEXT_BRIGHT)

    # Gesture badge (shown in center of video for ~1.8 seconds after a gesture)
    if state["gesture_name"]:
        badge = state["gesture_name"] + "  ->  " + state["gesture_action"]
        (bw, bh), _ = cv2.getTextSize(badge, FONT, SIZE_LARGE, 2)
        bx = (VIDEO_W - bw) // 2
        by = video_area_h // 2 + 20

        draw_rounded_rect(canvas, bx - 20, by - bh - 16, bx + bw + 20, by + 14, COLOR_GREEN, radius=10, alpha=0.18)
        draw_rounded_rect(canvas, bx - 16, by - bh - 12, bx + bw + 16, by + 10, (18, 22, 18), radius=8, alpha=0.85)
        draw_rounded_rect(canvas, bx - 16, by - bh - 12, bx + bw + 16, by + 10, COLOR_GREEN, radius=8, thickness=1)
        cv2.putText(canvas, badge, (bx, by), FONT, SIZE_LARGE, COLOR_GREEN, 2, cv2.LINE_AA)

    # Camera preview inset (bottom-left of the video area)
    cam_y = video_area_h - CAM_H - 14
    if camera_frame is not None:
        cam_small = fit_frame_to_area(camera_frame, CAM_W, CAM_H)
        draw_rounded_rect(canvas, 10, cam_y - 2, 12 + CAM_W + 2, cam_y + CAM_H + 2, COLOR_GREEN, radius=6, thickness=1)
        canvas[cam_y:cam_y + CAM_H, 12:12 + CAM_W] = cam_small
        draw_text(canvas, "CAM", 16, cam_y + 12, SIZE_SMALL, COLOR_GREEN)

    # --- Controls bar (below the video) ---
    bar_top = VIDEO_H - CONTROLS_H
    draw_rounded_rect(canvas, 0, bar_top, VIDEO_W, WINDOW_H, COLOR_PANEL, radius=0)
    cv2.line(canvas, (0, bar_top), (VIDEO_W, bar_top), COLOR_BORDER, 1)

    # Progress bar
    pb_x, pb_y = 16, bar_top + 12
    pb_w, pb_h = VIDEO_W - 32, 4
    draw_rounded_rect(canvas, pb_x, pb_y, pb_x + pb_w, pb_y + pb_h, COLOR_PROGRESS_BG, radius=2)

    if state["duration"] > 0:
        progress = max(0.0, min(1.0, state["position"] / state["duration"]))
        filled_w = int(pb_w * progress)
        if filled_w > 0:
            draw_rounded_rect(canvas, pb_x, pb_y, pb_x + filled_w, pb_y + pb_h, COLOR_GREEN, radius=2)
        cv2.circle(canvas, (pb_x + filled_w, pb_y + pb_h // 2), 6, COLOR_GREEN, -1)

    # Time stamps
    draw_text(canvas, format_time(state["position"]), pb_x, bar_top + 32, SIZE_SMALL, COLOR_DIM)
    dur_label = format_time(state["duration"])
    (dw, _), _ = cv2.getTextSize(dur_label, FONT, SIZE_SMALL, 1)
    draw_text(canvas, dur_label, pb_x + pb_w - dw, bar_top + 32, SIZE_SMALL, COLOR_DIM)

    # Playback control icons
    ctrl_y = bar_top + 60
    mid_x  = VIDEO_W // 2

    draw_icon_prev(canvas, mid_x - 80, ctrl_y, 10, COLOR_TEXT)

    if state["paused"]:
        draw_icon_play(canvas, mid_x, ctrl_y, 12, COLOR_GREEN)
    else:
        draw_icon_pause(canvas, mid_x, ctrl_y, 10, COLOR_GREEN)

    draw_icon_next(canvas, mid_x + 80, ctrl_y, 10, COLOR_TEXT)

    # Volume display
    vol_x = mid_x + 160
    if state["muted"]:
        draw_icon_mute(canvas, vol_x, ctrl_y, 9, COLOR_RED)
        draw_text(canvas, "MUTED", vol_x + 16, ctrl_y + 4, SIZE_SMALL, COLOR_RED)
    else:
        draw_icon_unmute(canvas, vol_x, ctrl_y, 9, COLOR_GOLD)
        draw_text(canvas, f"{state['volume']}%", vol_x + 16, ctrl_y + 4, SIZE_SMALL, COLOR_GOLD)

    # FPS counter
    draw_text(canvas, f"FPS {state['fps']:.0f}", 16, ctrl_y + 4, SIZE_SMALL, COLOR_DIM)

    # --- Right sidebar ---
    sx = VIDEO_W
    canvas[:, sx:] = COLOR_PANEL
    cv2.line(canvas, (sx, 0), (sx, WINDOW_H), COLOR_BORDER, 1)

    # Sidebar header
    draw_rounded_rect(canvas, sx, 0, WINDOW_W, 52, COLOR_PANEL_LIGHT, radius=0)
    cv2.line(canvas, (sx, 52), (WINDOW_W, 52), COLOR_BORDER, 1)
    draw_text_centered(canvas, "GESTURE CONTROL", sx + SIDEBAR_W // 2, 26, SIZE_MEDIUM, COLOR_TEXT_BRIGHT)

    # Gesture legend
    gy = 68
    draw_text(canvas, "GESTURES", sx + 14, gy, SIZE_SMALL, COLOR_DIM)
    gy += 14
    cv2.line(canvas, (sx + 10, gy), (WINDOW_W - 10, gy), COLOR_BORDER, 1)
    gy += 12

    for gesture_name, action_label in GESTURE_MAP:
        is_active = (
            state["gesture_name"]
            and gesture_name.upper().replace(" ", "_") in state["gesture_name"].replace(" ", "_")
        )

        if is_active:
            draw_rounded_rect(canvas, sx + 6, gy - 10, WINDOW_W - 6, gy + 22, (25, 35, 20), radius=4)

        icon_color  = COLOR_GREEN if is_active else COLOR_DIM
        name_color  = COLOR_GREEN if is_active else COLOR_TEXT
        action_color = COLOR_BLUE if is_active else COLOR_DIM

        draw_gesture_icon(canvas, gesture_name, sx + 24, gy + 6, 8, icon_color)
        draw_text(canvas, gesture_name,  sx + 42, gy + 5,  SIZE_SMALL, name_color)
        draw_text(canvas, action_label,  sx + 42, gy + 17, SIZE_SMALL, action_color)
        gy += 36

    # Playlist section
    cv2.line(canvas, (sx + 10, gy + 4), (WINDOW_W - 10, gy + 4), COLOR_BORDER, 1)
    gy += 16
    draw_text(canvas, "PLAYLIST", sx + 14, gy, SIZE_SMALL, COLOR_DIM)
    gy += 14
    cv2.line(canvas, (sx + 10, gy), (WINDOW_W - 10, gy), COLOR_BORDER, 1)
    gy += 10

    videos = state["videos"]
    if videos:
        max_visible = min(6, (WINDOW_H - gy - 60) // 28)
        start_idx   = max(0, state["vid_idx"] - max_visible // 2)
        end_idx     = min(len(videos), start_idx + max_visible)

        for i in range(start_idx, end_idx):
            file_name = os.path.splitext(os.path.basename(videos[i]))[0]
            if len(file_name) > 22:
                file_name = file_name[:20] + ".."

            is_current = (i == state["vid_idx"])
            row_y = gy + (i - start_idx) * 28

            if is_current:
                draw_rounded_rect(canvas, sx + 6, row_y - 2, WINDOW_W - 6, row_y + 22, COLOR_PANEL_LIGHT, radius=4)
                cv2.rectangle(canvas, (sx + 6, row_y - 2), (sx + 9, row_y + 22), COLOR_GREEN, -1)
                draw_waveform(canvas, sx + 14, row_y + 2, 20, 16, not state["paused"], COLOR_GREEN)
                draw_text(canvas, file_name, sx + 40, row_y + 14, SIZE_SMALL, COLOR_TEXT_BRIGHT)

                track_label = f"{i + 1}/{len(videos)}"
                (lw, _), _ = cv2.getTextSize(track_label, FONT, SIZE_SMALL, 1)
                draw_text(canvas, track_label, WINDOW_W - lw - 10, row_y + 14, SIZE_SMALL, COLOR_GREEN)
            else:
                draw_text(canvas, f"{i + 1}.", sx + 14, row_y + 14, SIZE_SMALL, COLOR_DIM)
                draw_text(canvas, file_name,   sx + 36, row_y + 14, SIZE_SMALL, COLOR_DIM)
    else:
        draw_text(canvas, "No videos found",     sx + 14, gy + 16, SIZE_SMALL, COLOR_DIM)
        draw_text(canvas, "Place MP4 files here", sx + 14, gy + 32, SIZE_SMALL, COLOR_DIM)

    # Keyboard shortcut hint at the bottom of the sidebar
    hint_y = WINDOW_H - 38
    cv2.line(canvas, (sx + 10, hint_y - 6), (WINDOW_W - 10, hint_y - 6), COLOR_BORDER, 1)
    draw_text_centered(canvas, "SPACE play  M mute",                        sx + SIDEBAR_W // 2, hint_y + 4,  SIZE_SMALL, COLOR_DIM)
    draw_text_centered(canvas, "Arrows: vol/seek  N/P next/prev  Q quit",   sx + SIDEBAR_W // 2, hint_y + 18, SIZE_SMALL, COLOR_DIM)

    return canvas


# ---------------------------------------------------------------------------
# Main Loop
# ---------------------------------------------------------------------------

def main():
    ensure_model_exists()

    videos      = find_video_files(VIDEO_DIR)
    current_idx = 0
    video_cap   = None
    is_paused   = True
    position    = 0.0
    duration    = 0.0
    last_frame  = None
    audio       = AudioPlayer()

    def open_video(index, seek_to=0.0):
        nonlocal video_cap, is_paused, position, duration, last_frame
        if video_cap:
            video_cap.release()
        if not videos:
            return

        path = videos[index]
        video_cap = cv2.VideoCapture(path)
        fps_v     = video_cap.get(cv2.CAP_PROP_FPS) or 25
        frames    = video_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration  = frames / fps_v if fps_v else 0
        position  = seek_to
        is_paused = False

        if seek_to > 0:
            video_cap.set(cv2.CAP_PROP_POS_MSEC, seek_to * 1000)

        audio.play(path, seek_to=seek_to)
        print(f"[PLAY] {os.path.basename(path)}")

    # Load the first video (paused)
    if videos:
        video_cap = cv2.VideoCapture(videos[0])
        fps_v     = video_cap.get(cv2.CAP_PROP_FPS) or 25
        frames    = video_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration  = frames / fps_v if fps_v else 0
        _, last_frame = video_cap.read()

    import mediapipe as mp
    landmarker = create_hand_landmarker()

    camera = cv2.VideoCapture(CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not camera.isOpened():
        print(f"[ERROR] Could not open camera {CAMERA_INDEX}.")
        return

    last_gesture_time = 0.0
    active_gesture    = None
    active_action     = None
    gesture_shown_at  = 0.0
    prev_frame_time   = time.time()

    WINDOW_NAME = "Gesture Media Player"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_W, WINDOW_H)

    def handle_gesture(gesture):
        """Apply the action corresponding to a detected gesture."""
        nonlocal current_idx, is_paused, position

        if gesture == "OPEN PALM":
            if not videos:
                return
            if is_paused:
                is_paused = False
                audio.play(videos[current_idx], seek_to=position)
            else:
                is_paused = True
                audio.stop()

        elif gesture == "CLOSED FIST":
            audio.toggle_mute()

        elif gesture == "SHAKA":
            audio.volume_up()

        elif gesture == "ILY SIGN":
            audio.volume_down()

        elif gesture == "OK SIGN":
            if not videos:
                return
            position = min(duration, position + 10)
            if video_cap:
                video_cap.set(cv2.CAP_PROP_POS_MSEC, position * 1000)
            if not is_paused:
                audio.seek(videos[current_idx], position)

        elif gesture in ("L SIGN", "THREE"):
            if not videos:
                return
            position = max(0, position - 10)
            if video_cap:
                video_cap.set(cv2.CAP_PROP_POS_MSEC, position * 1000)
            if not is_paused:
                audio.seek(videos[current_idx], position)

        elif gesture == "V SIGN":
            if not videos:
                return
            current_idx = (current_idx + 1) % len(videos)
            open_video(current_idx)

        elif gesture == "POINTING":
            if not videos:
                return
            current_idx = (current_idx - 1) % len(videos)
            open_video(current_idx)

    try:
        while True:
            now      = time.time()
            fps      = 1.0 / max(now - prev_frame_time, 1e-6)
            prev_frame_time = now

            # Advance the video by one frame
            if video_cap and not is_paused:
                ret, frame = video_cap.read()
                if ret:
                    last_frame = frame
                    position   = video_cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                else:
                    # End of file — move to next video
                    if videos:
                        current_idx = (current_idx + 1) % len(videos)
                        open_video(current_idx)

            # Read and analyze a camera frame
            cam_ok, cam_frame = camera.read()
            gesture_name = gesture_action = None

            if cam_ok:
                cam_frame = cv2.flip(cam_frame, 1)   # mirror for natural feel
                cam_h, cam_w = cam_frame.shape[:2]

                rgb_frame = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
                mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                try:
                    result = landmarker.detect(mp_image)
                except Exception:
                    result = None

                if result and result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    draw_hand_skeleton(cam_frame, landmarks, cam_w, cam_h)
                    gesture_name, gesture_action = classify_gesture(landmarks)

                    if gesture_name and (now - last_gesture_time >= COOLDOWN_SECONDS):
                        handle_gesture(gesture_name)
                        last_gesture_time = now
                        print(f"[ACTION] {gesture_name:<14} -> {gesture_action}")

            # Keep the gesture badge visible for 1.8 seconds after detection
            if gesture_name:
                active_gesture, active_action, gesture_shown_at = gesture_name, gesture_action, now
            elif now - gesture_shown_at > 1.8:
                active_gesture = active_action = None

            # Current video title
            video_title = ""
            if videos:
                video_title = os.path.splitext(os.path.basename(videos[current_idx]))[0]

            state = {
                "video_name":     video_title,
                "paused":         is_paused,
                "position":       position,
                "duration":       duration,
                "muted":          audio.muted,
                "volume":         audio.volume,
                "fps":            fps,
                "gesture_name":   active_gesture,
                "gesture_action": active_action,
                "videos":         videos,
                "vid_idx":        current_idx,
            }

            ui_frame = build_ui_frame(last_frame, cam_frame if cam_ok else None, state)

            try:
                cv2.imshow(WINDOW_NAME, ui_frame)
            except cv2.error:
                break

            try:
                key = cv2.waitKey(1) & 0xFF
            except cv2.error:
                break

            # Keyboard shortcuts
            if   key in (ord('q'), 27): break
            elif key == ord(' '):       handle_gesture("OPEN PALM")
            elif key == ord('m'):       handle_gesture("CLOSED FIST")
            elif key == 82:             handle_gesture("SHAKA")       # Up arrow    → volume up
            elif key == 84:             handle_gesture("ILY SIGN")    # Down arrow  → volume down
            elif key == 83:             handle_gesture("OK SIGN")     # Right arrow → forward 10s
            elif key == 81:             handle_gesture("THREE")       # Left arrow  → backward 10s
            elif key == ord('n'):       handle_gesture("V SIGN")
            elif key == ord('p'):       handle_gesture("POINTING")

            # Cap at ~60 FPS
            elapsed = time.time() - now
            wait    = max(0, 1 / 60 - elapsed)
            if wait > 0:
                time.sleep(wait)

    except KeyboardInterrupt:
        pass

    finally:
        print("\n[INFO] Shutting down...")
        audio.stop()
        if video_cap:
            video_cap.release()
        camera.release()
        landmarker.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print("[INFO] Done.")


if __name__ == "__main__":
    main()