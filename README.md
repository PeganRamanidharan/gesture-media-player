# Gesture Media Player

A video player you control with hand gestures through your webcam. It uses MediaPipe to find 21 points on the hand and simple geometry on those points to decide which gesture you are making.

Course project for Signals & Systems (AELL1205).

## Gestures

| Gesture | Action |
|---|---|
| Open palm | Play / pause |
| Closed fist | Mute / unmute |
| Shaka (thumb and pinky) | Volume up |
| ILY sign (thumb, index, pinky) | Volume down |
| OK sign | Forward 10 s |
| L sign | Back 10 s |
| V sign | Next video |
| Pointing | Previous video |

## How it works

1. OpenCV reads each webcam frame and mirrors it.
2. MediaPipe's hand landmarker returns 21 landmarks.
3. Each finger counts as up or down by comparing its tip with its knuckle.
4. A 0.9 s cooldown stops one gesture from firing repeatedly.

Video frames are drawn with OpenCV. Audio plays in a separate `ffplay` process.

## Run it

You need Python, a webcam and FFmpeg (for `ffplay`).

```bash
pip install -r requirements.txt
python gesture_control.py
```

Put a few `.mp4` files in the same folder first. The hand landmark model (about 8 MB) downloads automatically on the first run.

Keyboard: Space play/pause, M mute, N/P next/previous, Q quit.
