"""
Hand Frame FX
=============
Hold both hands up (loose L, claw or open palm) like a director framing a
shot. The four fingertips define a free-form quadrilateral and a cinematic
effect appears ONLY inside that shape.

Bring your two hands CLOSE together to jump to the next effect, then spread
them back out to see the new look. Pinch just one hand and the shape becomes
a triangle.

Controls (while the window is focused):
  r       - start / stop recording a video (saved next to this script)
  space   - manually switch to the next effect
  q       - quit
  l       - toggle hand-landmark skeleton overlay (debug)

Run:
    pip install -r requirements.txt
    python3 handy_eff.py
"""

import argparse
import json

import cv2
import numpy as np
import mediapipe as mp

from app_config import AppConfig
from camera import find_available_cameras
from color_presets import get_palette, load_palette_file
from effect_presets import PRESETS
from effect_registry import EffectDefinition
from hand_geometry import hand_anchor
from recorder import start_recording
from session_store import load_session, save_session

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# --------------------------------------------------------------------------
# Color-mapping helpers (used to build stylised "duotone" / pop-art looks)
# --------------------------------------------------------------------------

def make_gradient_lut(stops):
    """Build a 256x1x3 BGR lookup table by interpolating between color stops.

    stops: list of (position 0..1, (B, G, R)) tuples, sorted by position.
    """
    stops = sorted(stops, key=lambda s: s[0])
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        if t <= stops[0][0]:
            lut[i, 0] = stops[0][1]
            continue
        if t >= stops[-1][0]:
            lut[i, 0] = stops[-1][1]
            continue
        for j in range(len(stops) - 1):
            p0, c0 = stops[j]
            p1, c1 = stops[j + 1]
            if p0 <= t <= p1:
                local_t = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
                lut[i, 0] = [c0[k] + (c1[k] - c0[k]) * local_t for k in range(3)]
                break
    return lut


# --------------------------------------------------------------------------
# Effects — 4 bold, share-worthy looks. Each takes a BGR patch, returns same.
# Kept vectorised / downscaled so they stay cheap on live video.
# --------------------------------------------------------------------------

EFFECT_WORK_RES = 420   # cap effect processing resolution so big shapes don't tank FPS


def _resize_for_work(patch, max_dim=EFFECT_WORK_RES):
    h, w = patch.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale >= 1.0:
        return patch, 1.0
    small = cv2.resize(patch, (max(1, int(w * scale)), max(1, int(h * scale))),
                        interpolation=cv2.INTER_AREA)
    return small, scale


def _upscale_back(small, target_shape):
    h, w = target_shape[:2]
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def fx_grid(patch):
    """Greyscale subject under a crisp technical grid (blueprint / reference look)."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.15, beta=8)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(out, 0.9, np.full_like(out, (60, 45, 30)), 0.1, 0)  # faint cool cast
    h, w = out.shape[:2]
    step = max(14, w // 18)
    minor, major = (150, 140, 130), (230, 225, 215)
    for k, x in enumerate(range(0, w, step)):
        cv2.line(out, (x, 0), (x, h), major if k % 4 == 0 else minor, 1, cv2.LINE_AA)
    for k, y in enumerate(range(0, h, step)):
        cv2.line(out, (0, y), (w, y), major if k % 4 == 0 else minor, 1, cv2.LINE_AA)
    return out


COMIC_LUT = make_gradient_lut([
    (0.00, (20, 0, 10)),      # near-black
    (0.30, (30, 20, 215)),    # bold red (BGR)
    (0.60, (30, 140, 255)),   # orange
    (0.80, (70, 235, 255)),   # yellow
    (1.00, (240, 250, 255)),  # white
])

ACTIVE_PALETTE = "default"
PALETTE_LUT_CACHE = {}


def get_effect_palette_lut(effect_name):
    key = (ACTIVE_PALETTE, effect_name)
    if key not in PALETTE_LUT_CACHE:
        palette = get_palette(ACTIVE_PALETTE)
        stops = palette.get(effect_name)
        if stops is None:
            stops = get_palette("default")[effect_name]
        PALETTE_LUT_CACHE[key] = make_gradient_lut(stops)
    return PALETTE_LUT_CACHE[key]


def fx_comic(patch):
    """Pop-art comic — flat red / orange / yellow posterization."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = (gray & 0xC0)                                     # posterize to 4 levels
    return cv2.applyColorMap(gray, get_effect_palette_lut("comic"))


def fx_hero_suit(patch):
    """Dark tactical-suit tones + glowing comic-style edge outlines
    over a sparkly energy-portal background. Generic 'hero' vibe —
    not tied to any specific character design."""
    small, _ = _resize_for_work(patch)
    h, w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # dark suit-toned base (desaturate + darken + slight blue-black tint)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
    base *= np.array([0.9, 0.55, 0.5])          # cool dark tint, BGR
    base = np.clip(base * 0.6, 0, 255).astype(np.uint8)

    # comic-style glowing edge lines (cyan + red mix)
    edges = cv2.Canny(gray, 50, 140)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    edge_color = np.zeros_like(small)
    edge_color[edges > 0] = (255, 210, 40)       # cyan-ish, BGR
    glow = cv2.GaussianBlur(edge_color, (0, 0), sigmaX=4)
    out_small = cv2.add(base, cv2.add(glow, edge_color))

    # subtle red rim-light on bright areas (like a hero backlight)
    bright_mask = gray > 190
    red_tint = np.array((30, 30, 220), dtype=np.float32)
    blended = out_small[bright_mask].astype(np.float32) * 0.5 + red_tint * 0.5
    out_small[bright_mask] = np.clip(blended, 0, 255).astype(np.uint8)

    # sparkly energy-portal particles scattered in background (darker areas)
    rng = np.random.default_rng(42)
    num_particles = int((w * h) / 900)
    xs = rng.integers(0, w, num_particles)
    ys = rng.integers(0, h, num_particles)
    for x, y in zip(xs, ys):
        if gray[y, x] < 120:   # only sprinkle over darker background areas
            r = rng.integers(1, 3)
            color = (230, 180, 255) if rng.random() > 0.5 else (255, 220, 120)
            cv2.circle(out_small, (int(x), int(y)), int(r), color, -1, cv2.LINE_AA)

    return _upscale_back(out_small, patch.shape)


def fx_paper(patch):
    """Black-and-white ink outline on dotted paper (pencil-sketch / stipple look)."""
    h, w = patch.shape[:2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    # ink outline
    g = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 9)    # 255 paper, 0 ink
    # dotted stipple shading (darker areas -> bigger dots)
    dot = max(4, w // 55)
    cols, rows = max(1, w // dot), max(1, h // dot)
    cg = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
    paper = np.full((h, w), 250, np.uint8)
    off = dot // 2
    for j in range(rows):
        cy = j * dot + off
        for i in range(cols):
            rad = int((1.0 - cg[j, i] / 255.0) * dot * 0.5)
            if rad > 0:
                cv2.circle(paper, (i * dot + off, cy), rad, 70, -1, cv2.LINE_AA)
    sheet = cv2.min(paper, edges)                            # lay ink lines over stipple
    out = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR).astype(np.float32)
    out *= np.array([0.93, 0.97, 1.0], np.float32)           # warm cream paper tint
    return out.astype(np.uint8)


def fx_glass(patch):
    """Apple-style glassmorphism: frosted translucent panel with a glossy
    diagonal sheen and fine grain."""
    small, _ = _resize_for_work(patch)
    blurred = cv2.GaussianBlur(small, (25, 25), 0)

    white = np.full_like(blurred, 255)
    glass = cv2.addWeighted(blurred, 0.55, white, 0.45, 0)

    hsv = cv2.cvtColor(glass, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)
    glass = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    h, w = glass.shape[:2]
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    diag = (xx + yy) / float(w + h)
    streak = np.exp(-((diag - 0.35) ** 2) / (2 * 0.03 ** 2)) * 60.0
    glass = np.clip(glass.astype(np.float32) + streak[..., None], 0, 255).astype(np.uint8)

    noise_rng = np.random.default_rng(42)
    noise = noise_rng.integers(-6, 6, glass.shape, dtype=np.int16)
    glass = np.clip(glass.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return _upscale_back(glass, patch.shape)


DUOTONE_LUT = make_gradient_lut([
    (0.0 / 3.0, (70, 20, 10)),
    (1.0 / 3.0, (140, 40, 120)),
    (2.0 / 3.0, (90, 60, 235)),
    (3.0 / 3.0, (225, 215, 255)),
])


def fx_duotone(patch):
    """Elegant two-tone gradient map (deep navy -> violet -> hot pink)."""
    small, _ = _resize_for_work(patch)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    out_small = cv2.applyColorMap(gray, get_effect_palette_lut("duotone"))
    return _upscale_back(out_small, patch.shape)


def fx_colorpop_red(patch):
    """Skin stays black & white, everything else turns deep red."""
    small, _ = _resize_for_work(patch)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 20, 70], dtype=np.uint8)
    upper1 = np.array([25, 180, 255], dtype=np.uint8)
    lower2 = np.array([165, 20, 70], dtype=np.uint8)
    upper2 = np.array([180, 180, 255], dtype=np.uint8)
    skin_mask = cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1),
                                cv2.inRange(hsv, lower2, upper2))
    skin_mask = cv2.GaussianBlur(skin_mask, (9, 9), 0)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    skin_bool = skin_mask > 60

    red_bg = np.full_like(small, (30, 30, 200))
    red_tinted = cv2.addWeighted(small, 0.25, red_bg, 0.75, 0)

    out_small = red_tinted.copy()
    out_small[skin_bool] = gray_3ch[skin_bool]

    return _upscale_back(out_small, patch.shape)


def fx_holographic(patch):
    """Iridescent holographic sheen — hue shifts with surface gradient."""
    small, _ = _resize_for_work(patch)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    angle = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)

    hue = (angle * 179).astype(np.uint8)
    sat = np.full_like(hue, 200)
    val = np.clip(gray * 1.2, 0, 255).astype(np.uint8)
    hsv = cv2.merge([hue, sat, val])
    holo = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    out_small = cv2.addWeighted(holo, 0.75, small, 0.25, 0)
    return _upscale_back(out_small, patch.shape)


def fx_neon_bloom(patch):
    """Glowing neon edge lines on a near-black background."""
    small, _ = _resize_for_work(patch)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)

    edges_color = np.zeros_like(small)
    edges_color[edges > 0] = (255, 80, 180)
    glow = cv2.GaussianBlur(edges_color, (0, 0), sigmaX=6)
    combined = cv2.add(glow, edges_color)

    base = np.full_like(small, (20, 10, 5))
    out_small = cv2.add(base, combined)

    return _upscale_back(out_small, patch.shape)


EFFECT_REGISTRY = [
    EffectDefinition("comic", "poster", fx_comic),
    EffectDefinition("glass", "soft", fx_glass),
    EffectDefinition("duotone", "color", fx_duotone),
    EffectDefinition("paper", "sketch", fx_paper),
    EffectDefinition("colorpop red", "color", fx_colorpop_red),
    EffectDefinition("grid", "graphic", fx_grid),
    EffectDefinition("holographic", "iridescent", fx_holographic),
    EffectDefinition("hero suit", "cinematic", fx_hero_suit),
    EffectDefinition("neon bloom", "glow", fx_neon_bloom),
]

EFFECTS = [(effect.name, effect.apply) for effect in EFFECT_REGISTRY]

FX_MAX_DIM = 420  # cap effect working resolution -> stable FPS on big quads


def apply_effect(effect, patch, max_dim=FX_MAX_DIM):
    """Run an effect at a capped resolution so a huge quad can't tank the FPS."""
    h, w = patch.shape[:2]
    scale = max_dim / max(h, w)
    if scale >= 1.0:
        return effect(patch)
    small = cv2.resize(patch, (max(1, int(w * scale)), max(1, int(h * scale))))
    return cv2.resize(effect(small), (w, h), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------
# Gesture detection — deliberately permissive: ANY raised hand (loose L, claw
# or fully open palm) is a valid frame anchor. Only a closed fist is ignored.
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------

REC_FPS = 30  # playback frame rate; frames are written on a wall-clock schedule
              # so the video always plays back at real-time speed (no 2x effect).


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def main(config=None):
    config = config or AppConfig()
    global ACTIVE_PALETTE
    if config.palette_file:
        load_palette_file(config.palette_file)
    ACTIVE_PALETTE = config.palette
    get_effect_palette_lut("comic")
    get_effect_palette_lut("duotone")
    cap = cv2.VideoCapture(
        config.video_path if config.video_path else config.camera_index
    )
    if not cap.isOpened():
        if config.video_path:
            raise SystemExit(
                f"Could not open video file: {config.video_path}. "
                "Check the path and supported video codec."
            )
        available = find_available_cameras()
        if available:
            choices = ", ".join(str(index) for index in available)
            raise SystemExit(
                f"Could not open camera {config.camera_index}. "
                f"Available camera numbers: {choices}. "
                "Try --camera with one of these numbers."
            )
        raise SystemExit(
            f"Could not open camera {config.camera_index}. "
            "Check that a webcam is connected and camera permission is allowed."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # lowest latency

    hands = mp_hands.Hands(
        max_num_hands=2,
        model_complexity=0,           # fastest model
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,  # keep cheap tracking mode alive
    )

    DETECT_SCALE = config.detect_scale
    SMOOTH = config.smoothing
    # Between-hands distance (in hand-widths) that triggers the next filter:
    # bring hands CLOSER than NEAR_ON to switch, spread past NEAR_OFF to re-arm.
    NEAR_ON, NEAR_OFF = config.near_on, config.near_off
    HOLD_FRAMES = config.hold_frames
    CHANGE_COOLDOWN = config.change_cooldown

    show_skeleton = config.show_skeleton
    show_controls = False
    effect_strength = config.effect_strength
    effect_idx = 0
    near = False                      # are hands currently held close together?
    cooldown = 0
    writer = None                     # cv2.VideoWriter while recording, else None
    rec_path = None
    rec_start = 0                     # tick when recording began
    frames_written = 0                # frames written so far this recording
    smoothed = None                   # smoothed [li, lt, ri, rt] as float xy
    miss_streak = 0
    previous_hands = None
    detected_count = 0
    gesture_gap = None
    fps = 0.0
    prev_tick = cv2.getTickCount()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            small = cv2.resize(frame, (0, 0), fx=DETECT_SCALE, fy=DETECT_SCALE)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            detected = []  # (center_x, index_xy, thumb_xy, mid_xy, span_px)
            if results.multi_hand_landmarks:
                for hand_lm in results.multi_hand_landmarks:
                    anchor = hand_anchor(hand_lm.landmark)
                    if anchor is not None:
                        idx_tip, thumb_tip, span = anchor
                        idx_xy = np.array([idx_tip.x * w, idx_tip.y * h], np.float32)
                        thumb_xy = np.array([thumb_tip.x * w, thumb_tip.y * h], np.float32)
                        detected.append((
                            idx_tip.x, idx_xy, thumb_xy,
                            (idx_xy + thumb_xy) * 0.5,   # hand's mid point
                            span * w,                    # hand size in ~pixels
                        ))
            output = frame
            corners = None
            detected_count = len(detected)
            gesture_gap = None
            if cooldown > 0:
                cooldown -= 1

            if len(detected) >= 2:
                detected.sort(key=lambda d: d[0])
                if previous_hands is None:
                    left, right = detected[0], detected[-1]
                else:
                    old_left, old_right = previous_hands
                    first, second = detected[0], detected[-1]
                    normal_cost = (
                        np.linalg.norm(first[3] - old_left)
                        + np.linalg.norm(second[3] - old_right)
                    )
                    swapped_cost = (
                        np.linalg.norm(second[3] - old_left)
                        + np.linalg.norm(first[3] - old_right)
                    )
                    if swapped_cost < normal_cost:
                        left, right = second, first
                    else:
                        left, right = first, second
                previous_hands = [left[3].copy(), right[3].copy()]
                target = [left[1], left[2], right[1], right[2]]  # li, lt, ri, rt
                if smoothed is None:
                    smoothed = [p.copy() for p in target]
                else:
                    for i in range(4):
                        smoothed[i] += (target[i] - smoothed[i]) * SMOOTH
                corners = smoothed
                miss_streak = 0

                # Filter changes when you bring your two hands close together.
                # Distance is measured in hand-widths so it works at any camera
                # distance. Spread back out to re-arm for the next change.
                inter = float(np.linalg.norm(left[3] - right[3]))
                gap = inter / ((left[4] + right[4]) * 0.5 + 1e-6)
                gesture_gap = gap
                if gap < NEAR_ON:
                    if not near and cooldown == 0:
                        effect_idx = (effect_idx + 1) % len(EFFECTS)
                        cooldown = CHANGE_COOLDOWN
                    near = True
                elif gap > NEAR_OFF:
                    near = False
            else:
                # Brief detection dropout: hold the last shape so it doesn't flicker.
                miss_streak += 1
                if miss_streak <= HOLD_FRAMES and smoothed is not None:
                    corners = smoothed
                else:
                    smoothed = None
                    near = False
                    previous_hands = None

            if corners is not None:
                pts_i = np.round(cv2.convexHull(np.array(corners, np.float32)).reshape(-1, 2)).astype(np.int32)
                x, y, bw, bh = cv2.boundingRect(pts_i)
                x0, y0 = max(0, x), max(0, y)
                x1, y1 = min(w, x + bw), min(h, y + bh)
                if x1 - x0 > 20 and y1 - y0 > 20:
                    patch = frame[y0:y1, x0:x1]
                    processed = apply_effect(
                        EFFECTS[effect_idx][1],
                        patch,
                        config.effect_work_resolution,
                    )

                    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
                    cv2.fillConvexPoly(mask, pts_i - [x0, y0], 255)
                    roi = output[y0:y1, x0:x1]
                    if config.frame_feather > 0:
                        kernel_size = max(3, config.frame_feather * 2 + 1)
                        if kernel_size % 2 == 0:
                            kernel_size += 1
                        mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)
                    alpha = (mask.astype(np.float32) / 255.0)[..., None]
                    composited = (
                        processed.astype(np.float32) * alpha
                        + roi.astype(np.float32) * (1.0 - alpha)
                    ).astype(np.uint8)
                    if effect_strength < 0.999:
                        composited = cv2.addWeighted(
                            composited,
                            effect_strength,
                            roi,
                            1.0 - effect_strength,
                            0,
                        )
                    roi[:] = composited

            if show_skeleton and results.multi_hand_landmarks:
                for hand_lm in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        output,
                        hand_lm,
                        mp_hands.HAND_CONNECTIONS,
                    )

            # Record the CLEAN composited frame (before any UI overlays are drawn).
            # Write as many frames as real elapsed time calls for at REC_FPS, so the
            # clip plays back at true speed regardless of the live processing rate.
            if writer is not None:
                elapsed = (cv2.getTickCount() - rec_start) / cv2.getTickFrequency()
                due = min(int(elapsed * config.recording_fps), frames_written + 3)  # cap catch-up bursts
                while frames_written < due:
                    writer.write(output)
                    frames_written += 1

            # FPS (exponential moving average)
            now = cv2.getTickCount()
            inst = cv2.getTickFrequency() / max(1, (now - prev_tick))
            prev_tick = now
            fps = inst if fps == 0 else fps * 0.9 + inst * 0.1
            cv2.putText(output, f"{fps:4.0f} fps", (w - 110, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 120), 2, cv2.LINE_AA)
            cv2.putText(output, EFFECTS[effect_idx][0], (16, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if detected_count >= 2:
                status = f"Hands: {detected_count} detected"
                status_color = (80, 220, 120)
            else:
                status = f"Hands: {detected_count} detected"
                status_color = (80, 160, 255)
            cv2.putText(output, status, (16, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2, cv2.LINE_AA)
            if gesture_gap is not None:
                gesture_text = f"Gesture: close ({gesture_gap:.1f})" if gesture_gap < NEAR_ON else f"Gesture: spread ({gesture_gap:.1f})"
                cv2.putText(output, gesture_text, (16, 82),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 180), 1, cv2.LINE_AA)
            elif detected_count < 2:
                guide_x = int(w * 0.2)
                guide_y = int(h * 0.15)
                guide_w = int(w * 0.6)
                guide_h = int(h * 0.7)
                guide_color = (180, 180, 180)
                guide_size = 35
                cv2.line(output, (guide_x, guide_y), (guide_x + guide_size, guide_y), guide_color, 2)
                cv2.line(output, (guide_x, guide_y), (guide_x, guide_y + guide_size), guide_color, 2)
                cv2.line(output, (guide_x + guide_w, guide_y), (guide_x + guide_w - guide_size, guide_y), guide_color, 2)
                cv2.line(output, (guide_x + guide_w, guide_y), (guide_x + guide_w, guide_y + guide_size), guide_color, 2)
                cv2.line(output, (guide_x, guide_y + guide_h), (guide_x + guide_size, guide_y + guide_h), guide_color, 2)
                cv2.line(output, (guide_x, guide_y + guide_h), (guide_x, guide_y + guide_h - guide_size), guide_color, 2)
                cv2.line(output, (guide_x + guide_w, guide_y + guide_h), (guide_x + guide_w - guide_size, guide_y + guide_h), guide_color, 2)
                cv2.line(output, (guide_x + guide_w, guide_y + guide_h), (guide_x + guide_w, guide_y + guide_h - guide_size), guide_color, 2)
            if writer is not None:                            # preview-only REC badge
                cv2.circle(output, (26, 26), 9, (0, 0, 255), -1)
                cv2.putText(output, "REC", (42, 33), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2, cv2.LINE_AA)

            if show_controls:
                panel_x = max(10, w - 230)
                panel_y = 48
                row_height = 24
                panel_height = 44 + len(EFFECTS) * row_height
                cv2.rectangle(
                    output,
                    (panel_x - 10, panel_y - 10),
                    (w - 10, panel_y + panel_height),
                    (25, 25, 25),
                    -1,
                )
                cv2.putText(
                    output,
                    "Controls",
                    (panel_x, panel_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                for index, (name, _) in enumerate(EFFECTS):
                    y = panel_y + 38 + index * row_height
                    color = (80, 220, 255) if index == effect_idx else (210, 210, 210)
                    prefix = "> " if index == effect_idx else "  "
                    cv2.putText(
                        output,
                        prefix + name,
                        (panel_x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                footer_y = panel_y + 38 + len(EFFECTS) * row_height
                cv2.putText(
                    output,
                    "C: close  N/P: effects  L: lines  R: record",
                    (panel_x, footer_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    output,
                    f"+/-: strength {effect_strength:.0%}",
                    (panel_x, footer_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
                for index, (preset_name, _, _) in enumerate(PRESETS, start=1):
                    cv2.putText(
                        output,
                        f"{index}: {preset_name}",
                        (panel_x, footer_y + 36 + index * 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        (180, 180, 180),
                        1,
                        cv2.LINE_AA,
                    )

            cv2.imshow("Hand Frame FX", output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('l'):
                show_skeleton = not show_skeleton
            elif key == ord('c'):
                show_controls = not show_controls
            elif key == ord('n'):
                effect_idx = (effect_idx + 1) % len(EFFECTS)
            elif key == ord('p'):
                effect_idx = (effect_idx - 1) % len(EFFECTS)
            elif key in (ord('+'), ord('=')):
                effect_strength = min(1.0, effect_strength + 0.1)
            elif key in (ord('-'), ord('_')):
                effect_strength = max(0.0, effect_strength - 0.1)
            elif key == ord('0'):
                effect_strength = 1.0
            elif key == ord('s'):
                effect_name = EFFECTS[effect_idx][0]
                save_session("hand_frame_session.json", {
                    "effect": effect_name,
                    "strength": effect_strength,
                    "palette": ACTIVE_PALETTE,
                    "show_skeleton": show_skeleton,
                    "frame_feather": config.frame_feather,
                })
                print("Saved session -> hand_frame_session.json")
            elif key == ord('o'):
                try:
                    session = load_session("hand_frame_session.json")
                    effect_names = [name for name, _ in EFFECTS]
                    if session.get("effect") in effect_names:
                        effect_idx = effect_names.index(session["effect"])
                    effect_strength = max(0.0, min(1.0, float(session.get("strength", 1.0))))
                    show_skeleton = bool(session.get("show_skeleton", False))
                    print("Loaded session -> hand_frame_session.json")
                except (FileNotFoundError, ValueError, json.JSONDecodeError):
                    print("No valid hand_frame_session.json was found.")
            elif ord('1') <= key <= ord(str(len(PRESETS))):
                preset_name, preset_effect, preset_strength = PRESETS[key - ord('1')]
                effect_names = [name for name, _ in EFFECTS]
                effect_idx = effect_names.index(preset_effect)
                effect_strength = preset_strength
            elif key == ord(' '):
                effect_idx = (effect_idx + 1) % len(EFFECTS)
            elif key == ord('r'):
                if writer is None:
                    writer, rec_path = start_recording(
                        w,
                        h,
                        config.recording_fps,
                        config.recording_directory,
                    )
                    rec_start = cv2.getTickCount()
                    frames_written = 0
                else:
                    writer.release()
                    writer = None
                    print(f"Saved recording -> {rec_path}")
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
            print(f"Saved recording -> {rec_path}")
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


def build_parser():
    parser = argparse.ArgumentParser(description="Hand Frame FX webcam app")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=960, help="Requested camera width")
    parser.add_argument("--height", type=int, default=540, help="Requested camera height")
    parser.add_argument("--show-skeleton", action="store_true", help="Show hand landmarks")
    parser.add_argument("--strength", type=float, default=1.0, help="Effect strength from 0.0 to 1.0")
    parser.add_argument("--recording-dir", default=None, help="Folder for saved recordings")
    parser.add_argument("--feather", type=int, default=11, help="Frame edge softness in pixels")
    parser.add_argument("--palette", default="default", help="Color palette name")
    parser.add_argument("--palette-file", default=None, help="JSON file with custom palettes")
    parser.add_argument("--video", default=None, help="MP4 or AVI file to process instead of the webcam")
    return parser


def cli(argv=None):
    args = build_parser().parse_args(argv)
    main(AppConfig(
        camera_index=args.camera,
        frame_width=args.width,
        frame_height=args.height,
        show_skeleton=args.show_skeleton,
        effect_strength=max(0.0, min(1.0, args.strength)),
        recording_directory=args.recording_dir,
        frame_feather=max(0, args.feather),
        palette=args.palette,
        palette_file=args.palette_file,
        video_path=args.video,
    ))


if __name__ == "__main__":
    cli()
