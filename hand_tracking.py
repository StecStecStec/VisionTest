"""
hand_tracking.py — Real-Time 3D Hand Tracking with RealSense D405 + MediaPipe

Detects both hands of one person using MediaPipe HandLandmarker (21 keypoints
per hand), maps each keypoint to real-world 3D coordinates (X, Y, Z in meters)
using the RealSense D405 depth stream, and displays them live with OpenCV.

The hand_landmarker.task model file is downloaded automatically on first run.

Usage:
    python hand_tracking.py

Keyboard controls:
    q  — quit
    v  — toggle verbose mode (show coords on all 21 landmarks vs. wrist+tips only)
    s  — save snapshot image + coordinate text file

Future gesture recognition:
    from hand_tracking import HandData
    coords = hand_data.as_world_array()  # (21, 3) float32, meters
"""

import os
import sys
import time
import urllib.request
import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp
import mediapipe.tasks as mptasks
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# MediaPipe Tasks API aliases
# ---------------------------------------------------------------------------
_vision       = mptasks.vision
_BaseOptions  = mptasks.BaseOptions
_RunningMode  = _vision.RunningMode
_HandLandmarker        = _vision.HandLandmarker
_HandLandmarkerOptions = _vision.HandLandmarkerOptions
_HAND_CONNECTIONS      = _vision.HandLandmarksConnections.HAND_CONNECTIONS

# Model file — downloaded automatically if missing
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(_SCRIPT_DIR, "hand_landmarker.task")
MODEL_URL    = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STREAM_WIDTH  = 640
STREAM_HEIGHT = 480
STREAM_FPS    = 30

# D405 effective depth range in meters (active stereo, close-range optimized)
DEPTH_MIN_M = 0.07
DEPTH_MAX_M = 0.90

# Landmark indices shown with coordinate labels on screen (wrist + 5 fingertips)
LANDMARK_DISPLAY_PRIORITY = [0, 4, 8, 12, 16, 20]

LANDMARK_NAMES = {
    0:  "WRIST",
    1:  "THUMB_CMC",  2:  "THUMB_MCP",   3:  "THUMB_IP",   4:  "THUMB_TIP",
    5:  "INDEX_MCP",  6:  "INDEX_PIP",   7:  "INDEX_DIP",  8:  "INDEX_TIP",
    9:  "MIDDLE_MCP", 10: "MIDDLE_PIP",  11: "MIDDLE_DIP", 12: "MIDDLE_TIP",
    13: "RING_MCP",   14: "RING_PIP",    15: "RING_DIP",   16: "RING_TIP",
    17: "PINKY_MCP",  18: "PINKY_PIP",   19: "PINKY_DIP",  20: "PINKY_TIP",
}

# Drawing colors in BGR
COLOR_LEFT_HAND  = (255, 255,   0)   # cyan    — person's left hand
COLOR_RIGHT_HAND = (255,   0, 255)   # magenta — person's right hand
COLOR_LABEL      = (255, 255, 255)   # white
COLOR_LABEL_BG   = (  0,   0,   0)   # black outline behind labels
COLOR_HUD_BG     = ( 30,  30,  30)   # dark gray HUD background
COLOR_NO_DEPTH   = (  0, 165, 255)   # orange for invalid depth labels


# ---------------------------------------------------------------------------
# Model download
# ---------------------------------------------------------------------------

def ensure_model() -> None:
    """Download the MediaPipe HandLandmarker model file if not already present."""
    if os.path.exists(MODEL_PATH):
        return
    print(f"[INFO] Downloading hand landmarker model to {MODEL_PATH} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Model downloaded successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to download model: {e}")
        print(f"        Please download manually from:\n        {MODEL_URL}")
        print(f"        and save it to: {MODEL_PATH}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class LandmarkPoint:
    """Single hand keypoint with both pixel and real-world coordinates."""
    index:       int
    name:        str
    pixel_x:     int    # column in color image
    pixel_y:     int    # row in color image
    world_x:     float  # meters, positive = right
    world_y:     float  # meters, positive = down (camera convention)
    world_z:     float  # meters, positive = away from camera (depth)
    depth_valid: bool   # False if depth was 0 or outside D405 range


@dataclass
class HandData:
    """
    All 21 landmarks for one detected hand, plus convenience attributes.
    This dataclass is the primary interface for future gesture classifiers.
    """
    hand_label:       str    # "Left" or "Right" (person's perspective)
    landmarks:        list   # 21 LandmarkPoint entries, index 0..20
    handedness_score: float  # MediaPipe confidence 0..1
    wrist:            Optional[LandmarkPoint] = None
    fingertips:       list = field(default_factory=list)  # landmarks[4,8,12,16,20]

    def as_world_array(self) -> np.ndarray:
        """
        Returns (21, 3) float32 array of [X, Y, Z] in meters for all landmarks.
        Entries with invalid depth have Z = 0.0.
        Primary interface for gesture recognition classifiers.
        """
        return np.array(
            [[lm.world_x, lm.world_y, lm.world_z] for lm in self.landmarks],
            dtype=np.float32
        )

    def as_normalized_array(self) -> np.ndarray:
        """
        Returns (21, 2) float32 array of [px/W, py/H] normalized pixel coords.
        Useful for 2D gesture classifiers that do not require depth.
        """
        return np.array(
            [[lm.pixel_x / STREAM_WIDTH, lm.pixel_y / STREAM_HEIGHT]
             for lm in self.landmarks],
            dtype=np.float32
        )


# ---------------------------------------------------------------------------
# Depth filter chain
# ---------------------------------------------------------------------------

class DepthFilterChain:
    """
    RealSense post-processing pipeline tuned for D405 close-range hand tracking.
    No decimation filter — keeping full 640x480 so MediaPipe pixel coords stay valid.
    """

    def __init__(self):
        self.depth_to_disparity = rs.disparity_transform(True)
        self.spatial            = rs.spatial_filter()
        self.temporal           = rs.temporal_filter()
        self.disparity_to_depth = rs.disparity_transform(False)
        self.hole_filling       = rs.hole_filling_filter()

        # Tuned for 7–90 cm range
        self.spatial.set_option(rs.option.filter_magnitude,     2)
        self.spatial.set_option(rs.option.filter_smooth_alpha,  0.5)
        self.spatial.set_option(rs.option.filter_smooth_delta,  20)
        self.temporal.set_option(rs.option.filter_smooth_alpha, 0.4)
        self.temporal.set_option(rs.option.filter_smooth_delta, 20)
        self.hole_filling.set_option(rs.option.holes_fill,      1)

    def process(self, depth_frame: rs.depth_frame) -> rs.depth_frame:
        frame = self.depth_to_disparity.process(depth_frame)
        frame = self.spatial.process(frame)
        frame = self.temporal.process(frame)
        frame = self.disparity_to_depth.process(frame)
        frame = self.hole_filling.process(frame)
        return frame.as_depth_frame()


# ---------------------------------------------------------------------------
# Module-level helper functions (importable by gesture classifiers)
# ---------------------------------------------------------------------------

def format_coord_label(lm: LandmarkPoint) -> str:
    """Compact coordinate string for overlay display."""
    if not lm.depth_valid:
        return "(no depth)"
    return f"{lm.world_x:+.3f},{lm.world_y:+.3f},{lm.world_z:.3f}m"


def get_hand_color(hand_label: str) -> tuple:
    """Return BGR color for the given hand label."""
    return COLOR_LEFT_HAND if hand_label == "Left" else COLOR_RIGHT_HAND


def draw_skeleton(frame: np.ndarray, hand_data: HandData, color: tuple) -> None:
    """Draw bone connections between hand landmarks."""
    for conn in _HAND_CONNECTIONS:
        lm_a = hand_data.landmarks[conn.start]
        lm_b = hand_data.landmarks[conn.end]
        cv2.line(
            frame,
            (lm_a.pixel_x, lm_a.pixel_y),
            (lm_b.pixel_x, lm_b.pixel_y),
            color, 2, cv2.LINE_AA
        )


def draw_text_with_outline(frame: np.ndarray, text: str, pos: tuple,
                            font_scale: float = 0.35, thickness: int = 1,
                            text_color: tuple = COLOR_LABEL,
                            outline_color: tuple = COLOR_LABEL_BG) -> None:
    """Draw text with a 1-pixel black outline for readability on any background."""
    x, y = pos
    font = cv2.FONT_HERSHEY_SIMPLEX
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        cv2.putText(frame, text, (x + dx, y + dy),
                    font, font_scale, outline_color, thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y),
                font, font_scale, text_color, thickness, cv2.LINE_AA)


def save_snapshot(frame: np.ndarray, hands_data: list, frame_count: int) -> None:
    """
    Save a JPEG of the current combined frame and a text file with all
    21 landmark 3D coordinates per hand. Useful for gesture data collection.
    """
    img_path = f"snapshot_{frame_count:06d}.jpg"
    txt_path = f"snapshot_{frame_count:06d}_coords.txt"

    cv2.imwrite(img_path, frame)

    with open(txt_path, "w") as f:
        f.write(f"Frame {frame_count}\n{'='*60}\n")
        if not hands_data:
            f.write("No hands detected.\n")
        for hand in hands_data:
            f.write(f"\n{hand.hand_label} Hand  (confidence: {hand.handedness_score:.3f})\n")
            f.write(f"{'#':<4} {'Name':<14} {'px':>5} {'py':>5}  "
                    f"{'X (m)':>9} {'Y (m)':>9} {'Z (m)':>9}  valid\n")
            f.write("-" * 60 + "\n")
            for lm in hand.landmarks:
                f.write(
                    f"{lm.index:<4} {lm.name:<14} {lm.pixel_x:>5} {lm.pixel_y:>5}  "
                    f"{lm.world_x:>+9.4f} {lm.world_y:>+9.4f} {lm.world_z:>9.4f}  "
                    f"{'yes' if lm.depth_valid else 'NO'}\n"
                )

    print(f"Snapshot saved: {img_path}  {txt_path}")


# ---------------------------------------------------------------------------
# Core tracker class
# ---------------------------------------------------------------------------

class HandTracker3D:
    """
    Orchestrates RealSense D405 capture, MediaPipe HandLandmarker detection,
    depth deprojection to 3D, and visualization. Call run() to start the loop.
    """

    def __init__(self):
        # RealSense
        self.pipeline    = rs.pipeline()
        self.config      = rs.config()
        self.align       = None   # set in setup()
        self.intrinsics  = None   # color stream intrinsics, set in setup()
        self.depth_scale = None   # meters per raw uint16 unit, set in setup()

        # MediaPipe HandLandmarker (Tasks API)
        self.detector    = None   # set in setup()

        # Depth filter chain
        self.filters     = DepthFilterChain()

        # Runtime state
        self.verbose_mode = False
        self.frame_count  = 0
        self._t0          = time.perf_counter()   # reference for VIDEO timestamps
        self._prev_time   = time.perf_counter()
        self._fps         = 0.0

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Download model, start the RealSense pipeline, init MediaPipe detector."""
        ensure_model()

        # Enable only depth + color — IR not needed
        self.config.enable_stream(rs.stream.depth, STREAM_WIDTH, STREAM_HEIGHT,
                                  rs.format.z16,  STREAM_FPS)
        self.config.enable_stream(rs.stream.color, STREAM_WIDTH, STREAM_HEIGHT,
                                  rs.format.rgb8, STREAM_FPS)

        try:
            profile = self.pipeline.start(self.config)
        except RuntimeError as e:
            print(f"\n[ERROR] Could not start RealSense pipeline: {e}")
            print("Make sure the D405 is connected via USB and no other app is using it.")
            sys.exit(1)

        # Depth scale: raw uint16 × depth_scale = meters
        sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = sensor.get_depth_scale()

        # Color stream intrinsics (used for 3D deprojection)
        color_profile   = profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.intrinsics = color_profile.get_intrinsics()

        # Align depth frame to color viewport so pixel (u,v) is shared
        self.align = rs.align(rs.stream.color)

        # MediaPipe HandLandmarker — VIDEO mode for frame-by-frame tracking
        options = _HandLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=_RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = _HandLandmarker.create_from_options(options)

        print(f"[INFO] D405 started. Depth scale: {self.depth_scale:.6f} m/unit")
        print(f"[INFO] Color intrinsics: fx={self.intrinsics.fx:.1f} "
              f"fy={self.intrinsics.fy:.1f} "
              f"cx={self.intrinsics.ppx:.1f} cy={self.intrinsics.ppy:.1f}")
        print("[INFO] Ready. Press 'q' to quit, 'v' for verbose coords, 's' for snapshot.\n")

    # ------------------------------------------------------------------
    # Frame acquisition
    # ------------------------------------------------------------------

    def get_aligned_frames(self):
        """
        Grab a synchronized frame set, align depth to color viewport,
        apply depth filter chain, and return frames + display images.

        Returns:
            (rs.depth_frame, color_bgr_ndarray, depth_colormap_ndarray, timestamp_ms)
            or (None, None, None, None) on failure.
        """
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=5000)
        except RuntimeError as e:
            print(f"[WARNING] Frame timeout: {e}")
            return None, None, None, None

        # Use the camera's own hardware timestamp for VIDEO mode (monotonic, ms)
        timestamp_ms = int(frames.get_timestamp())

        aligned     = self.align.process(frames)
        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()

        if not depth_frame or not color_frame:
            return None, None, None, None

        # Post-process depth
        depth_frame = self.filters.process(depth_frame)

        # Color: RGB8 → BGR for OpenCV
        color_image = np.asanyarray(color_frame.get_data())
        color_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)

        # Depth: uint16 → JET colormap for visualization
        depth_array    = np.asanyarray(depth_frame.get_data())
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_array, alpha=0.03),
            cv2.COLORMAP_JET
        )

        return depth_frame, color_image, depth_colormap, timestamp_ms

    # ------------------------------------------------------------------
    # MediaPipe detection
    # ------------------------------------------------------------------

    def detect_hands(self, color_bgr: np.ndarray, timestamp_ms: int):
        """
        Run MediaPipe HandLandmarker on a BGR frame.
        Returns the HandLandmarkerResult (result.hand_landmarks, result.handedness).
        """
        # MediaPipe expects RGB; wrap in mp.Image for the Tasks API
        rgb      = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self.detector.detect_for_video(mp_image, timestamp_ms)

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def landmark_to_pixel(self, landmark, width: int, height: int) -> tuple:
        """Convert normalized MediaPipe landmark (0..1) to clamped pixel (u, v)."""
        u = int(landmark.x * width)
        v = int(landmark.y * height)
        u = max(0, min(width  - 1, u))
        v = max(0, min(height - 1, v))
        return u, v

    def sample_depth_at_pixel(self, depth_frame: rs.depth_frame,
                               u: int, v: int) -> float:
        """
        Sample a 3x3 neighborhood around (u, v) and return the median of valid
        depth readings within the D405 range. Returns 0.0 if no valid samples.
        """
        depths = []
        for du in range(-1, 2):
            for dv in range(-1, 2):
                uu = max(0, min(STREAM_WIDTH  - 1, u + du))
                vv = max(0, min(STREAM_HEIGHT - 1, v + dv))
                d  = depth_frame.get_distance(uu, vv)
                if DEPTH_MIN_M <= d <= DEPTH_MAX_M:
                    depths.append(d)
        return float(np.median(depths)) if depths else 0.0

    def deproject_to_3d(self, u: int, v: int, depth_m: float) -> tuple:
        """
        Convert pixel (u, v) + depth in meters → real-world (X, Y, Z) in meters.
        Coordinate frame: X=right, Y=down, Z=away from camera.
        Returns (0, 0, 0) when depth is zero/invalid.
        """
        if depth_m <= 0.0:
            return 0.0, 0.0, 0.0
        point = rs.rs2_deproject_pixel_to_point(
            self.intrinsics, [float(u), float(v)], depth_m
        )
        return point[0], point[1], point[2]

    # ------------------------------------------------------------------
    # Building HandData
    # ------------------------------------------------------------------

    def build_hand_data(self, mp_landmarks_list, handedness_list,
                        depth_frame: rs.depth_frame) -> HandData:
        """
        Combine one hand's MediaPipe landmarks with RealSense depth to produce
        a HandData object with full 3D coordinates for all 21 keypoints.

        mp_landmarks_list : list of NormalizedLandmark (result.hand_landmarks[i])
        handedness_list   : list of Category           (result.handedness[i])
        """
        # In the Tasks API handedness label is still from the person's perspective
        label = handedness_list[0].display_name   # "Left" or "Right"
        score = handedness_list[0].score

        landmarks = []
        for idx, lm in enumerate(mp_landmarks_list):
            u, v       = self.landmark_to_pixel(lm, STREAM_WIDTH, STREAM_HEIGHT)
            depth_m    = self.sample_depth_at_pixel(depth_frame, u, v)
            wx, wy, wz = self.deproject_to_3d(u, v, depth_m)
            valid      = (depth_m > 0.0)

            landmarks.append(LandmarkPoint(
                index=idx,
                name=LANDMARK_NAMES[idx],
                pixel_x=u,
                pixel_y=v,
                world_x=wx,
                world_y=wy,
                world_z=wz,
                depth_valid=valid,
            ))

        hand = HandData(
            hand_label=label,
            landmarks=landmarks,
            handedness_score=score,
        )
        hand.wrist     = landmarks[0]
        hand.fingertips = [landmarks[i] for i in [4, 8, 12, 16, 20]]
        return hand

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw_landmarks_on_frame(self, frame: np.ndarray,
                                 hand_data: HandData) -> None:
        """
        Draw skeleton, dots, and coordinate labels for one hand.
        Priority landmarks (wrist + fingertips) always get labels.
        In verbose mode all 21 landmarks get labels.
        """
        color = get_hand_color(hand_data.hand_label)

        draw_skeleton(frame, hand_data, color)

        show_indices = (range(21) if self.verbose_mode
                        else LANDMARK_DISPLAY_PRIORITY)

        for lm in hand_data.landmarks:
            cv2.circle(frame, (lm.pixel_x, lm.pixel_y), 4, color,       -1, cv2.LINE_AA)
            cv2.circle(frame, (lm.pixel_x, lm.pixel_y), 5, COLOR_LABEL,  1, cv2.LINE_AA)

            if lm.index not in show_indices:
                continue

            coord_str = format_coord_label(lm)
            if lm.index == 0:
                label_str = f"[{hand_data.hand_label[0]}]{lm.name} {coord_str}"
            else:
                label_str = f"{lm.index}:{coord_str}"

            label_color = color if lm.depth_valid else COLOR_NO_DEPTH
            label_x = min(lm.pixel_x + 8,  STREAM_WIDTH  - 120)
            label_y = max(lm.pixel_y - 8,  12)

            draw_text_with_outline(
                frame, label_str, (label_x, label_y),
                font_scale=0.32, thickness=1,
                text_color=label_color, outline_color=COLOR_LABEL_BG,
            )

    def draw_hud(self, frame: np.ndarray, hands_data: list) -> None:
        """Semi-transparent HUD bar with per-hand summary, FPS, and controls."""
        h, w  = frame.shape[:2]
        hud_h = 70 if len(hands_data) <= 1 else 120
        hud_y = h - hud_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, hud_y), (w, h), COLOR_HUD_BG, -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        if not hands_data:
            draw_text_with_outline(frame, "No hands detected",
                                   (10, hud_y + 22), font_scale=0.5)
        else:
            y_offset  = hud_y + 18
            tip_names = ["THB", "IDX", "MID", "RNG", "PNK"]
            for hand in hands_data:
                color     = get_hand_color(hand.hand_label)
                wrist_str = format_coord_label(hand.wrist)
                tips_str  = "  ".join(
                    f"{tip_names[i]}:{format_coord_label(hand.fingertips[i])}"
                    for i in range(5)
                )
                line = f"{hand.hand_label}  WR:{wrist_str}  {tips_str}"
                draw_text_with_outline(frame, line, (10, y_offset),
                                       font_scale=0.33, thickness=1, text_color=color)
                y_offset += 22

        verbose_state = "ON" if self.verbose_mode else "OFF"
        draw_text_with_outline(frame, f"FPS:{self._fps:5.1f}", (w - 100, 18), font_scale=0.40)
        draw_text_with_outline(
            frame,
            f"[V]Verbose:{verbose_state}  [S]Snapshot  [Q]Quit",
            (10, 18), font_scale=0.35,
        )

    # ------------------------------------------------------------------
    # Per-frame processing
    # ------------------------------------------------------------------

    def process_frame(self, depth_frame: rs.depth_frame,
                      color_image: np.ndarray,
                      depth_colormap: np.ndarray,
                      timestamp_ms: int) -> tuple:
        """
        Detect hands, build HandData, draw overlays on both panels,
        return combined side-by-side image and hand data list.
        """
        result     = self.detect_hands(color_image, timestamp_ms)
        hands_data = []

        if result.hand_landmarks:
            for lm_list, hand_list in zip(result.hand_landmarks,
                                          result.handedness):
                hand = self.build_hand_data(lm_list, hand_list, depth_frame)
                self.draw_landmarks_on_frame(color_image,    hand)
                self.draw_landmarks_on_frame(depth_colormap, hand)
                hands_data.append(hand)

        self.draw_hud(color_image, hands_data)

        combined = np.hstack((color_image, depth_colormap))
        return combined, hands_data

    # ------------------------------------------------------------------
    # FPS tracking
    # ------------------------------------------------------------------

    def _update_fps(self) -> None:
        now = time.perf_counter()
        dt  = now - self._prev_time
        if dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt)
        self._prev_time = now

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Initialize the pipeline and run the live display loop."""
        self.setup()

        window_name = "D405 Hand Tracking 3D  |  Color (L)  +  Depth (R)"

        try:
            while True:
                depth_frame, color_image, depth_colormap, ts_ms = \
                    self.get_aligned_frames()
                if depth_frame is None:
                    continue

                combined, hands_data = self.process_frame(
                    depth_frame, color_image, depth_colormap, ts_ms
                )

                self._update_fps()
                self.frame_count += 1

                cv2.imshow(window_name, combined)

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("[INFO] Quit requested.")
                    break
                elif key == ord('v'):
                    self.verbose_mode = not self.verbose_mode
                    print(f"[INFO] Verbose mode: {'ON' if self.verbose_mode else 'OFF'}")
                elif key == ord('s'):
                    save_snapshot(combined, hands_data, self.frame_count)

        finally:
            if self.detector:
                self.detector.close()
            self.pipeline.stop()
            cv2.destroyAllWindows()
            print("[INFO] Pipeline stopped.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    tracker = HandTracker3D()
    tracker.run()


if __name__ == "__main__":
    main()
