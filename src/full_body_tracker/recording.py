"""Record the annotated camera feed and its 3D view to a local MP4."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import imageio_ffmpeg
import numpy as np

from .face import FACE_POINTS
from .parts import SKELETON_VIEW, find_part
from .stream import TrackedFrame
from .tracking import LANDMARK_SIDES, MAJOR_JOINTS
from .views import (
    COLORS, DARK, bgr_color, body_segments, camera_overlay, focus_overlay,
    paint_joint, paint_line, pixel, project_skeleton,
)


VIDEO_SIZE = (1280, 720)
VIDEO_FPS = 24


@dataclass(frozen=True)
class DemoFrame:
    frame: TrackedFrame
    mirror: bool
    names: bool
    fingers: bool
    yaw: float
    pitch: float
    dense_face: bool = False
    selected: str = SKELETON_VIEW


def draw_body_panel(panel, body, sample):
    grid, points, usable = project_skeleton(body, sample.yaw, sample.pitch, panel.shape[1], panel.shape[0])
    for start, end in grid:
        cv2.line(panel, pixel(start), pixel(end), bgr_color("#233548"), 1, cv2.LINE_AA)
    if usable is not None:
        for start, end, color in body_segments(points, usable):
            paint_line(panel, start, end, color, 2)
        for index in np.flatnonzero(usable):
            radius = 4 if index in MAJOR_JOINTS else 2
            paint_joint(panel, points[index], COLORS[LANDMARK_SIDES[index]], radius)


def place_image(panel, rgb):
    height, width = rgb.shape[:2]
    x = (panel.shape[1] - width) // 2
    y = (panel.shape[0] - height) // 2
    panel[y:y + height, x:x + width] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def compose_demo(sample):
    width, height = VIDEO_SIZE
    canvas = np.full((height, width, 3), bgr_color("#101721"), dtype=np.uint8)
    left, top, camera_width, pane_height = 16, 63, 900, 611
    camera_panel = canvas[top:top + pane_height, left:left + camera_width]
    camera_panel[:] = bgr_color(DARK)
    frame = sample.frame
    detection = frame.detection
    overlay = camera_overlay(frame.image, detection, camera_width, pane_height,
                             sample.mirror, sample.names, sample.fingers, sample.dense_face, sample.selected)
    place_image(camera_panel, overlay)

    pane_left = left + camera_width + 12
    skeleton_panel = canvas[top:top + pane_height, pane_left:-16]
    skeleton_panel[:] = bgr_color(DARK)
    body = detection.body
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_color = bgr_color("#eef5fb")
    part = None
    if sample.selected == SKELETON_VIEW:
        draw_body_panel(skeleton_panel, body, sample)
    else:
        part = find_part(detection, sample.selected, sample.fingers)
        if part is not None:
            crop = focus_overlay(frame.image, part, sample.selected, skeleton_panel.shape[1], pane_height, sample.mirror)
            place_image(skeleton_panel, crop)
        else:
            cv2.putText(skeleton_panel, "Out of tracking view", (32, pane_height // 2), font, 0.55,
                        text_color, 1, cv2.LINE_AA)
    cv2.putText(canvas, "Full-Body Tracker", (left, 40), font, 0.9, text_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, sample.selected, (pane_left, 40), font, 0.68, text_color, 2, cv2.LINE_AA)
    body_count = int(body.visible.sum()) if body is not None else 0
    footer = f"{body_count}/33 body landmarks"
    if detection.face is not None:
        footer += f"   |   {int(detection.face.visible.sum())}/{FACE_POINTS} face landmarks"
    if sample.fingers:
        footer += f"   |   {len(detection.hands)}/2 hands"
    if detection.gesture:
        footer += f"   |   {detection.gesture}"
    cv2.putText(canvas, footer, (left, 703), font, 0.55, text_color, 1, cv2.LINE_AA)
    if part is not None:
        cv2.putText(canvas, f"{len(part.points)} tracked points", (pane_left, 703), font, 0.55,
                    text_color, 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


class DemoRecorder:
    def __init__(self, path: Path, first_frame: DemoFrame):
        self.path = path
        self.latest = first_frame
        self.lock = Lock()
        self.stopping = Event()
        self.done = Event()
        self.error = None

    def start(self):
        Thread(target=self.encode, name="demo-recorder", daemon=True).start()

    def present(self, frame):
        with self.lock:
            self.latest = frame

    def stop(self):
        self.stopping.set()

    def encode(self):
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.path.parent, prefix=".tracker-demo-",
                                    suffix=".mp4", delete=False) as output:
                temporary = Path(output.name)
            writer = imageio_ffmpeg.write_frames(
                str(temporary), VIDEO_SIZE, fps=VIDEO_FPS, codec="libx264", quality=7,
                pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                output_params=["-preset", "veryfast", "-movflags", "+faststart"], ffmpeg_timeout=5,
            )
            try:
                writer.send(None)
                self.write_frames(writer)
            finally:
                writer.close()
            if temporary.stat().st_size < 1024 or imageio_ffmpeg.count_frames_and_secs(str(temporary))[0] < 1:
                raise RuntimeError("The video encoder did not save a playable frame.")
            temporary.replace(self.path)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.error = str(error)
        finally:
            try:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            finally:
                self.done.set()

    def write_frames(self, writer):
        interval = 1 / VIDEO_FPS
        deadline = monotonic()
        previous = None
        while True:
            with self.lock:
                sample = self.latest
            if sample is not previous:
                pixels = compose_demo(sample)
                previous = sample
            writer.send(pixels)
            deadline = max(deadline + interval, monotonic() - interval)
            if self.stopping.wait(max(0, deadline - monotonic())):
                break
