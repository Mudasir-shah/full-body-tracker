"""Capture a recent camera frame while inference and the UI run independently."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
import sys

import cv2
import numpy as np

from .tracking import BodyTracker, Detection


@dataclass(frozen=True)
class TrackedFrame:
    image: np.ndarray
    detection: Detection
    updates_per_second: float
    processed_ms: float


def put_latest(queue, value):
    try:
        queue.put_nowait(value)
    except Full:
        try:
            queue.get_nowait()
        except Empty:
            pass
        queue.put_nowait(value)


class TrackingSession:
    def __init__(self, source: int | Path, model_dir: Path, finger_detail=False, fast=False):
        self.source = source
        self.model_dir = model_dir
        self.fast = fast
        self.stopping = Event()
        self.done = Event()
        self.fingers = Event()
        self.set_finger_detail(finger_detail)
        self.results = Queue(maxsize=1)
        self.frames = Queue(maxsize=1)
        self.capture_done = Event()
        self.capture_error = None
        self.error = None
        self.status = "Loading pose model"
        self.recent_updates = deque(maxlen=30)
        self.origin = monotonic()

    @property
    def camera(self):
        return isinstance(self.source, int)

    def set_finger_detail(self, enabled):
        if enabled:
            self.fingers.set()
        else:
            self.fingers.clear()

    def start(self):
        Thread(target=self.run, name="pose-inference", daemon=True).start()

    def stop(self):
        self.stopping.set()

    def pop_latest(self):
        try:
            return self.results.get_nowait()
        except Empty:
            return None

    def run(self):
        try:
            with BodyTracker(self.model_dir, fast=self.fast) as tracker:
                if self.camera:
                    self.status = "Opening camera"
                    self.run_camera(tracker)
                else:
                    self.status = "Opening video"
                    self.run_video(tracker)
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self.error = str(error)
        finally:
            self.done.set()

    def run_camera(self, tracker):
        reader = Thread(target=self.read_camera, name="camera-reader", daemon=True)
        reader.start()
        try:
            while not self.stopping.is_set():
                try:
                    frame, acquired_at = self.frames.get(timeout=0.1)
                except Empty:
                    if self.capture_done.is_set():
                        if self.capture_error:
                            raise RuntimeError(self.capture_error)
                        break
                    continue
                elapsed_ms = round(1000 * (acquired_at - self.origin))
                self.infer(tracker, frame, elapsed_ms)
        finally:
            self.stop()
            reader.join()

    def read_camera(self):
        capture = None
        try:
            capture, frame = self.connect_camera()
            if capture is None:
                return
            last_good = monotonic()
            while not self.stopping.is_set():
                if frame is not None:
                    last_good = monotonic()
                    put_latest(self.frames, (frame, last_good))
                elif monotonic() - last_good >= 2:
                    raise RuntimeError("The camera stopped sending frames. Reconnect it and start again.")
                else:
                    self.stopping.wait(0.025)
                ok, frame = capture.read()
                if not ok:
                    frame = None
        except (OSError, RuntimeError, cv2.error) as error:
            self.capture_error = str(error)
        finally:
            if capture is not None:
                capture.release()
            self.capture_done.set()

    def connect_camera(self):
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY) if sys.platform == "win32" else (cv2.CAP_ANY,)
        for backend in backends:
            if self.stopping.is_set():
                return None, None
            capture = cv2.VideoCapture(self.source, backend)
            keep_open = False
            try:
                if not capture.isOpened():
                    continue
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                capture.set(cv2.CAP_PROP_FPS, 30)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for _ in range(5):
                    if self.stopping.is_set():
                        return None, None
                    ok, frame = capture.read()
                    if ok and frame is not None:
                        keep_open = True
                        return capture, frame
                    self.stopping.wait(0.04)
            finally:
                if not keep_open:
                    capture.release()
        raise RuntimeError(
            f"Camera {self.source} could not open. Check camera permissions, close any app using the webcam, "
            "or select a different camera number."
        )

    def run_video(self, tracker):
        capture = cv2.VideoCapture(str(self.source))
        try:
            if not capture.isOpened():
                raise RuntimeError("This video could not open. Try an MP4 file encoded with H.264.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps if 1 <= fps <= 240 else 30.0
            index = 0
            started = monotonic()
            while not self.stopping.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                position = index / fps
                if self.stopping.wait(max(0, started + position - monotonic())):
                    break
                self.infer(tracker, frame, round(1000 * position))
                index += 1
            if index == 0 and not self.stopping.is_set():
                raise RuntimeError("The video opened but no frames could be decoded.")
            self.status = "Video finished"
        finally:
            capture.release()

    def infer(self, tracker, frame, timestamp):
        started = monotonic()
        detection = tracker.process(frame, timestamp, finger_detail=self.fingers.is_set(), face_detail=True)
        finished = monotonic()
        self.recent_updates.append(finished)
        elapsed = finished - self.recent_updates[0]
        rate = (len(self.recent_updates) - 1) / elapsed if elapsed > 0 else 0.0
        put_latest(self.results, TrackedFrame(frame, detection, rate, 1000 * (finished - started)))
