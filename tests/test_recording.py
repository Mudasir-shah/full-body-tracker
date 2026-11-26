from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from full_body_tracker.recording import DemoFrame, DemoRecorder, VIDEO_SIZE
from full_body_tracker.stream import TrackedFrame
from full_body_tracker.tracking import Detection


class RecordingTests(TestCase):
    def setUp(self):
        image = np.zeros((90, 160, 3), dtype=np.uint8)
        frame = TrackedFrame(image, Detection(None, (), None, None), 24.0, 10.0)
        self.sample = DemoFrame(frame, False, False, True, 0, 13)

    def test_demo_encodes_a_playable_mp4(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "demo.mp4"
            recorder = DemoRecorder(path, self.sample)
            recorder.start()
            recorder.stop()
            self.assertTrue(recorder.done.wait(12), "The encoder did not finish.")
            self.assertIsNone(recorder.error)
            capture = cv2.VideoCapture(str(path))
            try:
                read, image = capture.read()
                self.assertTrue(read)
                self.assertEqual((image.shape[1], image.shape[0]), VIDEO_SIZE)
            finally:
                capture.release()

    def test_encoding_failure_keeps_the_existing_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "demo.mp4"
            path.write_bytes(b"existing clip")
            recorder = DemoRecorder(path, self.sample)
            with patch("full_body_tracker.recording.imageio_ffmpeg.write_frames",
                       side_effect=RuntimeError("Encoder unavailable")):
                recorder.encode()
            self.assertTrue(recorder.done.is_set())
            self.assertEqual(recorder.error, "Encoder unavailable")
            self.assertEqual(path.read_bytes(), b"existing clip")
            self.assertEqual(list(Path(directory).iterdir()), [path])
