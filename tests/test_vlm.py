from base64 import b64decode
import json
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from full_body_tracker.vlm import VLM_MODEL, describe_frame


def response(payload, status=200):
    return Mock(status=status, reason="Test response", read=Mock(return_value=json.dumps(payload).encode("utf-8")))


class VisionDescriptionTests(TestCase):
    def test_sends_a_snapshot_to_loopback_with_pose_context(self):
        with patch("full_body_tracker.vlm.HTTPConnection") as connect:
            client = connect.return_value
            client.getresponse.side_effect = (
                response({"models": [{"name": VLM_MODEL}]}),
                response({"message": {"content": "One hand is raised."}}),
            )
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            text = describe_frame(frame, ("Left iris", "Right hand"), selected="Left iris", port=11500)
            self.assertEqual(text, "One hand is raised.")
            connect.assert_called_once_with("127.0.0.1", 11500, timeout=90)
            first, last = client.request.call_args_list
            self.assertEqual(first.args, ("GET", "/api/tags"))
            self.assertEqual(last.args, ("POST", "/api/chat"))
            payload = json.loads(last.kwargs["body"])
            self.assertEqual(payload["model"], VLM_MODEL)
            message = payload["messages"][-1]
            self.assertIn("left iris is visible", message["content"])
            pixels = np.frombuffer(b64decode(message["images"][0]), dtype=np.uint8)
            decoded = cv2.imdecode(pixels, cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape, (360, 640, 3))
            client.close.assert_called_once()

    def test_skips_the_image_request_when_the_local_model_is_missing(self):
        with patch("full_body_tracker.vlm.HTTPConnection") as connect:
            client = connect.return_value
            client.getresponse.return_value = response({"models": []})
            with self.assertRaisesRegex(RuntimeError, "ollama pull"):
                describe_frame(np.zeros((8, 16, 3), dtype=np.uint8), ())
            client.request.assert_called_once_with("GET", "/api/tags")
