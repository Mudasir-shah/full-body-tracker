from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from full_body_tracker.hands import HandPose, WristHandLandmarker
from full_body_tracker.tracking import BodyPose, BodyTracker, LandmarkFilter, PoseLabel, recognize_pose


class TrackingTests(TestCase):
    def test_tracking_hands_when_no_body_is_visible(self):
        tracker = BodyTracker(Path("."))
        tracker.last_timestamp = -1
        tracker.pose_tracker = Mock()
        tracker.pose_tracker.detect_for_video.return_value = SimpleNamespace(pose_landmarks=[])
        tracker.image_filter = LandmarkFilter()
        tracker.world_filter = LandmarkFilter()
        tracker.label = PoseLabel()
        tracker.hand_error = None
        tracker.wrist_error = None
        hand = HandPose(np.zeros((21, 3)), "Left")
        tracker.detect_hands = Mock(return_value=(hand,))

        image = np.zeros((64, 96, 3), dtype=np.uint8)
        result = tracker.process(image, 0, finger_detail=True)
        self.assertIsNone(result.body)
        self.assertIs(result.hands[0], hand)
        self.assertEqual(tracker.process(image, 40, finger_detail=False).hands, ())
        tracker.detect_hands.assert_called_once()

    def test_wrist_crop_maps_landmarks_back_to_the_frame(self):
        model = WristHandLandmarker.__new__(WristHandLandmarker)
        model.network = Mock()
        crop_landmarks = np.full((21, 3), (112.0, 112.0, 0.0))
        crop_landmarks[0, 1] = 112.0 + 27.5 * 224 / 210
        model.network.forward.return_value = (
            crop_landmarks.reshape(1, 63), np.array([[0.95]]),
        )
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[:, :160] = 60
        dimensions = np.array([640, 480])
        wrist = np.array([160.0, 300.0])
        direction = np.array([0.0, -50.0])
        result = model.infer(image, wrist, direction, 50, dimensions)
        self.assertEqual(result.shape, (21, 3))
        np.testing.assert_allclose(result[0, :2] * dimensions, wrist, atol=0.01)

        model.network.forward.return_value = (
            crop_landmarks.reshape(1, 63), np.array([[0.3]]),
        )
        self.assertIsNone(model.infer(image, wrist, direction, 50, dimensions))

    def test_standing_t_pose_and_visibility_gate(self):
        points = np.zeros((33, 3))
        world = np.zeros_like(points)
        for index, x in ((11, 0.43), (12, 0.57), (13, 0.32), (14, 0.68), (15, 0.2), (16, 0.8)):
            points[index, :2] = x, 0.25
        for hip, knee, ankle, x in ((23, 25, 27, -0.2), (24, 26, 28, 0.2)):
            for index, y in ((hip, 0), (knee, 0.45), (ankle, 0.9)):
                world[index] = x, y, 0
                points[index, 1] = 0.5 + 0.5 * y
        visible = np.ones(33, dtype=bool)
        body = BodyPose(points, world, visible)
        self.assertEqual(recognize_pose(body, 1280, 720), "T-pose")
        visible[27] = False
        self.assertIsNone(recognize_pose(body, 1280, 720))

    def test_pose_label_requires_a_hold(self):
        label = PoseLabel()
        self.assertIsNone(label.update("Squat", 0))
        self.assertIsNone(label.update("Squat", 180))
        self.assertEqual(label.update("Squat", 240), "Squat")
        self.assertIsNone(label.update("Squat", 800))
