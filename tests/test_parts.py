from unittest import TestCase

import numpy as np

from full_body_tracker.face import EYE_GUIDES, FACE_POINTS, IRIS_INDICES, FacePose, face_visibility
from full_body_tracker.hands import HandPose
from full_body_tracker.landmarks import LandmarkFilter
from full_body_tracker.parts import find_part
from full_body_tracker.tracking import BodyPose, Detection
from full_body_tracker.views import focus_overlay


class PartTests(TestCase):
    def test_eye_region_excludes_iris_when_lids_are_closed(self):
        points = np.tile([0.5, 0.5, 0.0], (FACE_POINTS, 1))
        for index, (_, _, corners, lids) in enumerate(EYE_GUIDES):
            shift = index * 0.20
            points[list(corners), 0] = (0.30 + shift, 0.39 + shift)
            points[list(lids), :2] = ((0.34 + shift, 0.48), (0.34 + shift, 0.51))
        visible = face_visibility(points, (800, 600))
        self.assertTrue(visible.all())
        detection = Detection(None, (), None, None, FacePose(points, visible))
        self.assertEqual(len(find_part(detection, "Left eye").points), 21)
        self.assertEqual(len(find_part(detection, "Left iris").points), 5)

        left_lids = list(EYE_GUIDES[0][3])
        points[left_lids, 1] = (0.50, 0.503)
        visible = face_visibility(points, (800, 600))
        self.assertFalse(visible[list(IRIS_INDICES["Left iris"])].any())
        self.assertTrue(visible[list(IRIS_INDICES["Right iris"])].all())
        detection = Detection(None, (), None, None, FacePose(points, visible))
        self.assertIsNone(find_part(detection, "Left iris"))
        self.assertEqual(len(find_part(detection, "Left eye").points), 16)

    def test_inspector_uses_available_anatomical_points(self):
        image = np.tile([0.47, 0.53, 0.0], (33, 1))
        visible = np.ones(33, dtype=bool)
        visible[27] = False
        body = BodyPose(image, image.copy(), visible)
        hand = HandPose(np.tile([0.32, 0.71, 0.0], (21, 1)), "Right")
        detection = Detection(body, (hand,), None, None)
        self.assertEqual(len(find_part(detection, "Right ring finger").points), 4)
        self.assertEqual(len(find_part(detection, "Right hand").points), 21)
        self.assertEqual(len(find_part(detection, "Right hand", show_hands=False).points), 4)
        self.assertEqual(len(find_part(detection, "Left foot").points), 2)
        self.assertIsNone(find_part(detection, "Left ankle"))
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        patch = focus_overlay(frame, find_part(detection, "Right hand"), "Right hand", 240, 180, True)
        self.assertTrue(patch.any())
        self.assertGreater(patch[:, :, 0].max(), patch[:, :, 1].max())

    def test_smoother_removes_lost_points_and_restarts_when_visible(self):
        smoother = LandmarkFilter()
        points = np.array([[0.3, 0.5, 0.0]])
        self.assertEqual(smoother.update(points, np.array([True]), 0)[0, 0], 0.3)
        detected = smoother.update(points + 0.1, np.array([True]), 40)
        self.assertGreater(detected[0, 0], 0.3)
        self.assertLess(detected[0, 0], 0.4)
        self.assertTrue(np.isnan(smoother.update(points, np.array([False]), 80)).all())
        np.testing.assert_allclose(smoother.update(points + 0.2, np.array([True]), 120), points + 0.2)
