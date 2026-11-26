"""Full-body and optional finger landmarks, with time-stable pose labels."""

from dataclasses import dataclass
from contextlib import ExitStack

import cv2
import mediapipe as mp
import numpy as np

from .face import FacePose, FaceTracker
from .hands import HAND_WRISTS, HandPose, WristHandLandmarker
from .landmarks import LandmarkFilter, coordinates, in_frame
from .models import FACE_MODEL, FAST_POSE_MODEL, HAND_MODEL, POSE_MODEL, WRIST_MODEL


LANDMARK_NAMES = (
    "Nose", "Left inner eye", "Left eye", "Left outer eye", "Right inner eye",
    "Right eye", "Right outer eye", "Left ear", "Right ear", "Left mouth",
    "Right mouth", "Left shoulder", "Right shoulder", "Left elbow", "Right elbow",
    "Left wrist", "Right wrist", "Left little finger", "Right little finger",
    "Left index finger", "Right index finger", "Left thumb", "Right thumb",
    "Left hip", "Right hip", "Left knee", "Right knee", "Left ankle",
    "Right ankle", "Left heel", "Right heel", "Left foot tip", "Right foot tip",
)
BODY_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22),
    (18, 20), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29),
    (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),
)
MAJOR_JOINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32)
ARM_JOINTS = (11, 12, 13, 14, 15, 16)
LEG_JOINTS = (11, 12, 23, 24, 25, 26, 27, 28)
LANDMARK_SIDES = tuple(name.split()[0] if index else "" for index, name in enumerate(LANDMARK_NAMES))


@dataclass(frozen=True)
class BodyPose:
    image: np.ndarray
    world: np.ndarray
    visible: np.ndarray
    raw_image: np.ndarray | None = None
    guide_visible: np.ndarray | None = None

    @property
    def full_body_visible(self) -> bool:
        return bool(self.visible[list(MAJOR_JOINTS)].all())


@dataclass(frozen=True)
class Detection:
    body: BodyPose | None
    hands: tuple[HandPose, ...]
    gesture: str | None
    hand_error: str | None
    face: FacePose | None = None
    face_error: str | None = None


def body_point_visibility(landmarks):
    points = coordinates(landmarks)
    visibility = np.array([point.visibility if point.visibility is not None else 1 for point in landmarks])
    presence = np.array([point.presence if point.presence is not None else 1 for point in landmarks])
    on_screen = in_frame(points)
    visible = on_screen & (visibility >= 0.55) & (presence >= 0.5)
    guide_visible = on_screen & (visibility >= 0.36) & (presence >= 0.085)
    return points, visible, guide_visible


def joint_angle(points, a, joint, b):
    first = points[a] - points[joint]
    second = points[b] - points[joint]
    scale = np.linalg.norm(first) * np.linalg.norm(second)
    if not np.isfinite(scale) or scale < 1e-8:
        return np.nan
    cosine = np.clip(np.dot(first, second) / scale, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def recognize_pose(body, width, height):
    """Evaluate simple held poses using shoulder alignment and 3D knee angles."""
    knees = ()
    if body.visible[list(LEG_JOINTS)].all():
        knees = (
            joint_angle(body.world, 23, 25, 27),
            joint_angle(body.world, 24, 26, 28),
        )
        hips = (
            joint_angle(body.world, 11, 23, 25),
            joint_angle(body.world, 12, 24, 26),
        )
        if all(angle < 130 for angle in knees) and all(angle < 155 for angle in hips):
            return "Squat"

    if not body.visible[list(ARM_JOINTS)].all():
        return None

    image = body.image[:, :2] * (width, height)
    shoulders = image[[11, 12]]
    elbows = image[[13, 14]]
    wrists = image[[15, 16]]
    span = np.linalg.norm(shoulders[0] - shoulders[1])
    if span < 12:
        return None

    if ((shoulders[:, 1] - wrists[:, 1]) > 0.3 * span).all() and (
        (elbows[:, 1] - wrists[:, 1]) > 0.18 * span
    ).all():
        return "Both arms raised"

    near_level = np.abs(np.concatenate((elbows[:, 1], wrists[:, 1])) - np.tile(shoulders[:, 1], 2))
    outward = (wrists[:, 0] - shoulders[:, 0]) * np.sign(shoulders[:, 0] - shoulders[::-1, 0])
    straight = tuple(joint_angle(image, *arm) for arm in ((11, 13, 15), (12, 14, 16)))
    if (
        knees
        and all(angle > 155 for angle in knees)
        and (image[[25, 26], 1] > image[[23, 24], 1]).all()
        and (near_level < 0.3 * span).all()
        and (outward > 0.55 * span).all()
        and all(angle > 150 for angle in straight)
    ):
        return "T-pose"
    return None


class PoseLabel:
    """Require a consistent pose before showing it, including on release."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.active = None
        self.pending = None
        self.pending_since = 0
        self.previous_at = None

    def update(self, guess, timestamp):
        if self.previous_at is not None and timestamp - self.previous_at > 350:
            self.reset()
        self.previous_at = timestamp
        if guess != self.pending:
            self.pending = guess
            self.pending_since = timestamp
        if timestamp - self.pending_since >= 220:
            self.active = self.pending
        return self.active


class BodyTracker:
    def __init__(self, model_dir, fast=False):
        self.model_dir = model_dir
        self.pose_model = FAST_POSE_MODEL if fast else POSE_MODEL
        self.reset_session()

    def reset_session(self):
        self.resources = ExitStack()
        self.image_filter = LandmarkFilter()
        self.world_filter = LandmarkFilter()
        self.hand_filters = {side: LandmarkFilter(cutoff=2.1, beta=9) for side in HAND_WRISTS}
        self.recent_hands = {}
        self.label = PoseLabel()
        self.last_timestamp = -1
        self.hand_tracker = None
        self.wrist_tracker = None
        self.face_tracker = None
        self.recovery_pose_tracker = None
        self.recovery_pose_error = None
        self.hand_error = None
        self.wrist_error = None
        self.face_error = None

    def __enter__(self):
        self.pose_tracker = self.make_pose_tracker(self.pose_model)
        return self

    def make_pose_tracker(self, model):
        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=self.model_options(model),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        tracker = vision.PoseLandmarker.create_from_options(options)
        self.resources.callback(tracker.close)
        return tracker

    def __exit__(self, *exc):
        try:
            self.resources.close()
        finally:
            self.reset_session()

    def model_options(self, filename):
        model = self.model_dir / filename
        return mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes())

    def process(self, bgr, timestamp, finger_detail=False, face_detail=False):
        timestamp = max(int(timestamp), self.last_timestamp + 1)
        self.last_timestamp = timestamp
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.pose_tracker.detect_for_video(image, timestamp)
        pose = self.body_pose(result, timestamp)
        height, width = bgr.shape[:2]
        gesture = self.label.update(recognize_pose(pose, width, height), timestamp) if pose is not None else None
        hands = self.detect_hands(image, timestamp, pose) if finger_detail else self.stabilize_hands((), timestamp)
        if not finger_detail:
            self.recent_hands.clear()
        error = (self.hand_error or self.wrist_error) if finger_detail else None
        face = self.detect_face(image, timestamp, pose) if face_detail else None
        return Detection(pose, hands, gesture, error, face, self.face_error if face_detail else None)

    def detect_face(self, image, timestamp, pose):
        if self.face_error is not None:
            return None
        try:
            if self.face_tracker is None:
                self.face_tracker = FaceTracker(self.model_dir / FACE_MODEL)
                self.resources.callback(self.face_tracker.close)
            return self.face_tracker.detect(image, timestamp, pose)
        except (OSError, RuntimeError, ValueError) as error:
            self.face_error = str(error)
            return None

    def body_pose(self, result, timestamp):
        if not result.pose_landmarks:
            self.image_filter.reset()
            self.world_filter.reset()
            self.label.reset()
            return None

        landmarks = result.pose_landmarks[0]
        image_points, visible, guide_visible = body_point_visibility(landmarks)
        world_points = (
            coordinates(result.pose_world_landmarks[0])
            if result.pose_world_landmarks else np.full_like(image_points, np.nan)
        )
        return BodyPose(
            self.image_filter.update(image_points, visible, timestamp),
            self.world_filter.update(world_points, visible & np.isfinite(world_points).all(axis=1), timestamp),
            visible,
            image_points,
            guide_visible,
        )

    def detect_hands(self, image, timestamp, pose=None):
        hands = self.full_frame_hands(image, timestamp)
        guide = None
        close_up_wrist = False
        if pose is not None:
            wrists = list(HAND_WRISTS.values())
            if pose.raw_image is not None:
                # A weak wrist location can guide a crop. Only the hand model confirms the fingers.
                guide = (np.where(pose.visible[:, None], pose.image, pose.raw_image),
                         pose.visible | pose.guide_visible)
                close_up_wrist = not pose.full_body_visible and in_frame(pose.raw_image[wrists]).any()
            else:
                guide = (pose.image, pose.visible)
            if not guide[1][wrists].any():
                guide = None
        recent = [hand for seen, hand in self.recent_hands.values() if 0 < timestamp - seen <= 220]
        use_recovery_pose = close_up_wrist and self.pose_model != FAST_POSE_MODEL
        if len(hands) < 2 and self.wrist_error is None and (guide is not None or recent or use_recovery_pose):
            try:
                if self.wrist_tracker is None:
                    self.wrist_tracker = WristHandLandmarker(self.model_dir / WRIST_MODEL)
                rgb = image.numpy_view()
                if guide is not None:
                    hands = self.wrist_tracker.complete(rgb, *guide, hands)
                if recent and len(hands) < 2:
                    hands = self.wrist_tracker.recover(rgb, recent, hands)
                if not hands and use_recovery_pose:
                    hands = self.recover_close_up_hands(image, rgb, timestamp)
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                self.wrist_error = str(error)
        return self.stabilize_hands(hands, timestamp)

    def recover_close_up_hands(self, image, rgb, timestamp):
        if self.recovery_pose_error is not None:
            return ()
        try:
            if self.recovery_pose_tracker is None:
                self.recovery_pose_tracker = self.make_pose_tracker(FAST_POSE_MODEL)
            result = self.recovery_pose_tracker.detect_for_video(image, timestamp)
            if result.pose_landmarks:
                points, visible, _ = body_point_visibility(result.pose_landmarks[0])
                return self.wrist_tracker.complete(rgb, points, visible, ())
        except (OSError, RuntimeError, ValueError) as error:
            self.recovery_pose_error = str(error)
        return ()

    def full_frame_hands(self, image, timestamp):
        if self.hand_error:
            return ()
        try:
            if self.hand_tracker is None:
                vision = mp.tasks.vision
                options = vision.HandLandmarkerOptions(
                    base_options=self.model_options(HAND_MODEL),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                )
                self.hand_tracker = vision.HandLandmarker.create_from_options(options)
                self.resources.callback(self.hand_tracker.close)
            result = self.hand_tracker.detect_for_video(image, timestamp)
        except (OSError, ValueError, RuntimeError) as error:
            self.hand_error = str(error)
            return ()
        return tuple(
            HandPose(coordinates(points), categories[0].category_name if categories else "")
            for points, categories in zip(result.hand_landmarks, result.handedness)
        )

    def stabilize_hands(self, hands, timestamp):
        stable = []
        tracked_sides = set()
        for hand in hands:
            visible = in_frame(hand.image)
            if len(visible) != 21 or not visible[0] or visible.sum() < 9:
                continue
            if hand.side in self.hand_filters and hand.side not in tracked_sides:
                self.recent_hands[hand.side] = (timestamp, hand)
                smoother = self.hand_filters[hand.side]
                stable.append(HandPose(smoother.update(hand.image, visible, timestamp), hand.side))
                tracked_sides.add(hand.side)
            else:
                stable.append(HandPose(np.where(visible[:, None], hand.image, np.nan), hand.side))
        for side in self.hand_filters.keys() - tracked_sides:
            self.hand_filters[side].reset()
        return tuple(stable)
