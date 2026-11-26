"""Use visible body wrists to recover hands missed by the full-frame model."""

from dataclasses import dataclass

import cv2
import numpy as np


HAND_GUIDES = (
    ("Left", 15, 13, (17, 19, 21)),
    ("Right", 16, 14, (18, 20, 22)),
)
HAND_WRISTS = {side: wrist for side, wrist, _, _ in HAND_GUIDES}
INPUT_SIZE = 224


@dataclass(frozen=True)
class HandPose:
    image: np.ndarray
    side: str


class WristHandLandmarker:
    """Run the OpenCV Zoo hand landmark model on a rotated wrist-centered crop."""

    def __init__(self, model_path):
        model = np.frombuffer(model_path.read_bytes(), dtype=np.uint8)
        self.network = cv2.dnn.readNetFromONNX(model)

    def complete(self, rgb, points, visible, detected):
        height, width = rgb.shape[:2]
        dimensions = np.array((width, height))
        points = points[:, :2] * dimensions
        hands = list(detected)
        for side, wrist_index, elbow_index, tip_indices in HAND_GUIDES:
            if len(hands) >= 2:
                break
            if not visible[wrist_index]:
                continue
            wrist = points[wrist_index]
            tips = [index for index in tip_indices if visible[index]]
            if len(tips) >= 2:
                direction = np.median(points[tips], axis=0) - wrist
            elif visible[elbow_index]:
                direction = 0.55 * (wrist - points[elbow_index])
            else:
                continue
            reach = np.linalg.norm(direction)
            if not 5 <= reach <= 0.45 * min(dimensions):
                continue
            if any(
                hand.side == side or np.linalg.norm(hand.image[0, :2] * dimensions - wrist) < reach
                for hand in hands
            ):
                continue
            hand = self.infer(rgb, wrist, direction, reach, dimensions)
            if hand is None and reach < 0.055 * min(dimensions):
                hand = self.infer(rgb, wrist, direction, reach, dimensions, scale=3.6, offset=1.1)
            if hand is not None and all(
                np.linalg.norm((other.image[0, :2] - hand[0, :2]) * dimensions) > 0.55 * reach
                for other in hands
            ):
                hands.append(HandPose(hand, side))
        return tuple(hands)

    def recover(self, rgb, recent, detected):
        height, width = rgb.shape[:2]
        dimensions = np.array((width, height))
        hands = list(detected)
        for previous in recent:
            if len(hands) >= 2:
                break
            wrist, middle = previous.image[[0, 9], :2] * dimensions
            direction = middle - wrist
            reach = np.linalg.norm(direction)
            if not 5 <= reach <= 0.45 * min(dimensions):
                continue
            if any(hand.side == previous.side or
                   np.linalg.norm(hand.image[0, :2] * dimensions - wrist) < reach for hand in hands):
                continue
            points = self.infer(rgb, wrist, direction, reach, dimensions)
            if points is None:
                points = self.infer(rgb, wrist, direction, reach, dimensions, scale=3.6, offset=1.1)
            if points is not None:
                hands.append(HandPose(points, previous.side))
        return tuple(hands)

    def infer(self, rgb, wrist, direction, reach, dimensions, scale=4.2, offset=0.55):
        # Leave room for a curled hand and the thumb even when the body points cluster.
        side_length = min(scale * reach, 1.1 * min(dimensions))
        center = wrist + offset * direction
        down = -direction / reach
        right = (down[1], -down[0])
        axes = np.array((right, down)) * (INPUT_SIZE / side_length)
        affine = np.column_stack((axes, INPUT_SIZE / 2 - axes @ center))
        crop = cv2.warpAffine(rgb, affine, (INPUT_SIZE, INPUT_SIZE))
        if np.ptp(crop[::8, ::8], axis=(0, 1)).max() <= 3:
            return None
        self.network.setInput(crop[None].astype(np.float32) / 255.0)
        landmark_output, presence_output = self.network.forward(("Identity", "Identity_1"))
        presence = float(presence_output.item())
        if not 0.8 <= presence <= 1.0:
            return None

        landmarks = landmark_output.reshape(21, 3).astype(float)
        inverse = cv2.invertAffineTransform(affine)
        xy = landmarks[:, :2] @ inverse[:, :2].T + inverse[:, 2]
        if not np.isfinite(landmarks).all() or np.linalg.norm(xy[0] - wrist) > 0.35 * side_length:
            return None
        normalized = xy / dimensions
        in_frame = ((normalized >= 0) & (normalized <= 1)).all(axis=1)
        if not in_frame[0] or in_frame.sum() < 12:
            return None
        depth = landmarks[:, 2] * side_length / (INPUT_SIZE * dimensions[0])
        return np.column_stack((normalized, depth))
