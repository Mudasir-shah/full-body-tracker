"""Map reported landmarks to the anatomical regions shown in the inspector."""

from dataclasses import dataclass

import numpy as np

from .face import FACE_GROUPS, FACE_REGIONS
from .landmarks import in_frame
from .tracking import BODY_CONNECTIONS, HAND_CONNECTIONS, LANDMARK_NAMES


SKELETON_VIEW = "3D skeleton"
BODY_REGIONS = {name: (index,) for index, name in enumerate(LANDMARK_NAMES)}
BODY_REGIONS.update({
    "Torso": (11, 12, 23, 24),
    "Left arm": (11, 13, 15), "Right arm": (12, 14, 16),
    "Left leg": (23, 25, 27, 29, 31), "Right leg": (24, 26, 28, 30, 32),
    "Left foot": (27, 29, 31), "Right foot": (28, 30, 32),
    "Left hand": (15, 17, 19, 21), "Right hand": (16, 18, 20, 22),
})
HAND_REGIONS = {
    "hand": tuple(range(21)), "wrist": (0,),
    "thumb": (1, 2, 3, 4),
    "index finger": (5, 6, 7, 8),
    "middle finger": (9, 10, 11, 12),
    "ring finger": (13, 14, 15, 16),
    "little finger": (17, 18, 19, 20),
}
PART_NAMES = (
    SKELETON_VIEW,
    *dict.fromkeys(
        (*FACE_REGIONS, *(f"{side} {name}" for side in ("Left", "Right") for name in HAND_REGIONS),
         *BODY_REGIONS)
    ),
)


@dataclass(frozen=True)
class Part:
    points: np.ndarray
    lines: tuple


def part_from_indices(points, visible, indices, connections):
    selected = {index for index in indices if visible[index]}
    if not selected:
        return None
    lines = tuple((points[a], points[b]) for a, b in connections if a in selected and b in selected)
    return Part(points[sorted(selected)], lines)


def find_part(detection, name, show_hands=True):
    face = detection.face
    if face is not None and name in FACE_REGIONS:
        indices = FACE_REGIONS[name]
        lines = FACE_GROUPS.get(name, ())
        if name in ("Left eye", "Right eye"):
            iris = name.replace("eye", "iris")
            indices += FACE_REGIONS[iris]
            lines += FACE_GROUPS[iris]
        if name == "Face":
            lines = tuple(edge for group in FACE_GROUPS.values() for edge in group)
        part = part_from_indices(face.image, face.visible, indices, lines)
        if part is not None:
            return part

    if show_hands:
        side, _, part_name = name.partition(" ")
        for hand in detection.hands:
            if hand.side == side and part_name in HAND_REGIONS:
                part = part_from_indices(hand.image, in_frame(hand.image), HAND_REGIONS[part_name], HAND_CONNECTIONS)
                if part is not None:
                    return part

    body = detection.body
    if body is not None and name in BODY_REGIONS:
        return part_from_indices(body.image, body.visible, BODY_REGIONS[name], BODY_CONNECTIONS)
    return None
