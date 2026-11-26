"""Detect the dense face mesh and qualify eye and iris landmarks."""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from .landmarks import LandmarkFilter, coordinates, in_frame


FACE_POINTS = 478
FACE_CONNECTIONS = mp.tasks.vision.FaceLandmarksConnections


def edges(part):
    return tuple((edge.start, edge.end) for edge in getattr(FACE_CONNECTIONS, f"FACE_LANDMARKS_{part}"))


FACE_GROUPS = {
    "Face": edges("FACE_OVAL"),
    "Nose": edges("NOSE"),
    "Mouth": edges("LIPS"),
    "Left eyebrow": edges("LEFT_EYEBROW"),
    "Right eyebrow": edges("RIGHT_EYEBROW"),
    "Left eye": edges("LEFT_EYE"),
    "Right eye": edges("RIGHT_EYE"),
    "Left iris": edges("LEFT_IRIS"),
    "Right iris": edges("RIGHT_IRIS"),
}
FACE_MESH = edges("TESSELATION")
IRIS_INDICES = {"Left iris": tuple(range(473, 478)), "Right iris": tuple(range(468, 473))}
FACE_REGIONS = {name: tuple(sorted({index for edge in lines for index in edge})) for name, lines in FACE_GROUPS.items()}
FACE_REGIONS.update(IRIS_INDICES)
FACE_REGIONS.update({
    "Face": tuple(range(FACE_POINTS)), "Forehead": (10, 67, 109, 151, 297, 338),
    "Chin": (148, 152, 176, 377, 400), "Left cheek": (280, 330, 345), "Right cheek": (50, 101, 116),
})
EYE_GUIDES = (
    ("Left eye", "Left iris", (263, 362), (386, 374)),
    ("Right eye", "Right iris", (33, 133), (159, 145)),
)


@dataclass(frozen=True)
class FacePose:
    image: np.ndarray
    visible: np.ndarray


def face_visibility(points, frame_size):
    visible = in_frame(points)
    xy = points[:, :2] * frame_size
    for eye, iris, corners, lids in EYE_GUIDES:
        indices = np.array(corners + lids)
        width = np.linalg.norm(xy[corners[0]] - xy[corners[1]])
        aperture = np.linalg.norm(xy[lids[0]] - xy[lids[1]])
        if not visible[indices].all() or width < 7:
            visible[list(FACE_REGIONS[eye])] = False
        if not visible[indices].all() or width < 10 or aperture < 0.10 * width:
            visible[list(IRIS_INDICES[iris])] = False
    return visible


class FaceTracker:
    def __init__(self, model_file):
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_file.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.55,
            min_face_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.smoother = LandmarkFilter(cutoff=2.3, beta=8)

    def detect(self, image, timestamp, body=None):
        tile, origin, dimensions = face_input(image, body)
        result = self.landmarker.detect_for_video(tile, timestamp)
        if not result.face_landmarks:
            self.smoother.reset()
            return None
        points = coordinates(result.face_landmarks[0])
        if len(points) != FACE_POINTS:
            self.smoother.reset()
            return None
        frame_size = (image.width, image.height)
        points[:, :2] = (points[:, :2] * dimensions + origin) / frame_size
        points[:, 2] *= dimensions[0] / frame_size[0]
        visible = face_visibility(points, frame_size)
        return FacePose(self.smoother.update(points, visible, timestamp), visible)

    def close(self):
        self.landmarker.close()


def face_input(image, body):
    frame_size = np.array((image.width, image.height))
    if body is not None:
        head = body.image[:11, :2][body.visible[:11]] * frame_size
        if len(head) >= 4:
            span = np.ptp(head, axis=0).max()
            if 9 <= span < 0.18 * min(frame_size):
                radius = max(25, 1.18 * span)
                center = (head.min(axis=0) + head.max(axis=0)) / 2 - (0, 0.08 * span)
                origin = np.maximum(0, np.floor(center - radius)).astype(int)
                end = np.minimum(frame_size, np.ceil(center + radius)).astype(int)
                x, y = origin
                right, bottom = end
                crop = image.numpy_view()[y:bottom, x:right]
                rgb = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
                return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), origin, end - origin
    return image, np.zeros(2), frame_size
