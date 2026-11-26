"""Draw the camera overlay and project hip-centered pose into a rotatable view."""

import math
import sys

import cv2
import numpy as np

from .face import FACE_GROUPS, FACE_MESH, IRIS_INDICES
from .hands import HAND_WRISTS
from .landmarks import in_frame
from .parts import SKELETON_VIEW, find_part
from .tracking import BODY_CONNECTIONS, HAND_CONNECTIONS, LANDMARK_NAMES, LANDMARK_SIDES, MAJOR_JOINTS


LEFT = "#53b8ff"
RIGHT = "#ff526a"
CENTER = "#51e98d"
COLORS = {"Left": LEFT, "Right": RIGHT, "": CENTER}
DARK = "#0a111a"
FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"


def bgr_color(hex_color):
    red, green, blue = bytes.fromhex(hex_color[1:])
    return blue, green, red


def connection_color(a, b):
    side_a, side_b = LANDMARK_SIDES[a], LANDMARK_SIDES[b]
    return COLORS[side_a] if side_a == side_b else CENTER


def body_segments(points, usable):
    for a, b in BODY_CONNECTIONS:
        if usable[a] and usable[b]:
            yield points[a], points[b], connection_color(a, b)
    if usable[[0, 11, 12]].all():
        yield points[0], (points[11] + points[12]) / 2, CENTER


def fit_image(frame, canvas_width, canvas_height):
    height, width = frame.shape[:2]
    scale = min(canvas_width / width, canvas_height / height)
    if abs(scale - 1) < 1e-6:
        return frame.copy()
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=interpolation)


def to_image(points, width, height, mirror):
    mapped = points[:, :2] * (width - 1, height - 1)
    if mirror:
        mapped[:, 0] = (width - 1) - mapped[:, 0]
    return mapped


def pixel(point):
    return tuple(round(float(value)) for value in point)


def paint_line(image, a, b, color, thickness):
    cv2.line(image, pixel(a), pixel(b), (14, 17, 20), thickness + 3, cv2.LINE_AA)
    cv2.line(image, pixel(a), pixel(b), bgr_color(color), thickness, cv2.LINE_AA)


def paint_joint(image, position, color, radius):
    location = pixel(position)
    cv2.circle(image, location, radius + 2, (14, 17, 20), -1, cv2.LINE_AA)
    cv2.circle(image, location, radius, bgr_color(color), -1, cv2.LINE_AA)


def part_color(name):
    side = name.split(" ", 1)[0]
    return COLORS.get(side, CENTER)


def paint_labels(image, labels):
    font = cv2.FONT_HERSHEY_SIMPLEX
    height, width = image.shape[:2]
    scale = float(np.clip(width / 2100, 0.34, 0.48))
    occupied = []
    for text, position in labels:
        (text_width, text_height), _ = cv2.getTextSize(text, font, scale, 1)
        x, y = pixel(position)
        directions = (1, -1) if x >= width / 2 else (-1, 1)
        for horizontal, vertical in ((directions[0], -1), (directions[0], 1),
                                     (directions[1], -1), (directions[1], 1)):
            left = x + 9 if horizontal > 0 else x - 9 - text_width - 8
            top = y - text_height - 15 if vertical < 0 else y + 7
            right, bottom = left + text_width + 8, top + text_height + 8
            if left < 1 or top < 1 or right >= width or bottom >= height:
                continue
            if any(left < r + 2 and right > l - 2 and top < b + 2 and bottom > t - 2
                   for l, t, r, b in occupied):
                continue
            color = bgr_color(part_color(text))
            tip = (right, (top + bottom) // 2) if horizontal < 0 else (left, (top + bottom) // 2)
            cv2.line(image, (x, y), tip, color, 1, cv2.LINE_AA)
            cv2.rectangle(image, (left, top), (right, bottom), (19, 24, 30), -1)
            cv2.putText(image, text, (left + 4, top + text_height + 3), font, scale, (245, 249, 252), 1, cv2.LINE_AA)
            occupied.append((left, top, right, bottom))
            break


def face_overlay(image, face, mirror, dense):
    height, width = image.shape[:2]
    points = to_image(face.image, width, height, mirror)
    if dense:
        paths = [np.rint(points[[a, b]]).astype(np.int32) for a, b in FACE_MESH if face.visible[a] and face.visible[b]]
        if paths:
            cv2.polylines(image, paths, False, (69, 142, 51), 1, cv2.LINE_AA)
    for name, connections in FACE_GROUPS.items():
        color = bgr_color(part_color(name))
        used = set()
        for a, b in connections:
            if face.visible[a] and face.visible[b]:
                cv2.line(image, pixel(points[a]), pixel(points[b]), color, 1, cv2.LINE_AA)
                used.update((a, b))
        for index in used:
            cv2.circle(image, pixel(points[index]), 1, color, -1, cv2.LINE_AA)
    for name, (center, *_) in IRIS_INDICES.items():
        if face.visible[center]:
            paint_joint(image, points[center], part_color(name), 2)


def part_bounds(part, width, height, mirror):
    points = to_image(part.points, width, height, mirror)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = max(13, 0.66 * np.ptp(points, axis=0).max(), 0.036 * min(width, height))
    left, top = np.maximum(0, np.floor(center - radius)).astype(int)
    right, bottom = np.minimum((width, height), np.ceil(center + radius)).astype(int)
    return left, top, right, bottom


def focus_overlay(frame, part, name, width, height, mirror):
    frame_height, frame_width = frame.shape[:2]
    left, top, right, bottom = part_bounds(part, frame_width, frame_height, False)
    crop = frame[top:bottom, left:right]
    image = fit_image(crop, width, height)
    if mirror:
        image = cv2.flip(image, 1)
    out_height, out_width = image.shape[:2]

    def to_crop(points):
        xy = to_image(points, frame_width, frame_height, False) - (left, top)
        xy *= ((out_width - 1) / max(1, right - left - 1), (out_height - 1) / max(1, bottom - top - 1))
        if mirror:
            xy[:, 0] = out_width - 1 - xy[:, 0]
        return xy

    color = part_color(name)
    for line in part.lines:
        a, b = to_crop(np.array(line))
        paint_line(image, a, b, color, 1)
    for point in to_crop(part.points):
        paint_joint(image, point, color, 3 if len(part.points) < 35 else 1)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def camera_overlay(frame, detection, canvas_width, canvas_height, mirror, names, show_hands,
                   dense_face=False, selected=SKELETON_VIEW):
    image = fit_image(frame, canvas_width, canvas_height)
    if mirror:
        image = cv2.flip(image, 1)
    height, width = image.shape[:2]
    labels = []
    face = detection.face
    body = detection.body
    if body is not None:
        points = to_image(body.image, width, height, mirror)
        usable = body.visible & np.isfinite(points).all(axis=1)
        if show_hands:
            usable[17:23] = False
            for hand in detection.hands:
                wrist = HAND_WRISTS.get(hand.side)
                if wrist is not None and usable[wrist] and in_frame(hand.image[[0, 9]]).all():
                    hand_points = to_image(hand.image[[0, 9]], width, height, mirror)
                    palm_length = np.linalg.norm(hand_points[1] - hand_points[0])
                    if np.linalg.norm(points[wrist] - hand_points[0]) <= max(12, 0.65 * palm_length):
                        points[wrist] = hand_points[0]
        if face is not None:
            usable[:11] = False
        for a, b, color in body_segments(points, usable):
            paint_line(image, a, b, color, 2)
        for index in np.flatnonzero(usable):
            radius = 4 if index in MAJOR_JOINTS else 2
            paint_joint(image, points[index], COLORS[LANDMARK_SIDES[index]], radius)
            if names and index in (*MAJOR_JOINTS, 2, 5):
                labels.append((LANDMARK_NAMES[index], points[index]))

    if face is not None:
        face_overlay(image, face, mirror, dense_face)
        if names:
            for name in ("Left eye", "Right eye", "Nose", "Mouth"):
                part = find_part(detection, name, show_hands)
                if part is not None:
                    anchor = to_image(part.points.mean(axis=0, keepdims=True), width, height, mirror)[0]
                    labels.append((name, anchor))
    if show_hands:
        for hand in detection.hands:
            points = to_image(hand.image, width, height, mirror)
            usable = np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1)
            usable &= (points <= (width - 1, height - 1)).all(axis=1)
            color = COLORS.get(hand.side, CENTER)
            for a, b in HAND_CONNECTIONS:
                if usable[a] and usable[b]:
                    paint_line(image, points[a], points[b], color, 1)
            for index in np.flatnonzero(usable):
                paint_joint(image, points[index], color, 3 if index in (4, 8, 12, 16, 20) else 2)
            if names and usable[0] and hand.side in HAND_WRISTS:
                labels.append((f"{hand.side} hand", points[0]))

    focus = find_part(detection, selected, show_hands) if selected != SKELETON_VIEW else None
    if focus is not None:
        left, top, right, bottom = part_bounds(focus, width, height, mirror)
        cv2.rectangle(image, (left, top), (right - 1, bottom - 1), bgr_color(part_color(selected)), 1, cv2.LINE_AA)
        labels = [(selected, to_image(focus.points.mean(axis=0, keepdims=True), width, height, mirror)[0])] + [
            pair for pair in labels if pair[0] != selected
        ]
    if labels:
        paint_labels(image, labels)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def project_skeleton(body, yaw, pitch, width, height):
    """Return projected floor lines, joint points and their visibility."""
    scale = min(width / 2.25, height / 2.25)
    angle_y, angle_x = math.radians(yaw), math.radians(pitch)
    cy, sy = math.cos(angle_y), math.sin(angle_y)
    cx, sx = math.cos(angle_x), math.sin(angle_x)

    def project(point):
        x, y, z = point
        rotated_x = cy * x + sy * z
        rotated_z = -sy * x + cy * z
        rotated_y = cx * y - sx * rotated_z
        return width * 0.5 + scale * rotated_x, height * 0.44 + scale * rotated_y

    floor = 1.0
    if body is not None:
        feet = body.world[[27, 28, 29, 30, 31, 32], 1]
        if np.isfinite(feet).any():
            floor = np.clip(np.nanmax(feet) + 0.08, 0.4, 1.2)
    grid = [
        (project((tick, floor, -0.64)), project((tick, floor, 0.64)))
        for tick in np.linspace(-0.88, 0.88, 9)
    ]
    grid.extend(
        (project((-0.88, floor, tick)), project((0.88, floor, tick)))
        for tick in np.linspace(-0.64, 0.64, 7)
    )
    if body is None:
        return grid, None, None
    usable = body.visible & np.isfinite(body.world).all(axis=1)
    points = np.array([project(point) for point in body.world])
    return grid, points, usable


def draw_3d(canvas, body, yaw, pitch):
    canvas.delete("projection")
    width = max(canvas.winfo_width(), 1)
    height = max(canvas.winfo_height(), 1)
    grid, points, usable = project_skeleton(body, yaw, pitch, width, height)
    for start, end in grid:
        canvas.create_line(*start, *end, fill="#233548", tags="projection")
    if usable is None or not usable.any():
        canvas.create_text(width * 0.5, height * 0.42, text="Your 3D skeleton appears here",
                           fill="#9cafc2", font=(FONT, 10), tags="projection")
        return

    for a, b, color in body_segments(points, usable):
        canvas.create_line(*a, *b, fill=color, width=2.4,
                           capstyle="round", tags="projection")
    for index in np.flatnonzero(usable):
        x, y = points[index]
        radius = 3.2 if index in MAJOR_JOINTS else 2
        canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                           fill=COLORS[LANDMARK_SIDES[index]], outline=DARK,
                           width=1, tags="projection")
