"""Shared visibility checks and motion-adaptive smoothing for landmarks."""

import numpy as np


def coordinates(points):
    return np.array([(point.x, point.y, point.z) for point in points], dtype=float)


def in_frame(points):
    xy = points[:, :2]
    return np.isfinite(points).all(axis=1) & (xy >= 0).all(axis=1) & (xy <= 1).all(axis=1)


class LandmarkFilter:
    """One Euro filter that resets each landmark when it is lost."""

    def __init__(self, cutoff=1.7, beta=4.0):
        self.cutoff = cutoff
        self.beta = beta
        self.previous = None
        self.filtered = None
        self.velocity = None
        self.visible = None
        self.timestamp = None

    def reset(self):
        self.timestamp = None

    def update(self, points, visible, timestamp):
        points = np.where(visible[:, None], points, 0.0)
        dt = (timestamp - self.timestamp) / 1000 if self.timestamp is not None else 0.0
        if 0 < dt <= 0.35 and points.shape == self.previous.shape:
            retained = (visible & self.visible)[:, None]
            rate = np.where(retained, (points - self.previous) / dt, 0.0)
            rate_alpha = 1 / (1 + 1 / (2 * np.pi * dt))
            velocity = rate_alpha * rate + (1 - rate_alpha) * self.velocity
            cutoff = self.cutoff + self.beta * np.linalg.norm(velocity, axis=1, keepdims=True)
            position_alpha = 1 / (1 + 1 / (2 * np.pi * cutoff * dt))
            self.filtered = np.where(retained, position_alpha * points + (1 - position_alpha) * self.filtered, points)
            self.velocity = np.where(retained, velocity, 0.0)
        else:
            self.filtered = points
            self.velocity = np.zeros_like(points)
        self.timestamp = timestamp
        self.previous = points
        self.visible = visible
        return np.where(visible[:, None], self.filtered, np.nan)
