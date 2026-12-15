"""Seeded homography refits, including the zero-noise control."""
from __future__ import annotations

import numpy as np
from . import kinematic_transit as kt
from . import pseudo_positive_gate as pg

DEV = kt.DEV
SIGMAS, DRAWS, SEED = (0.0, 2.0, 5.0, 10.0, 20.0), 3, 20261023


def grid_points(width, height, n=5):
    xs, ys = np.linspace(0.1, 0.9, n) * width, np.linspace(0.1, 0.9, n) * height
    return np.array([[x, y] for y in ys for x in xs], dtype=np.float64)


def refit(calibration, size, sigma, rng):
    """(H', K, D): H refitted from the grid's ground points and the noisy image points."""
    import cv2  # type: ignore
    h, k, d = calibration
    image = grid_points(*size)
    ground = pg.to_ground(image, (h, None, None))           # the grid is already in the undistorted image
    noisy = image + (rng.normal(0.0, sigma, image.shape) if sigma > 0 else 0.0)
    h2, _ = cv2.findHomography(ground, noisy, 0)
    return h2 / h2[2, 2], k, d


def camera_seed(camera, sigma, draw):
    return [SEED, int(camera[1:]), int(round(10 * sigma)), draw]
SIZES = {}


def image_size(scene, camera):
    import cv2  # type: ignore
    key = (scene, camera)
    if key not in SIZES:
        split = "train" if scene in DEV else "validation"
        shape = cv2.imread(str(pg.CITYFLOW / split / scene / camera / "roi.jpg"), cv2.IMREAD_GRAYSCALE).shape
        SIZES[key] = (shape[1], shape[0])
    return SIZES[key]
