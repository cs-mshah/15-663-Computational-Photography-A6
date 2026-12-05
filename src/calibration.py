import cv2
import numpy as np


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read {path}")
    return image


def calibrate_camera(paths, size):
    board = (6, 8)
    grid = np.zeros((board[0] * board[1], 3), dtype=np.float32)
    grid[:, :2] = np.mgrid[: board[0], : board[1]].T.reshape(-1, 2)
    corners, previews = [], []
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 80, 0.001)
    window = (8, 8) if size[0] >= 1024 else (4, 4)
    for path in paths:
        image = read_image(path)
        if image.shape[1::-1] != size:
            raise ValueError(f"Calibration and scan dimensions differ: {path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, points = cv2.findChessboardCorners(gray, board)
        if found:
            points = cv2.cornerSubPix(gray, points, window, (-1, -1), criteria)
            corners.append(points)
            cv2.drawChessboardCorners(image, board, points, found)
            previews.append(image[:, :, ::-1])
    if len(corners) < 10:
        raise ValueError(f"Found the checkerboard in {len(corners)} images; need 10")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        [grid] * len(corners), corners, size, None, None
    )
    return matrix, distortion, rms, previews


def calibrate_plane(gray, clicks, dimensions, matrix, distortion):
    width, height = dimensions
    world = np.array(
        [[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]],
        dtype=float,
    )
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 80, 0.001)
    window = (11, 11) if gray.shape[1] >= 1024 else (6, 6)
    pixels = cv2.cornerSubPix(
        gray,
        np.asarray(clicks, dtype=np.float32).reshape(-1, 1, 2),
        window,
        (-1, -1),
        criteria,
    )
    found, rotation, translation = cv2.solvePnP(world, pixels, matrix, distortion)
    if not found:
        raise ValueError("Could not estimate the reference plane pose")
    projected, _ = cv2.projectPoints(world, rotation, translation, matrix, distortion)
    rms = np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=2)))
    return cv2.Rodrigues(rotation)[0], translation[:, 0], pixels[:, 0], rms


def pixel_rays(pixels, matrix, distortion):
    pixels = np.ascontiguousarray(pixels, dtype=float).reshape(-1, 1, 2)
    normalized = cv2.undistortPoints(pixels, matrix, distortion)[:, 0]
    return np.column_stack((normalized, np.ones(len(normalized))))
