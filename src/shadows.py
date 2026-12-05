import cv2
import numpy as np

from calibration import pixel_rays


def fit_line(points):
    center = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    normal = axes[-1]
    return np.r_[normal, -normal @ center]


def shadow_edge(frame, region, usable):
    x0, y0, x1, y1 = region
    patch = frame[y0:y1, x0:x1]
    left, right = patch[:, :-1], patch[:, 1:]
    rise = right - left
    patch_mask = usable[y0:y1, x0:x1]
    crossing = (left < 0) & (right >= 0) & patch_mask[:, :-1] & patch_mask[:, 1:]
    strength = np.where(crossing, rise, 0)
    columns = strength.argmax(axis=1)
    rows = np.flatnonzero(strength.max(axis=1) >= 6)
    if len(rows) < 12:
        return np.full(3, np.nan)

    cols = columns[rows]
    x = cols - left[rows, cols] / rise[rows, cols]
    points = np.column_stack((x + x0, rows + y0))
    sample = points[np.linspace(0, len(points) - 1, min(len(points), 12), dtype=int)]
    i, j = np.triu_indices(len(sample), k=1)
    dx, dy = (sample[j] - sample[i]).T
    usable_pairs = (dy >= 8) & (np.abs(dx) <= 1.2 * dy)
    if not usable_pairs.any():
        return np.full(3, np.nan)

    slopes = dx[usable_pairs] / dy[usable_pairs]
    anchors = sample[i[usable_pairs]]
    residuals = (
        points[:, 0, None]
        - anchors[:, 0]
        - slopes * (points[:, 1, None] - anchors[:, 1])
    )
    votes = np.abs(residuals) <= 2.5
    count = votes.sum(axis=0)
    inliers = votes[:, count.argmax()]
    if inliers.sum() < max(12, 0.33 * patch.shape[0]):
        return np.full(3, np.nan)
    return fit_line(points[inliers])


def shadow_times(frames, threshold, valid, enough_contrast):
    times = np.full(threshold.shape, np.nan, dtype=np.float32)
    for index in np.flatnonzero(valid[:-1] & valid[1:]):
        before = frames[index] - threshold
        after = frames[index + 1] - threshold
        crossing = (before > 0) & (after <= 0) & enough_contrast & np.isnan(times)
        times[crossing] = index + before[crossing] / (
            before[crossing] - after[crossing]
        )
    missing = np.isnan(times)
    diameter, radius = (13, 4) if times.shape[1] >= 1024 else (7, 2)
    smoothed = cv2.bilateralFilter(np.where(missing, -1000, times), diameter, 2, radius)
    smoothed[missing] = np.nan
    return smoothed


def points_on_plane(lines, region, pose, matrix, distortion):
    points = np.full((len(lines), 2, 3), np.nan)
    valid = np.isfinite(lines).all(axis=1)
    if not valid.any():
        return points
    a, b, c = lines[valid].T
    _, top, _, bottom = region
    y = top + (bottom - top) * np.array([0.2, 0.8])
    x = -(b[:, None] * y + c[:, None]) / a[:, None]
    pixels = np.stack((x, np.broadcast_to(y, x.shape)), axis=-1)
    rays = pixel_rays(pixels, matrix, distortion).reshape(-1, 2, 3)
    rotation, translation = pose
    origin = -rotation.T @ translation
    directions = rays @ rotation
    distance = -origin[2] / directions[:, :, 2]
    local = origin + distance[:, :, None] * directions
    points[valid] = local @ rotation.T + translation
    return points


def shadow_planes(points):
    p1, p2, p3, p4 = points.transpose(1, 0, 2)
    h = p2 - p1
    v = p4 - p3
    cross = np.cross(h, v)
    length = np.linalg.norm(cross, axis=1)
    valid = length > 0.05 * np.linalg.norm(h, axis=1) * np.linalg.norm(v, axis=1)
    normal = np.full_like(cross, np.nan)
    normal[valid] = cross[valid] / length[valid, None]
    normal[normal[:, 0] < 0] *= -1
    offset = -np.einsum("ij,ij->i", p1, normal)
    return normal, offset


def reconstruct(times, crop, normals, offsets, matrix, distortion):
    x0, y0, x1, y1 = crop
    y, x = np.where(np.isfinite(times[y0:y1, x0:x1]))
    pixels = np.column_stack((x + x0, y + y0))
    if not len(pixels):
        return pixels, np.empty((0, 3))
    crossing = times[y + y0, x + x0]
    first = crossing.astype(int)
    weight = crossing - first
    last = np.ceil(crossing).astype(int)
    normal = normals[first] + weight[:, None] * (normals[last] - normals[first])
    offset = offsets[first] + weight * (offsets[last] - offsets[first])
    rays = pixel_rays(pixels, matrix, distortion)
    denominator = np.einsum("ij,ij->i", rays, normal)
    valid = np.abs(denominator) > 1e-6
    distance = -offset[valid] / denominator[valid]
    front = distance > 0
    return pixels[valid][front], (rays[valid] * distance[:, None])[front]


def foreground(pixels, points, ground_pose, wall_pose, shape):
    r_ground, t_ground = ground_pose
    r_wall, t_wall = wall_pose
    ground = (points - t_ground) @ r_ground
    height = ground[:, 2]
    wall_distance = (points - t_wall) @ r_wall[:, 2]
    inside = (
        (height > 10) & (height < 260) & (wall_distance > 40) & (wall_distance < 440)
    )

    x, y = pixels.T
    depth = np.zeros(shape, dtype=np.float32)
    depth[y[inside], x[inside]] = points[inside, 2]
    window = 5 if shape[1] >= 1024 else 3
    median = cv2.medianBlur(depth, window)[y, x]
    keep = inside & (median > 0) & (np.abs(points[:, 2] - median) < 25)
    return ground, keep
