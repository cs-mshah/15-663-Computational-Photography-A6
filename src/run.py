import argparse
from pathlib import Path

import cv2
import numpy as np

from calibration import calibrate_camera, calibrate_plane, read_image
from figures import calibration_figure, cloud_figure, geometry_figure, shadow_figure
from shadows import (
    foreground,
    points_on_plane,
    reconstruct,
    shadow_edge,
    shadow_planes,
    shadow_times,
)

RECTANGLE = (558.8, 303.2125)
H_CORNERS = [(147, 705), (886, 699), (839, 500), (209, 507)]
V_CORNERS = [(220, 363), (833, 353), (844, 30), (187, 44)]
REGIONS = [(75, 653, 975, 765), (180, 84, 876, 315)]
CROP = (305, 322, 815, 635)
EXAMPLES = (76, 101, 126)


def scan_paths(folder, low_res):
    candidates = [folder / "v1-lr"] if low_res else []
    candidates.extend([folder / "v1", folder])
    for candidate in candidates:
        paths = sorted(candidate.glob("*.jpg"))
        if paths:
            return paths
    raise FileNotFoundError(f"No frog JPGs in {folder}")


def scan_frames(paths, low_res):
    frames = []
    for path in paths:
        image = read_image(path)
        if low_res and image.shape[:2] != (384, 512):
            image = cv2.resize(image, (512, 384), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    return np.stack(frames)


def run(data, output, low_res, contrast):
    paths = scan_paths(data / "frog", low_res)
    frames = scan_frames(paths, low_res)
    size = frames.shape[:0:-1]
    scale = np.array(size) / (1024, 768)
    regions = np.rint(np.asarray(REGIONS) * np.tile(scale, 2)).astype(int)
    crop = np.rint(np.asarray(CROP) * np.tile(scale, 2)).astype(int)
    calib = data / ("calib-lr" if low_res else "calib")
    matrix, distortion, rms, previews = calibrate_camera(
        sorted(calib.glob("*.jpg")), size
    )
    h = calibrate_plane(frames[0], H_CORNERS * scale, RECTANGLE, matrix, distortion)
    v = calibrate_plane(frames[0], V_CORNERS * scale, RECTANGLE, matrix, distortion)
    output.mkdir(parents=True, exist_ok=True)
    plots = output / "figures"
    plots.mkdir(exist_ok=True)
    frames_ids = np.array([int(path.stem) for path in paths])
    np.savez(output / "intrinsic_calib.npz", mtx=matrix, dist=distortion, rms=rms)
    np.savez(
        output / "extrinsic_calib.npz",
        rmat_h=h[0],
        tvec_h=h[1][:, None],
        rmat_v=v[0],
        tvec_v=v[1][:, None],
        corners_h=h[2],
        corners_v=v[2],
        rms_h=h[3],
        rms_v=v[3],
    )
    brightest, darkest = frames.max(axis=0), frames.min(axis=0)
    threshold = (brightest.astype(np.float32) + darkest) / 2
    motion = brightest - darkest
    usable = motion >= 45
    for rect in [(95, 678, 195, 731), (835, 672, 940, 726)]:
        x0, y0, x1, y1 = np.rint(rect * np.tile(scale, 2)).astype(int)
        usable[y0:y1, x0:x1] = False
    lines = np.array(
        [
            [shadow_edge(frame - threshold, roi, usable) for frame in frames]
            for roi in regions
        ]
    )
    ground, back = [
        points_on_plane(edges, roi, pose[:2], matrix, distortion)
        for edges, roi, pose in zip(lines, regions, (h, v))
    ]
    points = np.concatenate((ground, back), axis=1)
    normals, offsets = shadow_planes(points)
    valid = np.isfinite(normals).all(axis=1)
    if not (valid[:-1] & valid[1:]).any():
        raise ValueError("No adjacent frames with two usable shadow edges")
    np.savez(
        output / "shadow_lines.npz",
        frame_ids=frames_ids,
        points=points,
        lines=lines.transpose(1, 0, 2),
        valid=valid,
    )
    np.savez(
        output / "shadow_planes.npz",
        frame_ids=frames_ids,
        p1=points[:, 0],
        normals=normals,
        offsets=offsets,
        valid=valid,
    )

    times = shadow_times(frames, threshold, valid, motion >= contrast)
    pixels, cloud = reconstruct(times, crop, normals, offsets, matrix, distortion)
    floor, keep = foreground(pixels, cloud, h[:2], v[:2], frames.shape[1:])
    pixels, floor = pixels[keep], floor[keep]
    if not len(floor):
        raise ValueError("No foreground points survived reconstruction")
    values = frames[0, pixels[:, 1], pixels[:, 0]]
    np.savez_compressed(
        output / "frog_cloud.npz",
        points=floor.astype(np.float32),
        intensity=values,
        pixels=pixels,
    )
    print(f"Checkerboard RMS {rms:.3f} px; board RMS {h[3]:.3f}, {v[3]:.3f} px")
    print(f"Valid planes: {valid.sum()}/{len(frames)}")
    print(f"Reconstructed points: {len(floor):,}")

    examples = [int(np.flatnonzero(frames_ids == frame)[0]) for frame in EXAMPLES]
    calibration_figure(plots / "calibration.jpg", frames[0], h[2], v[2], previews)
    shadow_figure(
        plots / "shadows.jpg", frames, lines, regions, times, examples, frames_ids
    )
    geometry_figure(
        plots / "geometry.jpg", points, (h[:2], v[:2]), examples, frames_ids, RECTANGLE
    )
    cloud_figure(plots / "frog.jpg", floor, values)


def main():
    parser = argparse.ArgumentParser(description="Reconstruct the supplied frog scan.")
    parser.add_argument(
        "--data", type=Path, required=True, help="Extracted course data"
    )
    parser.add_argument("--output", type=Path, default=Path("data/part1"))
    parser.add_argument("--low-res", action="store_true")
    parser.add_argument("--contrast", type=float, default=30)
    args = parser.parse_args()
    if not 0 <= args.contrast <= 255:
        parser.error("--contrast must be between 0 and 255")
    run(args.data, args.output, args.low_res, args.contrast)


if __name__ == "__main__":
    main()
