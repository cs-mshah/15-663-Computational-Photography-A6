import argparse
from pathlib import Path

import cv2
import numpy as np

from calibration import pixel_rays, read_image
from figures import cloud_comparison, separation_figure
from run import CROP, REGIONS, scan_frames, scan_paths
from shadows import fit_line, foreground, reconstruct, shadow_times


def normalized_line(pixels, matrix, distortion):
    rays = pixel_rays(pixels, matrix, distortion)
    return fit_line(rays[:, :2])


def wall_from_seam(reference, floor, matrix, distortion):
    width_scale = reference.shape[1] / 1024
    x = np.r_[205:286, 810:875]
    x = np.unique(np.rint(x * width_scale).astype(int))
    top, bottom = np.rint(np.array([442, 457]) * width_scale).astype(int)
    vertical_gradient = np.diff(reference[top:bottom, x].astype(float), axis=0)
    y = top + vertical_gradient.argmax(axis=0) + 0.5
    seam = normalized_line(np.column_stack((x, y)), matrix, distortion)
    return floor - (floor @ floor) / (seam @ floor) * seam


def dual_shadow_planes(lines, regions, floor, wall, matrix, distortion):
    coefficients = np.full((len(lines), 3), np.nan)
    for index in np.flatnonzero(np.isfinite(lines).all(axis=(1, 2))):
        directions = []
        for (a, b, c), (_, top, _, bottom) in zip(lines[index], regions):
            y = np.linspace(top, bottom - 1, 32)
            x = -(b * y + c) / a
            edge = normalized_line(np.column_stack((x, y)), matrix, distortion)
            directions.append(edge / np.linalg.norm(edge))
        h, v = directions
        if abs(h @ v) >= 0.999:
            continue
        project_h = np.eye(3) - np.outer(h, h)
        project_v = np.eye(3) - np.outer(v, v)
        coefficients[index] = np.linalg.solve(
            project_h + project_v, project_h @ floor + project_v @ wall
        )
    return coefficients


def dual_reconstruction(paths, part1, output, low_res, contrast):
    with np.load(part1 / "intrinsic_calib.npz") as intr:
        matrix, distortion = intr["mtx"], intr["dist"]
    with np.load(part1 / "extrinsic_calib.npz") as extr:
        ground_pose = extr["rmat_h"], extr["tvec_h"][:, 0]
        wall_pose = extr["rmat_v"], extr["tvec_v"][:, 0]
    with np.load(part1 / "shadow_lines.npz") as archive:
        lines, frame_ids = archive["lines"], archive["frame_ids"]
    if not np.array_equal(frame_ids, [int(path.stem) for path in paths]):
        raise ValueError("Part 1 calibration does not match the scan frame IDs")

    frames = scan_frames(paths, low_res)
    height, width = frames.shape[1:]
    scale = np.tile([width / 1024, height / 768], 2)
    regions = np.rint(REGIONS * scale).astype(int)
    crop = np.rint(CROP * scale).astype(int)
    rotation, translation = ground_pose
    floor = rotation[:, 2] / (rotation[:, 2] @ translation)
    wall = wall_from_seam(frames[0], floor, matrix, distortion)
    coefficients = dual_shadow_planes(lines, regions, floor, wall, matrix, distortion)
    valid = np.isfinite(coefficients).all(axis=1)
    darkest, brightest = frames.min(axis=0), frames.max(axis=0)
    threshold = (darkest.astype(np.float32) + brightest) / 2
    times = shadow_times(frames, threshold, valid, brightest - darkest >= contrast)
    pixels, cloud = reconstruct(
        times, crop, coefficients, np.full(len(frames), -1.0), matrix, distortion
    )
    # Use the Part 1 foreground criteria for both clouds.
    points, keep = foreground(pixels, cloud, ground_pose, wall_pose, (height, width))
    pixels, points = pixels[keep], points[keep]
    if not len(points):
        raise ValueError("No foreground points survived dual-space reconstruction")
    values = frames[0, pixels[:, 1], pixels[:, 0]]

    with np.load(part1 / "frog_cloud.npz") as baseline:
        positions = baseline["points"]
        _, first, second = np.intersect1d(
            baseline["pixels"] @ [1, width], pixels @ [1, width], return_indices=True
        )
        shift = np.linalg.norm(positions[first] - points[second], axis=1)
        if len(shift):
            print(
                f"Shared pixels: {len(shift):,}; median change: {np.median(shift):.2f} mm"
            )
        cloud_comparison(
            output / "dual_comparison.jpg",
            (
                ("Part 1", positions, baseline["intensity"]),
                ("Dual space", points, values),
            ),
        )
    print(f"Dual space: {valid.sum()} planes, {len(points):,} points")


def linearize_srgb(values):
    s = values.astype(np.float32) / 255
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def display_srgb(values):
    return np.where(
        values <= 0.0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - 0.055
    )


def separate(paths, output, low_res):
    dark, light = None, None
    normal, shadow = None, None
    for path in paths:
        rgb = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2RGB)
        if low_res and rgb.shape[:2] != (384, 512):
            rgb = cv2.resize(rgb, (512, 384), interpolation=cv2.INTER_AREA)
        if normal is None:
            normal = rgb
            dark, light = rgb.copy(), rgb.copy()
        np.minimum(dark, rgb, out=dark)
        np.maximum(light, rgb, out=light)
        if path.stem == "000101":
            shadow = rgb

    if shadow is None:
        raise ValueError("The frog sequence must contain shadow frame 000101")
    indirect = linearize_srgb(dark)
    direct = linearize_srgb(light) - indirect
    change = cv2.cvtColor(light - dark, cv2.COLOR_RGB2GRAY)
    covered = change >= 15
    height, width = covered.shape
    x0, y0, x1, y1 = np.rint(
        np.array([225, 295, 845, 655]) * np.tile([width / 1024, height / 768], 2)
    ).astype(int)
    crop = np.s_[y0:y1, x0:x1]
    panels = [
        ("Without stick shadow", normal[crop]),
        ("Stick shadow, frame 101", shadow[crop]),
        ("Estimated direct", display_srgb(direct[crop])),
        ("Estimated indirect", display_srgb(indirect[crop])),
    ]
    separation_figure(output / "separation.jpg", panels, covered[crop])


def main():
    parser = argparse.ArgumentParser(description="Run the frog bonuses.")
    parser.add_argument(
        "--data", type=Path, required=True, help="Extracted course data"
    )
    parser.add_argument("--part1", type=Path, default=Path("data/part1"))
    parser.add_argument("--output", type=Path, default=Path("data/bonus"))
    parser.add_argument("--low-res", action="store_true")
    parser.add_argument("--contrast", type=float, default=30)
    args = parser.parse_args()
    if not 0 <= args.contrast <= 255:
        parser.error("--contrast must be between 0 and 255")
    paths = scan_paths(args.data / "frog", args.low_res)
    args.output.mkdir(parents=True, exist_ok=True)
    dual_reconstruction(paths, args.part1, args.output, args.low_res, args.contrast)
    separate(paths, args.output, args.low_res)


if __name__ == "__main__":
    main()
