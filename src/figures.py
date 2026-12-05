import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

COLORS = ("#2196d3", "#4bb54f")


def save(fig, path):
    fig.savefig(path, dpi=240, pil_kwargs={"quality": 94})
    plt.close(fig)


def calibration_figure(path, reference, ground, wall, previews):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.7), layout="constrained")
    for ax, image in zip(axes, (previews[1], previews[7], reference)):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_axis_off()
    axes[0].set_title("Checkerboard view 2")
    axes[1].set_title("Checkerboard view 8")
    axes[2].set_title("Reference plane markers")
    for corners, color in zip((ground, wall), COLORS):
        closed = np.vstack((corners, corners[0]))
        axes[2].plot(*closed.T, color=color, lw=1)
        axes[2].scatter(*corners.T, marker="+", c=color, s=28, linewidths=1.2)
    save(fig, path)


def shadow_figure(path, frames, lines, regions, times, examples, frame_ids):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.3), layout="constrained")
    for ax, index in zip(axes.flat, examples):
        ax.imshow(frames[index], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Frame {frame_ids[index]}")
        for line, region, color in zip(lines[:, index], regions, COLORS):
            a, b, c = line
            x0, y0, x1, y1 = region
            y = np.array([y0, y1])
            ax.add_patch(
                Rectangle(
                    (x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, alpha=0.65
                )
            )
            ax.plot(-(b * y + c) / a, y, color=color, lw=2)
    ax = axes[1, 1]
    palette = plt.get_cmap("turbo", 32).with_extremes(bad="#292929")
    image = ax.imshow(times + frame_ids[0], cmap=palette, interpolation="none")
    bar = fig.colorbar(
        image, ax=ax, orientation="horizontal", fraction=0.045, pad=0.035
    )
    bar.set_label("Frame")
    ax.set_title("Shadow crossing time")
    for ax in axes.flat:
        ax.set_axis_off()
    save(fig, path)


def geometry_figure(path, points, poses, examples, frame_ids, dimensions):
    fig = plt.figure(figsize=(8.8, 3.7), layout="constrained")
    ax = fig.add_subplot(projection="3d", proj_type="ortho")
    width, height = dimensions
    corners = np.array([[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]])
    to_ground, origin = poses[0]
    boards = [(corners @ r.T + t - origin) @ to_ground for r, t in poses]
    for board in boards:
        ax.add_collection3d(
            Poly3DCollection(
                [board], facecolors="#dddddd", edgecolors="#6c6c6c", alpha=0.3
            )
        )
    for index, color in zip(examples, ("#3182bd", "#d97706", "#8e4a8f")):
        segment = (points[index] - origin) @ to_ground
        ax.add_collection3d(
            Poly3DCollection([segment[[0, 1, 3, 2]]], facecolors=color, alpha=0.23)
        )
        ax.plot(*segment[:2].T, color=color, lw=2, label=f"Frame {frame_ids[index]}")
        ax.plot(*segment[2:].T, color=color, lw=2)
        ax.scatter(*segment.T, s=13, c=color, depthshade=False)
    ax.auto_scale_xyz(*np.concatenate(boards).T)
    ax.set_box_aspect(np.ptp([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()], axis=1))
    ax.view_init(elev=23, azim=-60)
    ax.set(xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.20, 0.98), frameon=False)
    save(fig, path)


def draw_cloud(ax, points, values, elev, azim, limits=None):
    colors = np.repeat((values / 255)[:, None], 3, axis=1)
    ax.set_facecolor("#293443")
    ax.scatter(*points.T, s=0.55, c=colors, depthshade=False, linewidths=0)
    if limits is not None:
        ax.set(xlim=limits[:, 0], ylim=limits[:, 1], zlim=limits[:, 2])
    ax.set_box_aspect(
        np.ptp([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()], axis=1),
        zoom=1.55 if limits is None else 1.36,
    )
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def cloud_figure(path, points, values):
    fig = plt.figure(figsize=(9.2, 4), layout="constrained")
    for i, (elev, azim) in enumerate(((33, -94), (36, -55)), 1):
        ax = fig.add_subplot(1, 2, i, projection="3d", proj_type="ortho")
        draw_cloud(ax, points, values, elev, azim)
    save(fig, path)


def cloud_comparison(path, clouds):
    fig = plt.figure(figsize=(7.2, 3.4), layout="constrained")
    all_points = np.concatenate([points for _, points, _ in clouds])
    limits = np.stack((all_points.min(axis=0) - 8, all_points.max(axis=0) + 8))
    for index, (title, points, values) in enumerate(clouds, 1):
        ax = fig.add_subplot(1, 2, index, projection="3d", proj_type="ortho")
        draw_cloud(ax, points, values, 36, -65, limits)
        ax.set_title(title)
    save(fig, path)


def separation_figure(path, panels, covered):
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 4.9), layout="constrained")
    for index, (ax, (title, image)) in enumerate(zip(axes.flat, panels)):
        if index >= 2:
            image = np.where(covered[..., None], np.clip(image, 0, 1), 0.16)
        ax.imshow(image)
        ax.set_title(title)
        ax.set_axis_off()
    save(fig, path)
