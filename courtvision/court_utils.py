"""Shared half-court drawing and fixed-camera calibration utilities.

Court coordinates are metres: x spans the 15 m width, y runs from the
baseline (0) to half court (14). Image coordinates use the original frame's
top-left origin. A homography belongs to its calibrated camera view and
resolution; it is not a universal mapping for other videos.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib.patches import Rectangle, Arc


# Basketball Court Drawing Functions
# court size (official)
def get_court_settings():
    return {
        "width": 15.0,
        "length": 14.0,
        "hoop_y": 1.575,
        "paint_width": 4.9,
        "free_throw_y": 5.8,
        "free_throw_radius": 1.8,
        "three_point_radius": 6.75,
        "corner_offset": 0.90,
        "backboard_y": 1.2,
        "backboard_width": 1.8,
        "no_charge_radius": 1.3
    }

# Draw base court (aka rectangle)
def draw_court_base(ax, court):
    width = court["width"]
    length = court["length"]
    hoop_x = width / 2

    boundary = Rectangle(
        (0, 0), width, length,
        fill=False, edgecolor="black", linewidth=2
    )

    ax.add_patch(boundary)
    ax.scatter(hoop_x, court["hoop_y"],
               color="orange", s=80, label="Hoop")

    ax.set_xlim(-0.5, width + 0.5)
    ax.set_ylim(-0.5, length + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Court Width (m)")
    ax.set_ylabel("Court Length (m)")
    ax.grid(alpha=0.2)
    ax.legend()

# Draw Paint Area and Free Throw Line
def draw_paint_area(ax, court):
    width = court["width"]
    paint_width = court["paint_width"]
    free_throw_y = court["free_throw_y"]
    radius = court["free_throw_radius"]

    paint_x = (width - paint_width) / 2

    paint = Rectangle(
        (paint_x, 0),
        paint_width,
        free_throw_y,
        fill=False,
        edgecolor="black",
        linewidth=2
    )
    ax.add_patch(paint)

    free_throw_arc = Arc(
        (width / 2, free_throw_y),
        width=2 * radius,
        height=2 * radius,
        theta1=0,
        theta2=180,
        edgecolor="black",
        linewidth=2
    )
    ax.add_patch(free_throw_arc)


# Draw Three-Point Line
def draw_three_point_line(ax, court):
    hoop_x = court["width"] / 2
    hoop_y = court["hoop_y"]
    radius = court["three_point_radius"]

    left_x = court["corner_offset"]
    right_x = court["width"] - court["corner_offset"]

    dx = hoop_x - left_x
    dy = np.sqrt(radius**2 - dx**2)
    join_y = hoop_y + dy

    # straight corner lines
    ax.plot(
        [left_x, left_x], [0, join_y],
        color="black", linewidth=2.2,
        solid_capstyle="round", solid_joinstyle="round",
        antialiased=True
    )
    ax.plot(
        [right_x, right_x], [0, join_y],
        color="black", linewidth=2.2,
        solid_capstyle="round", solid_joinstyle="round",
        antialiased=True
    )

    # smooth arc
    theta_left = np.arccos((left_x - hoop_x) / radius)
    theta_right = np.arccos((right_x - hoop_x) / radius)

    theta = np.linspace(theta_left, theta_right, 400)

    arc_x = hoop_x + radius * np.cos(theta)
    arc_y = hoop_y + radius * np.sin(theta)

    ax.plot(
        arc_x, arc_y,
        color="black", linewidth=2.2,
        solid_capstyle="round", solid_joinstyle="round",
        antialiased=True
    )


# Draw Backboard and No-Charge Semicircle
def draw_basket_details(ax, court):
    center_x = court["width"] / 2
    hoop_y = court["hoop_y"]

    board_y = court["backboard_y"]
    board_half = court["backboard_width"] / 2
    radius = court["no_charge_radius"]

    # backboard
    ax.plot(
        [center_x - board_half, center_x + board_half],
        [board_y, board_y],
        color="black", linewidth=2.2,
        solid_capstyle="round", antialiased=True
    )

    # no-charge semicircle (clean version, no extra side lines)
    no_charge_arc = Arc(
        (center_x, hoop_y),
        width=2 * radius,
        height=2 * radius,
        theta1=0,
        theta2=180,
        edgecolor="black",
        linewidth=2.2
    )
    ax.add_patch(no_charge_arc)


# Court Display Styling
def style_court(ax, court):
    ax.set_facecolor("#C99158")
    ax.figure.set_facecolor("#F5F2ED")

    # Change court lines to white
    for patch in ax.patches:
        patch.set_edgecolor("white")
        patch.set_linewidth(2)

    for line in ax.lines:
        line.set_color("white")
        line.set_linewidth(2)

    # Display hoop as a hollow circle
    hoop = ax.collections[0]
    hoop.set_facecolors("none")
    hoop.set_edgecolors("white")
    hoop.set_linewidths(1.8)
    hoop.set_sizes([70])

    ax.set_xlim(-0.4, court["width"] + 0.4)
    ax.set_ylim(-0.4, court["length"] + 0.4)
    ax.set_aspect("equal")

    # Hide axes without hiding the court background
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    legend = ax.get_legend()
    if legend:
        legend.remove()

    ax.set_title(
        "Basketball Half Court",
        fontsize=16,
        fontweight="bold",
        pad=18
    )


def _validate_homography(H):
    """Return a finite, invertible 3 x 3 matrix without changing its scale."""
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("Homography must be a finite 3 x 3 matrix.")
    if np.linalg.matrix_rank(H) != 3:
        raise ValueError("Homography is singular; repeat calibration with valid landmarks.")
    return H


def image_to_court(x, y, H):
    """Map one original-resolution image pixel to court (x, y) in metres.

    H must describe this camera view and pixel coordinate system. Resize or
    crop coordinates must be converted back before calling this function.
    Points outside the court are returned unchanged (there is no clipping).
    """
    H = _validate_homography(H)
    # Keep the original notebook's float32 input and OpenCV transformation.
    point = np.float32([[[x, y]]])
    if not np.isfinite(point).all():
        raise ValueError("Image coordinates must be finite.")
    denominator = H[2] @ np.array([point[0, 0, 0], point[0, 0, 1], 1.0])
    if abs(denominator) <= np.finfo(np.float64).eps:
        raise ValueError("Image point maps to infinity; no finite court position exists.")
    mapped_point = cv2.perspectiveTransform(point, H)[0, 0]
    if not np.isfinite(mapped_point).all():
        raise ValueError("Image point does not map to a finite court position.")
    return mapped_point


def validate_calibration(H, source_points, destination_points, tolerance=1e-4):
    """Check four ordered correspondences; return their errors in metres.

    This checks the mathematics, not whether the correct physical landmarks
    were clicked. Review the image and court overlays as well.
    """
    H = _validate_homography(H)
    source = np.asarray(source_points, dtype=np.float32)
    destination = np.asarray(destination_points, dtype=np.float32)
    if source.shape != (4, 2) or destination.shape != (4, 2):
        raise ValueError("Calibration requires four source and destination (x, y) points.")
    if not np.isfinite(source).all() or not np.isfinite(destination).all():
        raise ValueError("Calibration points must be finite.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Calibration tolerance must be positive and finite.")
    mapped = np.array([image_to_court(x, y, H) for x, y in source])
    errors = np.linalg.norm(mapped - destination, axis=1)
    if np.any(errors > tolerance):
        raise ValueError(
            "Homography does not match the saved point correspondences "
            f"(maximum error: {errors.max():.6g} m). Check the A, B, C, D order."
        )
    return errors


def _validate_calibration_metadata(H, metadata):
    """Check the recorded point order, resolution and matrix correspondence."""
    if metadata.get("point_order") != ["A", "B", "C", "D"]:
        raise ValueError("Calibration point_order must be A, B, C, D.")
    resolution = metadata["image_resolution"]
    width, height = resolution["width"], resolution["height"]
    if not (np.isfinite([width, height]).all() and width > 0 and height > 0):
        raise ValueError("Calibration image resolution must be positive and finite.")
    validate_calibration(H, metadata["source_points"], metadata["destination_points"])
    source = np.asarray(metadata["source_points"])
    if np.any(source < 0) or np.any(source >= [width, height]):
        raise ValueError("Calibration source points are outside the original image.")


def save_calibration(matrix_path, H, metadata):
    """Save a validated matrix as .npy and its metadata as a sibling .json.

    Metadata contains ordered source_points and destination_points,
    point_order (A, B, C, D), and image_resolution (width, height), together
    with the source filenames, timestamp and camera scope recorded by the
    notebook. Call after reviewing the manually selected landmarks.
    """
    matrix_path = Path(matrix_path)
    if matrix_path.suffix != ".npy":
        raise ValueError("Use a .npy filename for the calibration matrix.")
    H = _validate_homography(H)
    _validate_calibration_metadata(H, metadata)
    metadata_text = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(matrix_path, H, allow_pickle=False)
    matrix_path.with_suffix(".json").write_text(metadata_text, encoding="utf-8")


def load_calibration(matrix_path):
    """Load and validate an existing calibration; return (H, metadata).

    Requires both .npy and .json files. Never selects points or recalculates
    a missing matrix. The caller must check the video's camera view and
    resolution against the returned metadata before mapping positions.
    """
    matrix_path = Path(matrix_path)
    metadata_path = matrix_path.with_suffix(".json")
    for path in (matrix_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Calibration file missing: {path}. Complete manual calibration "
                "in notebooks/analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb, "
                "then run its 'Save calibration for reuse' cell to create both "
                "the .npy matrix and .json metadata before running tracking."
            )
    H = _validate_homography(np.load(matrix_path, allow_pickle=False))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    _validate_calibration_metadata(H, metadata)
    return H, metadata
