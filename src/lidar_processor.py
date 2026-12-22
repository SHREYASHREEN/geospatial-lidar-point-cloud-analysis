"""LAS loading, validation, point filtering and feature extraction."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COORDINATES = ("x", "y", "z")


def validate_coordinates(x: Any, y: Any, z: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert coordinate arrays to finite float arrays and validate their lengths."""
    arrays = [np.asarray(v, dtype=float).reshape(-1) for v in (x, y, z)]
    if not arrays[0].size:
        raise ValueError("The LAS file contains no points.")
    if not (len(arrays[0]) == len(arrays[1]) == len(arrays[2])):
        raise ValueError("X, Y and Z coordinate arrays must have equal lengths.")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Coordinates contain NaN or infinite values.")
    return arrays[0], arrays[1], arrays[2]


def read_las_file(path: str | Path) -> pd.DataFrame:
    """Read a LAS/LAZ file with laspy. LAZ requires a compatible decompression backend."""
    try:
        import laspy
    except ImportError as exc:
        raise RuntimeError("laspy is not installed. Install dependencies from requirements.txt.") from exc

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() not in {".las", ".laz"}:
        raise ValueError("Only .las and .laz files are supported.")

    try:
        las = laspy.read(path)
        x, y, z = validate_coordinates(las.x, las.y, las.z)
    except Exception as exc:
        raise ValueError(f"Unable to read a valid LAS/LAZ point cloud: {exc}") from exc

    frame = pd.DataFrame({"x": x, "y": y, "z": z})
    if "classification" in las.point_format.dimension_names:
        frame["source_classification"] = np.asarray(las.classification, dtype=np.uint8)
    return frame


def estimate_ground_labels(
    points: pd.DataFrame, grid_size: float = 10.0, ground_tolerance: float = 0.30
) -> pd.Series:
    """Estimate ground points as those close to the minimum Z in each XY grid cell.

    This transparent local-minimum heuristic is intended for learning and exploration.
    It is not a replacement for validated terrain-classification algorithms.
    """
    if grid_size <= 0:
        raise ValueError("Grid size must be greater than zero.")
    if ground_tolerance < 0:
        raise ValueError("Ground tolerance cannot be negative.")
    if points.empty:
        raise ValueError("Cannot classify an empty point cloud.")

    x = points["x"].to_numpy(dtype=float)
    y = points["y"].to_numpy(dtype=float)
    z = points["z"].to_numpy(dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(z).all()):
        raise ValueError("Point coordinates must be finite.")

    gx = np.floor((x - x.min()) / grid_size).astype(np.int64)
    gy = np.floor((y - y.min()) / grid_size).astype(np.int64)
    cells = pd.DataFrame({"gx": gx, "gy": gy, "z": z})
    local_min = cells.groupby(["gx", "gy"])["z"].transform("min").to_numpy()
    return pd.Series(z <= local_min + ground_tolerance, index=points.index, dtype=bool)


def analyze_las(
    points: pd.DataFrame, grid_size: float = 10.0, ground_tolerance: float = 0.30
) -> dict[str, Any]:
    """Filter coordinates, estimate classes and calculate point-cloud summary features."""
    if not set(REQUIRED_COORDINATES).issubset(points.columns):
        raise ValueError("Input data must contain X, Y and Z coordinates.")
    x, y, z = validate_coordinates(points["x"], points["y"], points["z"])
    clean = pd.DataFrame({"x": x, "y": y, "z": z})
    clean["class_label"] = np.where(
        estimate_ground_labels(clean, grid_size, ground_tolerance), "Ground", "Non-ground"
    )

    x_span = float(np.ptp(x))
    y_span = float(np.ptp(y))
    area = x_span * y_span
    count = int(len(clean))
    ground_count = int((clean["class_label"] == "Ground").sum())
    features = {
        "point_count": count,
        "x_min": float(x.min()), "x_max": float(x.max()),
        "y_min": float(y.min()), "y_max": float(y.max()),
        "z_min": float(z.min()), "z_max": float(z.max()),
        "z_mean": float(z.mean()), "z_median": float(np.median(z)),
        "z_std_dev": float(z.std(ddof=0)),
        "z_range": float(np.ptp(z)),
        "xy_area": float(area),
        "point_density_per_area": float(count / area) if area > 0 else None,
        "ground_count_estimated": ground_count,
        "non_ground_count_estimated": count - ground_count,
        "ground_percentage_estimated": float(100 * ground_count / count),
    }
    summary = {
        "point_count": count,
        "ground_count": ground_count,
        "non_ground_count": count - ground_count,
        "xy_area": area,
    }
    return {"points": clean, "features": features, "summary": summary}


def export_feature_csv(result: dict[str, Any]) -> bytes:
    """Return processed point coordinates and estimated class as CSV bytes."""
    buffer = io.StringIO()
    result["points"].to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def export_report_json(result: dict[str, Any], source_name: str) -> bytes:
    """Return a compact JSON report containing source name and calculated features."""
    report = {"source_file": source_name, "features": result["features"],
              "classification_note": "Ground labels are heuristic estimates based on local grid-cell minimum Z."}
    return json.dumps(report, indent=2).encode("utf-8")
