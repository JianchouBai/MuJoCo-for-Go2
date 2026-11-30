#!/usr/bin/env python3
"""Create DDDMR's obstacle and ground PCDs from a saved, single-floor Funny map."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree


def read_cloud(path):
    """Read a binary PCL float cloud with scalar fields, including Funny XYZI."""
    header = {}
    with path.open("rb") as stream:
        for line in stream:
            tokens = line.decode("ascii").split()
            if not tokens or tokens[0].startswith("#"):
                continue
            key, *values = tokens
            header[key] = values
            if key == "DATA":
                break
        payload = stream.read()
    fields = header["FIELDS"]
    if (header["DATA"] != ["binary"] or not {"x", "y", "z"} <= set(fields) or
            header["TYPE"] != ["F"] * len(fields) or header["SIZE"] != ["4"] * len(fields)
            or header.get("COUNT", ["1"] * len(fields)) != ["1"] * len(fields)):
        raise ValueError("expected a binary float32 cloud with scalar x, y and z fields")
    count = int(header["POINTS"][0])
    if len(payload) != count * len(fields) * 4:
        raise ValueError("PCD payload does not match the declared point count")
    cloud = np.frombuffer(payload, dtype="<f4").reshape(count, len(fields))
    xyz = cloud[:, [fields.index(name) for name in ("x", "y", "z")]]
    return xyz[np.isfinite(xyz).all(axis=1)].astype(float)


def build_flat_maps(points, bounds):
    """Fit floor near the initialized IMU and interpolate within observed XY support."""
    # The saved map origin is the initial chip on the standing Go2. Only this
    # explicitly flat scene profile assumes a near-horizontal floor below it.
    local = points[np.linalg.norm(points[:, :2], axis=1) < 6.0]
    candidates = local[(local[:, 2] > -0.6) & (local[:, 2] < -0.15)]
    if len(candidates) < 30:
        raise ValueError("insufficient floor candidates near the initial sensor")
    xy1 = np.column_stack((candidates[:, :2], np.ones(len(candidates))))
    height = candidates[:, 2]
    rng = np.random.default_rng(0)
    best = np.zeros(len(height), dtype=bool)
    for _ in range(128):
        idx = rng.choice(len(height), 3, replace=False)
        sample = xy1[idx]
        if abs(np.linalg.det(sample)) < 0.02:
            continue
        plane = np.linalg.solve(sample, height[idx])
        if np.linalg.norm(plane[:2]) > 0.12:
            continue
        inliers = abs(xy1 @ plane - height) < 0.04
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < max(25, 0.35 * len(height)):
        raise ValueError("no stable near-horizontal floor plane in the local map")
    plane = np.linalg.lstsq(xy1[best], height[best], rcond=None)[0]
    best = abs(xy1 @ plane - height) < 0.04
    xmin, xmax, ymin, ymax = bounds
    if not np.isfinite(bounds).all() or not (-6 <= xmin < xmax <= 6 and -6 <= ymin < ymax <= 6):
        raise ValueError("choose increasing local bounds within ±6 m of the initialized sensor")
    x = np.arange(xmin, xmax + 0.00001, 0.1)
    y = np.arange(ymin, ymax + 0.00001, 0.1)
    xx, yy = np.meshgrid(x, y)
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    # The blind area beneath the scanner can be interpolated. Keep the grid
    # inside the measured floor's hull so its edges cannot extend indefinitely.
    support = Delaunay(candidates[best, :2])
    xy = xy[support.find_simplex(xy, tol=1.e-8) >= 0]
    clearance = local[:, 2] - (local[:, :2] @ plane[:2] + plane[2])
    obstacles = local[clearance > 0.075]
    if not len(obstacles):
        raise ValueError("DDDMR requires a non-empty measured obstacle cloud")
    low_obstacles = local[(clearance > 0.075) & (clearance < 0.65)]
    if len(low_obstacles):
        distances, _ = cKDTree(low_obstacles[:, :2]).query(xy)
        xy = xy[distances >= 0.2]
    if not len(xy):
        raise ValueError("no traversable ground samples inside the requested bounds")
    ground = np.column_stack((xy, xy @ plane[:2] + plane[2]))
    residual = xy1[best] @ plane - height[best]
    return ground, obstacles, {
        "ground_source": "10 cm interpolated single-floor grid inside measured floor hull",
        "floor_z_ax_by_c": plane.tolist(), "floor_inlier_count": int(best.sum()),
        "floor_rms_m": float(np.sqrt(np.mean(residual ** 2))),
        "nearest_measured_floor_xy_m": float(np.linalg.norm(candidates[best, :2], axis=1).min()),
        "bounds_xy_m": list(bounds), "grid_points": len(ground), "measured_obstacle_points": len(obstacles),
    }


def write_xyz(path, xyz):
    count = len(xyz)
    with path.open("xb") as stream:
        stream.write(("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                      f"WIDTH {count}\nHEIGHT 1\nPOINTS {count}\nDATA binary\n").encode("ascii"))
        stream.write(xyz.astype("<f4").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="saved Funny binary map.pcd")
    parser.add_argument("output", type=Path, help="new directory for the matched PCD pair")
    parser.add_argument("--bounds", nargs=4, type=float, default=(-2, 3.5, -2, 2),
                        metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    args = parser.parse_args()
    cloud = read_cloud(args.source)
    ground, obstacles, report = build_flat_maps(cloud, args.bounds)
    report.update(input=str(args.source.resolve()), input_points=len(cloud),
                  input_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest())
    args.output.mkdir(parents=True, exist_ok=False)
    write_xyz(args.output / "ground.pcd", ground)
    write_xyz(args.output / "obstacles.pcd", obstacles)
    (args.output / "geometry.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
