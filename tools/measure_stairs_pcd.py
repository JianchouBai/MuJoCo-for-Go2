"""Measure the 3rd-to-4th floor scan in metres. Run from any directory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAP_DIRECTORY = Path('Resource/Map/3th_to_4th_floor')
PCD_NAMES = ('GroundMap.pcd', 'GlobalMap.pcd')
DEFAULT_OUTPUT = ROOT / 'docs/reports/mujoco-improvements'

# Broad map-coordinate windows selected from the plan view. The elevation window
# separates floors at overlapping XY, without imposing spacing or a step count.
FLIGHTS = [
    ((-4.5, -.35, -5.8, -.9), (-.565, .79), (0., -1.)),
    ((-1.55, 2.8, -7.65, -3.55), (.685, 2.265), (1., 0.)),
    ((1.15, 5.1, -4.9, -.5), (2.145, 3.515), (0., 1.)),
]
GLOBAL_ROI = [-4.5, 5.1, -7.2, 2.6, -.9, 5.8]


def read_xyz(path):
    """Decode binary PCD by FIELDS/SIZE/TYPE/COUNT, including vector fields."""
    with path.open('rb') as stream:
        header = {}
        for line in stream:
            words = line.decode('ascii').strip().split()
            if not words or words[0].startswith('#'):
                continue
            header[words[0].upper()] = words[1:]
            if words[0].upper() == 'DATA':
                break
        if header.get('DATA') != ['binary']:
            raise ValueError(f'{path}: expected uncompressed binary PCD')
        names = header['FIELDS']
        sizes = list(map(int, header['SIZE']))
        types = header['TYPE']
        counts = list(map(int, header.get('COUNT', ['1'] * len(names))))
        if not (len(names) == len(sizes) == len(types) == len(counts)):
            raise ValueError(f'{path}: inconsistent field metadata')
        fields = []
        for name, size, kind, count in zip(names, sizes, types, counts):
            dtype = '<' + {'F': 'f', 'I': 'i', 'U': 'u'}[kind] + str(size)
            fields.append((name, dtype) if count == 1 else (name, dtype, (count,)))
        data = np.fromfile(stream, dtype=np.dtype(fields))
    if len(data) != int(header['POINTS'][0]):
        raise ValueError(f'{path}: unexpected point count')
    points = np.stack([data[axis] for axis in 'xyz'], axis=1)
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError(f'{path}: expected finite scalar x/y/z')
    return points


def rectangle(xy, box):
    x, y = xy[:, :2].T
    xmin, xmax, ymin, ymax = box
    return (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)


def fit_floor(ground, z_hint):
    xy = ground[:, :2]
    points = ground[(np.sum(xy ** 2, axis=1) <= 1.) & (abs(ground[:, 2] - z_hint) < .18)]
    design = np.column_stack((points[:, :2], np.ones(len(points))))
    valid = np.ones(len(points), dtype=bool)
    for _ in range(4):
        beta = np.linalg.lstsq(design[valid], points[valid, 2], rcond=None)[0]
        residual = points[:, 2] - design @ beta
        mad = np.median(abs(residual[valid] - np.median(residual[valid])))
        valid = abs(residual) <= max(.008, 3.5 * 1.4826 * mad)
    return {'z_at_origin_m': beta[2], 'dz_dxy': beta[:2], 'inliers': int(valid.sum()),
            'rms_residual_m': np.sqrt(np.mean(residual[valid] ** 2))}


def histogram_levels(z, bounds):
    edges = np.arange(bounds[0], bounds[1] + .005, .005)
    counts = np.histogram(z, edges)[0]
    smooth = np.convolve(counts, [.15, .25, .2, .25, .15], mode='same')
    # Keep distinct modes separated by at least 10 cm; widths are 5 mm.
    candidates = np.flatnonzero((smooth[1:-1] >= smooth[:-2]) & (smooth[1:-1] > smooth[2:])) + 1
    peaks = []
    for k in candidates[np.argsort(smooth[candidates])[::-1]]:
        if smooth[k] >= 20 and all(abs(k - old) >= 20 for old in peaks):
            peaks.append(k)
    refined = []
    for k in sorted(peaks):
        band = z[abs(z - (edges[k] + .0025)) < .025]
        refined.append(np.median(band))
    if len(refined) < 4:
        raise ValueError(f'Fewer than two intermediate tread tops in height window {bounds}')
    return np.asarray(refined)


def fit_steps(ground, adjusted_z):
    flights, angles = [], []
    for box, z_range, direction in FLIGHTS:
        mask = rectangle(ground, box)
        levels = histogram_levels(adjusted_z[mask], z_range)
        steps = []
        for level in levels[1:-1]:
            xy = ground[mask & (abs(adjusted_z - level) < .025), :2]
            along = xy @ direction
            xy = xy[abs(along - np.median(along)) < .29]
            # Long edge runs across the flight; the smaller variance axis rises.
            _, axes = np.linalg.eigh(np.cov(xy.T))
            axis = axes[:, 0]
            if axis @ direction < 0:
                axis = -axis
            angles.append(np.arctan2(axis[1], axis[0]) - np.arctan2(direction[1], direction[0]))
            steps.append(xy)
        flights.append((levels, steps))
    yaw = np.median(angles)
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    return axes, flights


def flight_geometry(samples, axes, elevations, floor_z):
    results = []
    for index, (levels, steps) in enumerate(samples):
        heading = [-axes[1], axes[0], axes[1]][index]
        cross = np.array([-heading[1], heading[0]])
        centers, lateral = [], []
        for xy in steps:
            centers.append(np.mean(np.quantile(xy @ heading, [.05, .95])))
            lateral.append(np.quantile(xy @ cross, [.01, .99]))
        # Seven isolated tread tops between two platforms represent eight rises.
        depth, first_edge = np.polyfit(np.arange(len(steps)) + .5, centers, 1)
        left, right = np.median(lateral, axis=0)
        start = first_edge * heading + .5 * (left + right) * cross
        nrise = len(levels) - 1
        results.append({'start_xy': start, 'direction_xy': heading,
                        'width_m': right - left, 'depth_m': depth, 'rise_count': nrise,
                        'start_height_m': elevations[index] - floor_z,
                        'end_height_m': elevations[index + 1] - floor_z,
                        'rise_m': (elevations[index + 1] - elevations[index]) / nrise,
                        'upper_platform_front_xy': start + (nrise - 1) * depth * heading,
                        'observed_levels_m_above_lower': levels - floor_z,
                        'fitted_depth_residual_rms_m': np.sqrt(np.mean(
                            (centers - (first_edge + depth * (np.arange(len(steps)) + .5))) ** 2))})
    return results


def landings(uv, z, elevations, axes):
    names = ('lower', 'turn1', 'turn2', 'upper')
    # Lower/upper floors continue into a hall. Report the extent sampled inside
    # this stairwell ROI, not the extent of the entire storey.
    windows = [(-3.2, 3.65, -1.72, 1.1), (-3.45, -1., -6.58, -3.55),
               (1.36, 3.85, -6.62, -3.70), (-3.2, 3.65, -1.83, 1.1)]
    result = []
    for name, elev, box in zip(names, elevations, windows):
        near = uv[rectangle(uv, box) & (abs(z - elev) < .035)]
        low, high = np.quantile(near, [.01, .99], axis=0)
        corners = np.array([low, [high[0], low[1]], high, [low[0], high[1]]]) @ axes
        result.append({'name': name, 'height_m': elev - elevations[0],
                       'bounds_uv': [*low, *high], 'size_uv_m': high - low,
                       'corners_xy': corners, 'xy_min': corners.min(axis=0),
                       'xy_max': corners.max(axis=0), 'band_points': len(near),
                       'sample_clipped_at_corridor': name in ('lower', 'upper')})
    return result


def side_returns(obstacles, axes, slopes):
    xy = obstacles[:, :2]
    uv = xy @ axes.T
    level = obstacles[:, 2] - xy @ slopes
    # Search cross sections in the middle of each flight. Fit the normal offset
    # of the densest 5 cm bin and measure vertical support around that line.
    strips = [('west', 0, (-3.6,-2.7), (-3.5,-1.9), (.45,1.95)),
              ('inner_west', 0, (-1.65,-.65), (-3.5,-1.9), (.45,1.95)),
              ('south', 1, (-6.8,-5.85), (-.7,1.3), (1.85,3.35)),
              ('inner_south', 1, (-4.5,-3.6), (-.7,1.3), (1.85,3.35)),
              ('inner_east', 0, (1.1,2.0), (-3.5,-1.9), (3.25,4.75)),
              ('east', 0, (3.1,4.), (-3.5,-1.9), (3.25,4.75))]
    result = []
    for name, axis, across, along, height_range in strips:
        cross_coordinate = uv[:, axis]
        along_coordinate = uv[:, 1 - axis]
        mask = ((along_coordinate > along[0]) & (along_coordinate < along[1]) &
                (level > height_range[0]) & (level < height_range[1]))
        bins = np.arange(across[0], across[1] + .049, .05)
        hist, _ = np.histogram(cross_coordinate[mask], bins)
        peak = bins[np.argmax(hist)] + .025
        near = mask & (abs(cross_coordinate - peak) < .075)
        result.append({
            'name': name, 'fixed_uv_axis': 'uv'[axis],
            'coordinate_m': np.median(cross_coordinate[near]),
            'sampled_along_m': along, 'points_in_strip': int(near.sum()),
            'sampled_plane_corrected_raw_z_05_95_m': np.quantile(level[near], [.05, .95]),
        })
    return result


def figures(output, ground, objects, z, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    xy = ground[:, :2]
    height = z - results['floors']['lower']['z_at_origin_m']
    nearby = rectangle(xy, GLOBAL_ROI[:4]) & (z > -.7) & (z < 3.65)
    fig, ax = plt.subplots(figsize=(8, 7), layout='constrained')
    ax.scatter(objects[::8, 0], objects[::8, 1], s=.45, c='#adb7bc', rasterized=True)
    points = ax.scatter(xy[nearby][::4, 0], xy[nearby][::4, 1], c=height[nearby][::4],
                        s=.8, cmap='viridis', vmin=0, vmax=4, rasterized=True)
    fig.colorbar(points, ax=ax, label='Floor-relative elevation (m)')
    for index, flight in enumerate(results['flights'], 1):
        origin = flight['start_xy']
        vector = flight['upper_platform_front_xy'] - origin
        ax.annotate('', xy=origin + vector, xytext=origin,
                    arrowprops={'arrowstyle': '->', 'lw': 2, 'color': '#df4110'})
        ax.text(*(origin + vector * .45), str(index), weight='bold', color='white', ha='center',
                bbox={'facecolor': '#51321b', 'alpha': .86, 'edgecolor': 'none', 'pad': 3})
    for landing in results['landings']:
        corners = landing['corners_xy']
        outline = np.vstack((corners, corners[0]))
        ax.plot(outline[:, 0], outline[:, 1], color='#dc3620', ls='--', lw=1)
    ax.set(aspect='equal', xlabel='Map X (m)', ylabel='Map Y (m)',
           title='Measured stairwell in plan · arrows point uphill')
    fig.savefig(output / 'stairs-plan.png', dpi=150)
    plt.close(fig)

    fig, panels = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout='constrained')
    for index, (ax, flight) in enumerate(zip(panels, results['flights']), 1):
        direction = flight['direction_xy']
        offset = xy - flight['start_xy']
        distance = offset @ direction
        lateral = offset @ np.array([-direction[1], direction[0]])
        depth, rises = flight['depth_m'], flight['rise_count']
        mask = ((abs(lateral) < .38) & (distance > -.35) & (distance < depth * (rises - 1) + .4) &
                (height > flight['start_height_m'] - .25) & (height < flight['end_height_m'] + .25))
        ax.scatter(distance[mask], height[mask], c='#186778', s=1, rasterized=True)
        for i in range(rises):
            top = flight['start_height_m'] + flight['rise_m'] * (i + 1)
            ax.plot([depth * i, depth * (i + 1)], [top, top], color='#df4110', lw=1.1)
        ax.set(title=f'Flight {index} · {rises} rises', xlabel='Distance along flight (m)')
        ax.grid(alpha=.2)
    panels[0].set_ylabel('Floor-relative elevation (m)')
    fig.suptitle('Centreline sections · measured points and equal-rise reconstruction')
    fig.savefig(output / 'stairs-section.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='directory containing GroundMap.pcd and GlobalMap.pcd')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    directory = args.input
    if directory is None:
        for parent in ROOT.parents:
            candidate = parent / MAP_DIRECTORY
            if all((candidate / name).is_file() for name in PCD_NAMES):
                directory = candidate
                break
        else:
            parser.error(f'Could not find {MAP_DIRECTORY} with both PCD files. '
                         'Use --input to specify the directory containing GroundMap.pcd and GlobalMap.pcd.')
    files = [directory / name for name in PCD_NAMES]
    for path in files:
        if not path.is_file():
            parser.error(f'Missing point cloud: {path}. Check the --input directory.')
    ground, objects = map(read_xyz, files)
    crop = (rectangle(objects, GLOBAL_ROI[:4]) & (objects[:, 2] > GLOBAL_ROI[4]) &
            (objects[:, 2] < GLOBAL_ROI[5]))
    lower, upper = (fit_floor(ground, h) for h in (-.52, 3.46))
    slopes = (lower['dz_dxy'] + upper['dz_dxy']) / 2
    z = ground[:, 2] - ground[:, :2] @ slopes
    axes, samples = fit_steps(ground, z)
    elevations = np.array([
        lower['z_at_origin_m'], np.mean([samples[0][0][-1], samples[1][0][0]]),
        np.mean([samples[1][0][-1], samples[2][0][0]]), upper['z_at_origin_m'],
    ])
    flights = flight_geometry(samples, axes, elevations, elevations[0])
    results = {
        'units': 'metres', 'map_frame': 'original PCD XY; heights relative to lower floor at map origin',
        'source_files': {path.name: {'points': len(data), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                         for path, data in zip(files, (ground, objects))},
        'global_crop_xyz_m': GLOBAL_ROI, 'global_points_in_crop': int(crop.sum()),
        'floors': {'lower': lower, 'upper': upper}, 'total_rise_m': elevations[-1] - elevations[0],
        'frame_axes_xy': axes, 'flights': flights,
        'landings': landings(ground[:, :2] @ axes.T, z, elevations, axes),
        'surroundings': side_returns(objects[crop], axes, slopes),
        'interpretation': 'Continuous vertical returns on both sides of all three flights support wall-like '
                          'surfaces. Free-standing handrail shape and material cannot be identified from these '
                          'cross sections. Landing extents are 1st–99th percentile observed patches, not '
                          'surveyed architectural boundaries.',
    }
    args.output.mkdir(parents=True, exist_ok=True)
    serial = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False,
                        default=lambda item: item.tolist() if isinstance(item, np.ndarray) else float(item))
    (args.output / 'stairs-measurement.json').write_text(serial + '\n')
    figures(args.output, ground, objects[crop], z, results)
    print(f"Rise {results['total_rise_m']:.4f} m; flight counts {[f['rise_count'] for f in flights]}")


if __name__ == '__main__':
    main()
