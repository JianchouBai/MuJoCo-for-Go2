"""Build the two measured stair worlds from the archived point-cloud survey (metres)."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / 'src/go2_mujoco_description/worlds'
SURVEY = ROOT / 'docs/reports/mujoco-improvements/stairs-measurement.json'
FACTORY_ORIGIN = (28., 12.)
FACTORY_YAW = np.pi / 2  # Rotate the first uphill run toward the approaching robot.
MATERIALS = {'steps': '.64 .66 .63 1', 'landings': '.54 .60 .59 1',
             'sides': '.69 .74 .73 1'}


@dataclass(frozen=True)
class Box:
    name: str
    material: str
    low: np.ndarray
    high: np.ndarray

    @property
    def center(self):
        return (self.low + self.high) * .5

    @property
    def half_size(self):
        return (self.high - self.low) * .5


def numbers(values):
    return ' '.join(f'{value:.8f}'.rstrip('0').rstrip('.') or '0' for value in values)


def make_stair(survey):
    # Points and boxes use the measured stair axes. Store their rotation once on
    # the parent body, so the visual and contact coordinates cannot diverge.
    axes = np.asarray(survey['frame_axes_xy'])
    flights = survey['flights']
    boxes = []
    sites = {}
    starts, ends, widths, heights = [], [], [], []

    def box(name, material, low_xy, high_xy, bottom, top):
        item = Box('stairs_' + name, material, np.r_[low_xy, bottom], np.r_[high_xy, top])
        if (item.half_size <= 0).any():
            raise ValueError(f'Invalid bounds for {item.name}: {item.low} to {item.high}')
        boxes.append(item)

    directions = np.array([[0., -1.], [1., 0.], [0., 1.]])
    if len(flights) != len(directions):
        raise ValueError('Expected the three surveyed stair flights')
    for run, (flight, direction) in enumerate(zip(flights, directions), 1):
        measured_direction = np.asarray(flight['direction_xy']) @ axes.T
        if not np.allclose(measured_direction, direction, atol=.005):
            raise ValueError(f'Survey direction no longer matches modeled flight {run}')
        start = np.asarray(flight['start_xy']) @ axes.T
        width = flight['width_m']
        depth = flight['depth_m']
        count = flight['rise_count']
        lower = flight['start_height_m']
        upper = flight['end_height_m']
        rise = (upper - lower) / count
        across = np.abs(direction[::-1])
        half_size = (np.abs(direction) * depth + across * width) * .5
        for i in range(count):
            center = start + direction * (i + .5) * depth
            top = lower + (i + 1) * rise
            box(f'f{run}_step{i + 1:02}', 'steps', center - half_size, center + half_size,
                top - rise - .08, top)
        starts.append(start)
        ends.append(start + direction * (count * depth))
        widths.append(width)
        heights.append(upper)

    # Turn platforms extend from the tail of the final equal-height tread to
    # the first riser of the next run. They span the full width of both lanes.
    first_turn = (np.array([starts[0][0] - widths[0] / 2, starts[1][1] - widths[1] / 2]),
                  np.array([starts[1][0], ends[0][1]]))
    second_turn = (np.array([ends[1][0], starts[1][1] - widths[1] / 2]),
                   np.array([starts[2][0] + widths[2] / 2, starts[2][1]]))
    top_landing = next(part for part in survey['landings'] if part['name'] == 'upper')
    top_bounds = np.asarray(top_landing['bounds_uv'])
    upper_deck = (np.array([min(top_bounds[0], starts[2][0] - widths[2] / 2), ends[2][1]]),
                  np.array([max(top_bounds[2], starts[2][0] + widths[2] / 2), top_bounds[3]]))
    for i, (lo, hi) in enumerate([first_turn, second_turn, upper_deck]):
        box(['turn1', 'turn2', 'upper_deck'][i], 'landings', lo, hi, heights[i] - .12, heights[i])

    sites['approach'] = (*(starts[0] - directions[0] * .75), 0.)
    sites['turn1'] = (starts[0][0], starts[1][1], heights[0])
    sites['turn2'] = (starts[2][0], starts[1][1], heights[1])
    sites['exit'] = (*(ends[2] + directions[2] * min(.85, (upper_deck[1][1] - ends[2][1]) * .5)),
                     heights[2])

    # Model the vertical strips detected in the building scan as wall panels.
    # Place the surveyed face towards the lane. The 60 mm thickness extends
    # away from the walking surface. The plane survey does not identify a rail.
    walls = {item['name']: item for item in survey['surroundings']}
    pairs = [('west', 'inner_west'), ('south', 'inner_south'), ('inner_east', 'east')]
    floor_z = survey['floors']['lower']['z_at_origin_m']
    for run, (start, end, pair) in enumerate(zip(starts, ends, pairs)):
        for name, sign in zip(pair, (-1, 1)):
            wall = walls[name]
            normal_axis = {'u': 0, 'v': 1}[wall['fixed_uv_axis']]
            face = wall['coordinate_m']
            lo, hi = np.minimum(start, end), np.maximum(start, end)
            lo[normal_axis] = min(face, face + sign * .06)
            hi[normal_axis] = max(face, face + sign * .06)
            top = wall['sampled_plane_corrected_raw_z_05_95_m'][1] - floor_z
            box('wall_' + name, 'sides', lo, hi, flights[run]['start_height_m'] - .08, top)
    return boxes, sites, axes


# All OBJ patches come from the same extents as the physical boxes. Outward
# winding preserves the actual staircase, even where one mesh spans many solids.
FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
         (2, 3, 7, 6), (3, 0, 4, 7))


def write_mesh(path, boxes):
    lines = ['# Measured stair geometry in metres. Generated by tools/build_stairs_world.py.']
    for index, item in enumerate(boxes):
        x0, y0, z0 = item.low
        x1, y1, z1 = item.high
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for z in [z0, z1]:
            lines.extend('v ' + numbers((x, y, z)) for x, y in corners)
        for a, b, c, d in FACES:
            for triangle in ((a, b, c), (a, c, d)):
                lines.append('f ' + ' '.join(str(index * 8 + v + 1) for v in triangle))
    path.write_text('\n'.join(lines) + '\n')


def scene_xml(which, boxes, sites, axes):
    factory = which == 'factory_with_stairs'
    tree = ET.parse(WORLDS / ('factory.xml' if factory else 'flat.xml'),
                    parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root = tree.getroot()
    root.set('model', 'go2_' + which)
    root.insert(0, ET.Comment(' Generated by tools/build_stairs_world.py from the measured stair survey. '))
    world = root.find('worldbody')
    if not factory:
        for name in ('front_wall', 'side_box'):
            world.remove(world.find(f'geom[@name="{name}"]'))
        for child in list(world):
            if child.tag is ET.Comment and 'wall front' in child.text:
                world.remove(child)
        root.find('statistic').attrib.update(center='0 -2 2', extent='7')
        root.find('visual/global').attrib.update(azimuth='120', elevation='-40')
        ET.SubElement(ET.SubElement(root, 'custom'), 'numeric', name='viewer_overview_distance', data='15')
    yaw = np.arctan2(axes[0, 1], axes[0, 0]) + (FACTORY_YAW if factory else 0.)
    origin = FACTORY_ORIGIN if factory else (0., 0.)
    body = ET.SubElement(world, 'body', name='measured_stairs', pos=numbers((*origin, 0.)),
                         quat=numbers([np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]))
    asset = root.find('asset')
    for kind, color in MATERIALS.items():
        name = 'stairs_' + kind
        ET.SubElement(asset, 'mesh', name=name, inertia='shell',
                      file=f'package://go2_mujoco_description/worlds/meshes/{name}.obj')
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name, rgba=color,
                      group='1', contype='0', conaffinity='0', mass='0')
    for part in boxes:
        ET.SubElement(body, 'geom', name=part.name, type='box', group='3', contype='1', conaffinity='1',
                      mass='0', pos=numbers(part.center), size=numbers(part.half_size))
    for name, pos in sites.items():
        ET.SubElement(body, 'site', name='stairs_' + name, group='4', size='.01', pos=numbers(pos))
    ET.indent(tree, space='  ')
    return ET.tostring(root, encoding='unicode') + '\n'


def factory_mesh_model():
    """Load only the original CAD surface at exactly the world's mesh pose."""
    import mujoco

    factory = ET.parse(WORLDS / 'factory.xml')
    asset = factory.find('asset/mesh[@name="factory_mesh"]')
    filename = WORLDS / 'meshes' / Path(asset.get('file')).name
    body = factory.find('.//body[@name="factory"]')
    surface = body.find('geom[@name="factory_surface"]')
    spec = mujoco.MjSpec()
    spec.add_mesh(name=asset.get('name'), file=str(filename))
    support = spec.worldbody.add_body(pos=np.fromstring(body.get('pos'), sep=' '))
    support.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=surface.get('mesh'), group=1, mass=0.)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def verify_placement(boxes, sites, axes):
    """Ray-check the full footprint and west approach on unmodified factory CAD."""
    import mujoco

    model, data = factory_mesh_model()
    placement = np.array([[0., -1.], [1., 0.]])
    rotation = placement @ axes.T
    origin = np.asarray(FACTORY_ORIGIN)
    corners = np.array([[p.low[0], p.low[1]] for p in boxes] +
                       [[p.high[0], p.high[1]] for p in boxes] +
                       [[p.low[0], p.high[1]] for p in boxes] +
                       [[p.high[0], p.low[1]] for p in boxes])
    world_corners = corners @ rotation.T + origin
    approach = rotation @ sites['approach'][:2] + origin
    outward = rotation @ np.array([0., 1.])
    entry = approach - .75 * outward
    # Include a 2 m extension before the entrance and a margin for Go2's feet.
    region = np.vstack((world_corners, approach + 2. * outward))
    lo = region.min(axis=0) - .25
    hi = region.max(axis=0) + .25
    x = np.linspace(lo[0], hi[0], int(np.ceil((hi[0] - lo[0]) / .1)) + 1)
    y = np.linspace(lo[1], hi[1], int(np.ceil((hi[1] - lo[1]) / .1)) + 1)
    floor_z = []
    for xx in x:
        for yy in y:
            distance = mujoco.mj_ray(model, data, (xx, yy, 50.), (0., 0., -1.), None, True, -1, None)
            if distance < 0 or abs(50. - distance) > .005:
                raise ValueError(f'Factory CAD footprint blocked at {(xx, yy)}: distance {distance}')
            floor_z.append(50. - distance)

    # In the native stair frame the footprint is a union of XY rectangles.
    # Nearest-point clamping gives the clearance to the circular tank perimeter.
    tanks = []
    factory = ET.parse(WORLDS / 'factory.xml').find(".//body[@name='factory']")
    factory_pos = np.fromstring(factory.get('pos'), sep=' ')
    for geom in factory.findall("geom[@type='cylinder']"):
        center = (factory_pos + np.fromstring(geom.get('pos'), sep=' '))[:2]
        local = rotation.T @ (center - origin)
        nearest = min(np.linalg.norm(local - np.clip(local, b.low[:2], b.high[:2])) for b in boxes)
        tanks.append((float(nearest - float(geom.get('size').split()[0])), geom.get('name'), center.tolist()))
    print(json.dumps(dict(factory_body_origin_xy_m=origin.tolist(), entrance_xy_m=entry.tolist(),
                          ascent_xy=(-outward).tolist(), footprint_xy_min=world_corners.min(axis=0).tolist(),
                          footprint_xy_max=world_corners.max(axis=0).tolist(), ray_grid_xy=[len(x), len(y)],
                          maximum_floor_error_m=float(np.max(np.abs(floor_z))),
                          nearest_tank=sorted(tanks)[0]), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurement', type=Path, default=SURVEY)
    parser.add_argument('--verify-placement', action='store_true',
                        help='also ray-check the original factory STL (requires MuJoCo)')
    args = parser.parse_args()
    boxes, sites, axes = make_stair(json.loads(args.measurement.read_text()))
    for kind in MATERIALS:
        write_mesh(WORLDS / 'meshes' / f'stairs_{kind}.obj', [b for b in boxes if b.material == kind])
    for which in ['two_floor_stairs', 'factory_with_stairs']:
        (WORLDS / f'{which}.xml').write_text(scene_xml(which, boxes, sites, axes))
    if args.verify_placement:
        verify_placement(boxes, sites, axes)


if __name__ == '__main__':
    main()
