"""Build the two measured stair worlds from the archived point-cloud survey (metres)."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

if __package__:
    from .factory_roof_stairs import build_factory_stair
    from .stair_mesh import Box, numbers, write_mesh
else:
    from factory_roof_stairs import build_factory_stair
    from stair_mesh import Box, numbers, write_mesh


ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / 'src/go2_mujoco_description/worlds'
SURVEY = ROOT / 'docs/reports/mujoco-improvements/stairs-measurement.json'
MATERIALS = {'steps': '.64 .66 .63 1', 'sides': '.69 .74 .73 1'}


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
                0., top)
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
        # The survey's upper corridor crosses the ground-floor entrance. Leave
        # clearance below it while supporting the two turn platforms from grade.
        bottom = heights[i] - .12 if i == 2 else 0.
        box(['turn1', 'turn2', 'upper_deck'][i], 'steps', lo, hi, bottom, heights[i])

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
            # Extend each face through its landing to the transverse wall.
            # The inside return has an opening on the uphill side of each turn.
            if normal_axis == 0:
                corner = 'south' if name in ('west', 'east') else 'inner_south'
                lo[1] = walls[corner]['coordinate_m']
            elif name == 'south':
                lo[0] = walls['west']['coordinate_m'] - .06
                hi[0] = walls['east']['coordinate_m'] + .06
            else:
                lo[0] = walls['inner_west']['coordinate_m']
                hi[0] = walls['inner_east']['coordinate_m']
            box('wall_' + name, 'sides', lo, hi, 0., top)
    return boxes, sites, axes


def standalone_xml(boxes, sites, axes):
    tree = ET.parse(WORLDS / 'flat.xml',
                    parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root = tree.getroot()
    root.set('model', 'go2_two_floor_stairs')
    root.insert(0, ET.Comment(' Generated by tools/build_stairs_world.py from the measured stair survey. '))
    world = root.find('worldbody')
    for name in ('front_wall', 'side_box'):
        world.remove(world.find(f'geom[@name="{name}"]'))
    for child in list(world):
        if child.tag is ET.Comment and 'wall front' in child.text:
            world.remove(child)
    root.find('statistic').attrib.update(center='0 -2 2', extent='7')
    root.find('visual/global').attrib.update(azimuth='120', elevation='-40')
    ET.SubElement(ET.SubElement(root, 'custom'), 'numeric', name='viewer_overview_distance', data='15')
    yaw = np.arctan2(axes[0, 1], axes[0, 0])
    body = ET.SubElement(world, 'body', name='measured_stairs',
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


def verify_placement(scene):
    """Confirm that the approach is open and the exit crosses the original STL roof edge."""
    import mujoco

    model, data = factory_mesh_model()
    root = ET.fromstring(scene)
    body = root.find(".//body[@name='measured_stairs']")
    offset = np.fromstring(body.get('pos', '0 0 0'), sep=' ')
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, np.fromstring(body.get('quat', '1 0 0 0'), sep=' '))

    def world_site(name):
        local = np.fromstring(body.find(f"site[@name='stairs_{name}']").get('pos'), sep=' ')
        return offset + rotation.reshape(3, 3) @ local

    def surface_z(xy):
        dist = mujoco.mj_ray(model, data, (*xy, 55.), (0., 0., -1.), None, True, -1, None)
        if dist < 0.:
            raise ValueError(f'Missing factory CAD surface at {xy}')
        return 55. - dist

    approach, threshold, exit_site = (world_site(name) for name in ('approach', 'threshold', 'exit'))
    uphill = exit_site[:2] - threshold[:2]
    length = np.linalg.norm(uphill)
    if length < 1.5:
        raise ValueError('The walking target must be inside the original roof')
    uphill /= length
    across = np.array([-uphill[1], uphill[0]])
    for lateral in (-.8, 0., .8):
        edge = threshold[:2] + across * lateral
        for xy, z in ((approach[:2] + across*lateral, 0.), (edge - .025*uphill, 0.),
                      (edge + .025*uphill, threshold[2]), (exit_site[:2] + across*lateral, exit_site[2])):
            height = surface_z(xy)
            if abs(height - z) > .005:
                raise ValueError(f'Factory CAD elevation at {xy}: expected {z}, got {height}')
    print(json.dumps(dict(approach_xyz=approach.tolist(), roof_edge_xyz=threshold.tolist(),
                          exit_xyz=exit_site.tolist(), distance_inside_roof_m=length), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurement', type=Path, default=SURVEY)
    parser.add_argument('--verify-placement', action='store_true',
                        help='also ray-check the original factory STL (requires MuJoCo)')
    args = parser.parse_args()
    survey = json.loads(args.measurement.read_text())
    boxes, sites, axes = make_stair(survey)
    for kind in MATERIALS:
        write_mesh(WORLDS / 'meshes' / f'stairs_{kind}.obj', [b for b in boxes if b.material == kind])
    (WORLDS / 'two_floor_stairs.xml').write_text(standalone_xml(boxes, sites, axes))
    factory = build_factory_stair(WORLDS, survey)
    (WORLDS / 'factory_with_stairs.xml').write_text(factory)
    if args.verify_placement:
        verify_placement(factory)


if __name__ == '__main__':
    main()
