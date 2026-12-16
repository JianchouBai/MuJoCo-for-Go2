"""Collision profiles on the compiled Go2, live editor obstacles and new payload meshes."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.obstacle_geometry import Obstacle


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("GO2_MUJOCO_ASSETS", ROOT / ".assets"))
DESCRIPTION = ROOT / "src/go2_mujoco_description"
WORLD = DESCRIPTION / "worlds/flat.xml"
FEET = ("FL", "FR", "RL", "RR")
LEG_LINKS = tuple(f"{foot}_{link}" for foot in FEET for link in ("hip", "thigh", "calf"))
PAYLOAD_LINKS = ("back_bracket", "lidar_camera_bracket", "mid360", "dock_rails", "compute_base")
PROBE_MOUNTS = ("gas_left_mount", "gas_right_mount", "wind_mount")


@pytest.fixture(scope="module", params=["stock", "assembly"])
def profiles(request):
    payload = DESCRIPTION / "payload" if request.param == "assembly" else None
    options = dict(payload_dir=payload, obstacle_capacity=1)
    # The ordinary entry point must select full envelopes when the option is omitted.
    return (Simulation(ASSETS, WORLD, **options),
            Simulation(ASSETS, WORLD, collision_profile="sparse", **options))


@pytest.fixture(scope="module")
def upstream():
    return mujoco.MjModel.from_xml_path(str(ASSETS / "models/unitree_go2/go2_mjx.xml"))


def robot_geom_mask(model):
    return model.body_rootid[model.geom_bodyid] == model.body("base").id


def contact_geoms(model, body):
    return np.flatnonzero((model.geom_bodyid == model.body(body).id) &
                          ((model.geom_contype | model.geom_conaffinity) != 0))


def test_unknown_collision_profile_is_rejected():
    with pytest.raises(ValueError, match="collision_profile.*unknown"):
        Simulation(ASSETS, WORLD, collision_profile="unknown")


def test_contact_filters_and_upstream_foot_parameters(profiles, upstream):
    full, sparse = profiles
    for sim in profiles:
        model = sim.model
        robot = robot_geom_mask(model)
        enabled = (model.geom_contype | model.geom_conaffinity) != 0
        assert np.any(robot & enabled) and np.any(~robot & enabled)
        assert np.all(model.geom_contype[robot & enabled] == 2)
        assert np.all(model.geom_conaffinity[robot & enabled] == 1)
        assert np.all(model.geom_group[robot & enabled] == 3)
        assert np.all(model.geom_contype[~robot & enabled] == 1)
        assert np.all(model.geom_conaffinity[~robot & enabled] == 1)
        for foot_name in FEET:
            foot, old = model.geom(foot_name), upstream.geom(foot_name)
            assert foot.type[0] == mujoco.mjtGeom.mjGEOM_SPHERE
            assert foot.size[0] == .0175
            np.testing.assert_array_equal(foot.pos, [-.002, 0., -.213])
            assert foot.condim[0] == 3
            for field in ("size", "pos", "quat", "friction", "solimp", "solref",
                          "margin", "gap", "priority", "solmix"):
                np.testing.assert_array_equal(getattr(foot, field), getattr(old, field))

    # Compare the fallback with the pinned model, including the unnamed base geoms.
    for name in ("base", *LEG_LINKS):
        original = contact_geoms(upstream, name)
        retained = contact_geoms(sparse.model, name)
        assert len(original) == len(retained) > 0
        for field in ("type", "size", "pos", "quat", "condim", "friction", "solimp", "solref"):
            np.testing.assert_array_equal(getattr(sparse.model, "geom_" + field)[retained],
                                          getattr(upstream, "geom_" + field)[original])
    assert all(full.model.geom(i).name.startswith("col_") for i in contact_geoms(full.model, "base"))
    assert not any(sparse.model.geom(i).name.startswith("col_") for i in range(sparse.model.ngeom))
    if mujoco.mj_name2id(full.model, mujoco.mjtObj.mjOBJ_BODY, "go2_payload") >= 0:
        for mount in PROBE_MOUNTS:
            assert not len(contact_geoms(sparse.model, mount))
            # A single bounding box would fill the empty space beside the rod.
            shapes = full.model.geom_type[contact_geoms(full.model, mount)]
            assert set(shapes) == {mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                   mujoco.mjtGeom.mjGEOM_CYLINDER}


def test_profiles_preserve_dynamics_and_hide_collision_proxies(profiles):
    full, sparse = profiles
    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_subtreemass",
                  "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange", "key_qpos"):
        np.testing.assert_allclose(getattr(full.model, field), getattr(sparse.model, field),
                                   rtol=1e-12, atol=1e-12)
    for sim in profiles:
        sim.set_obstacles(())
        sim.reset()
    np.testing.assert_array_equal(full.scan(), sparse.scan())
    model = full.model
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + 64)
    mujoco.mjv_updateScene(model, full.data, mujoco.MjvOption(), None, mujoco.MjvCamera(),
                           mujoco.mjtCatBit.mjCAT_ALL, scene)
    visible = {g.objid for g in scene.geoms[:scene.ngeom] if g.objtype == mujoco.mjtObj.mjOBJ_GEOM}
    proxies = {i for i in range(model.ngeom) if model.geom(i).name.startswith("col_")}
    assert model.geom("ground").id in visible
    assert proxies and proxies.isdisjoint(visible)


def test_editor_obstacles_touch_each_robot_link(profiles):
    sim, _ = profiles
    model, data = sim.model, sim.data
    parts = ("base", *LEG_LINKS)
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "go2_payload") >= 0:
        parts += PAYLOAD_LINKS + PROBE_MOUNTS
    for kind in ("box", "cylinder"):
        layout = (Obstacle(kind, (2., 0.)),)
        sim.set_obstacles(layout)
        obstacle, _ = sim.physical_obstacles.ids_for(layout)[0]
        for part in parts:
            sim.reset()
            boxes = [gid for gid in contact_geoms(model, part)
                     if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX]
            assert boxes, part
            target = max(boxes, key=lambda gid: np.prod(model.geom_size[gid]))
            # Introduce 3 mm of penetration with this particular link. Other links can
            # also touch the obstacle, so require a solver contact for the exact pair.
            half_z = abs(data.geom_xmat[target].reshape(3, 3)[2]) @ model.geom_size[target]
            top_z = data.geom_xpos[obstacle, 2] * 2
            desired_center = np.array([*layout[0].xy, top_z - .003 + half_z])
            data.qpos[:3] += desired_center - data.geom_xpos[target]
            mujoco.mj_forward(model, data)
            assert any({c.geom1, c.geom2} == {target, obstacle}
                       and c.dist < 0 and c.efc_address >= 0 for c in data.contact), (kind, part)
    sim.set_obstacles(())
    sim.reset()


def test_zero_self_contacts_during_gait_and_folded_poses(profiles):
    for sim in profiles:
        sim.set_obstacles(())
        sim.reset()
        model, data = sim.model, sim.data
        robot = robot_geom_mask(model)

        def check_contacts():
            pairs = np.asarray(data.contact.geom)
            assert not np.any(robot[pairs[:, 0]] & robot[pairs[:, 1]])
            return np.any(robot[pairs[:, 0]] ^ robot[pairs[:, 1]])

        ground_contact = False
        for step in range(400):
            sim.step((0. if step < 100 else .45, 0., 0.))
            ground_contact |= check_contacts()
        assert ground_contact
        assert data.qpos[0] > .12
        assert data.qpos[2] > .18
        rng = np.random.default_rng(42)
        data.qpos[:3] = [0., 0., 2.]
        for _ in range(40):
            data.qpos[7:] = rng.uniform(model.jnt_range[1:, 0], model.jnt_range[1:, 1])
            mujoco.mj_forward(model, data)
            check_contacts()
        sim.reset()


def test_nested_payload_uses_transformed_mesh_vertices_and_preserves_explicit_guard(tmp_path):
    payload = tmp_path / "payload"
    payload.mkdir()
    (tmp_path / "cad_skin").symlink_to(DESCRIPTION / "cad_skin", target_is_directory=True)
    (payload / "assets").symlink_to(DESCRIPTION / "payload/assets", target_is_directory=True)
    assets = ET.parse(DESCRIPTION / "payload/assets.xml")
    assembly = ET.parse(DESCRIPTION / "payload/attachment.xml")
    # An asymmetric tetrahedron distinguishes the true transformed vertices from a
    # transformed (too large) mesh bounding box. Both the link and geoms rotate.
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
    scale = np.array([.040, .033, .012])
    ET.SubElement(assets.getroot(), "mesh", name="addon_wedge", scale=".040 .033 .012",
                  vertex=" ".join(map(str, vertices.ravel())), face="0 2 1 0 1 3 1 2 3 2 0 3")
    carrier = assembly.find(".//body[@name='compute_base']")
    link = ET.SubElement(carrier, "body", name="custom_tool", pos=".16 .02 .10",
                         quat=".9238795325 .3826834324 0 0")
    poses = (([.11, -.07, .23], 30.), ([-.14, .08, .19], -50.))
    expected = []
    for i, (pos, degrees) in enumerate(poses):
        angle = np.deg2rad(degrees)
        quat = (np.cos(angle / 2), 0, 0, np.sin(angle / 2))
        visual = dict(type="mesh", mesh="addon_wedge", group="0", mass="0",
                      contype="0", conaffinity="0")
        ET.SubElement(link, "geom", name=f"addon_visual_{i}", pos=" ".join(map(str, pos)),
                      quat=" ".join(map(str, quat)), **visual)
        rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0],
                        [0, 0, 1]])
        points = (vertices * scale) @ rot.T + pos
        expected.append((points.min(axis=0), points.max(axis=0)))
    guarded = ET.SubElement(link, "body", name="guarded_tool", pos=".15 0 0")
    ET.SubElement(guarded, "geom", name="guard_visual", **visual)
    ET.SubElement(guarded, "geom", name="explicit_guard", type="sphere", size=".029",
                  pos=".02 .03 .05", friction=".71 .009 .003", group="3", density="700")
    assets.write(payload / "assets.xml")
    assembly.write(payload / "attachment.xml")

    sim = Simulation(ASSETS, WORLD, payload_dir=payload)
    model = sim.model
    fitted = sorted(contact_geoms(model, "custom_tool"), key=lambda gid: model.geom_pos[gid, 0])
    assert len(fitted) == len(expected)
    for gid, (low, high) in zip(fitted, sorted(expected, key=lambda bounds: bounds[0][0])):
        geom = model.geom(gid)
        assert geom.name.startswith("col_")
        assert geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX
        assert (geom.group[0], geom.contype[0], geom.conaffinity[0]) == (3, 2, 1)
        np.testing.assert_allclose(geom.quat, [1, 0, 0, 0], atol=1e-8)
        np.testing.assert_allclose(geom.pos - geom.size, low, atol=2e-7)
        np.testing.assert_allclose(geom.pos + geom.size, high, atol=2e-7)
    assert model.body("custom_tool").mass[0] == 0
    np.testing.assert_array_equal(model.body("custom_tool").inertia, np.zeros(3))
    guard = model.geom("explicit_guard")
    np.testing.assert_array_equal(contact_geoms(model, "guarded_tool"), [guard.id])
    assert (guard.group[0], guard.contype[0], guard.conaffinity[0]) == (3, 2, 1)
    assert guard.type[0] == mujoco.mjtGeom.mjGEOM_SPHERE
    assert guard.size[0] == .029
    np.testing.assert_array_equal(guard.pos, [.02, .03, .05])
    np.testing.assert_array_equal(guard.friction, [.71, .009, .003])
    # A pre-existing guard can supply the only mass in an add-on. Moving its
    # contact geometry to a massless proxy must preserve that link's dynamics.
    mass = 700 * 4 * np.pi * .029**3 / 3
    body = model.body("guarded_tool")
    assert body.mass[0] == pytest.approx(mass)
    np.testing.assert_allclose(body.inertia, np.full(3, .4 * mass * .029**2))
    np.testing.assert_allclose(body.ipos, guard.pos)


def test_custom_world_can_bind_sensors_to_runtime_attachments(tmp_path):
    xml = ET.parse(WORLD)
    sensors = ET.SubElement(xml.getroot(), 'sensor')
    ET.SubElement(sensors, 'gyro', name='custom_gyro', site='mid360_imu')
    ET.SubElement(sensors, 'framepos', name='editor_position', objtype='geom',
                  objname='go2_editor_box_0')
    path = tmp_path / 'attached_sensors.xml'
    xml.write(path)
    sim = Simulation(ASSETS, path, obstacle_capacity=1)
    assert sim.model.sensor('custom_gyro').objid[0] == sim.model.site('mid360_imu').id
    assert sim.model.sensor('editor_position').objid[0] == sim.model.geom('go2_editor_box_0').id
