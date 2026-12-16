"""Regression checks on the real Go2 assembly, scan and ROS fixed frame tree."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import xacro

from go2_mujoco_sim.core import Simulation


ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = ROOT / "src/go2_mujoco_description"
ASSETS = Path(os.environ.get("GO2_MUJOCO_ASSETS", ROOT / ".assets"))
WORLD = DESCRIPTION / "worlds/flat.xml"
PAYLOAD = DESCRIPTION / "payload"


def rotation(rpy):
    quat, matrix = np.empty(4), np.empty(9)
    mujoco.mju_euler2Quat(quat, np.asarray(rpy, dtype=float), "XYZ")
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def ros_fixed_pose(child):
    path = DESCRIPTION / "urdf/go2.urdf.xacro"
    tree = ET.fromstring(xacro.process_file(str(path), mappings={"assets": str(ASSETS)}).toxml())
    joints = {joint.find("child").get("link"): joint for joint in tree.findall("joint")}
    pose = np.eye(4)
    while child != "base_link":
        joint = joints[child]
        assert joint.get("type") == "fixed"
        origin = joint.find("origin")
        transform = np.eye(4)
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        transform[:3, :3] = rotation(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
        pose = transform @ pose
        child = joint.find("parent").get("link")
    return pose


@pytest.fixture(scope="module")
def assembled():
    return Simulation(ASSETS, WORLD, payload_dir=PAYLOAD)


def aperture_pose(sim):
    site, base = sim.data.site("lidar"), sim.data.body("base")
    right = base.xmat.reshape(3, 3).T
    pose = np.eye(4)
    pose[:3, 3] = right @ (site.xpos - base.xpos)
    pose[:3, :3] = right @ site.xmat.reshape(3, 3)
    return pose


def test_payload_hierarchy_and_registered_frame(assembled):
    model = assembled.model
    for child, parent in (("go2_payload", "base"), ("back_bracket", "go2_payload"),
                          ("lidar_camera_bracket", "back_bracket"), ("mid360_mount", "lidar_camera_bracket"),
                          ("mid360", "mid360_mount"), ("dock_rails", "go2_payload"), ("compute_base", "dock_rails")):
        assert model.body_parentid[model.body(child).id] == model.body(parent).id
    assert model.site_bodyid[model.site("lidar").id] == model.body("mid360").id
    pose = aperture_pose(assembled)
    np.testing.assert_allclose(pose[:3, 3], [.22077845, 0, .183305], atol=5e-6)
    np.testing.assert_allclose(pose[:3, :3], rotation([0., np.pi / 6, 0.]), atol=1e-8)
    np.testing.assert_allclose(ros_fixed_pose("livox_frame"), pose, atol=2e-8)


@pytest.mark.parametrize("name,seat_y,tip_y,tip_z,faces", [
    ("gas_left", .0805, .25, .43075317, 10876),
    ("gas_right", -.0805, -.25, .43075317, 10876),
    ("wind", 0., 0., .43075218, 86371),
])
def test_sensor_mounts_keep_complete_mesh_and_align_with_urdf(assembled, name, seat_y, tip_y, tip_z, faces):
    model, data = assembled.model, assembled.data
    mount = name + "_mount"
    body = model.body(mount)
    assert body.parentid.item() == model.body("compute_base").id
    assert model.site(name).bodyid.item() == body.id
    assert body.jntnum.item() == 0 and body.mass.item() == 0
    np.testing.assert_allclose(body.pos, [-.12600046, seat_y, .00400020], atol=1e-8)
    site, base = data.site(name), data.body("base")
    right = base.xmat.reshape(3, 3).T
    tip = right @ (site.xpos - base.xpos)
    np.testing.assert_allclose(tip, [-.14495582, tip_y, tip_z], atol=1e-7)
    np.testing.assert_allclose(right @ site.xmat.reshape(3, 3), np.eye(3), atol=1e-8)
    pose = ros_fixed_pose(name)
    np.testing.assert_allclose(pose[:3, 3], tip, atol=1e-8)
    np.testing.assert_allclose(pose[:3, :3], np.eye(3), atol=1e-8)

    # Multi-object OBJ files can retain all vertices while losing all but the
    # first object's faces. Check the actual triangles, including the head.
    gid = model.geom(f"payload_{name}_visual").id
    assert model.geom_bodyid[gid] == body.id and model.geom_group[gid] == 0
    mesh = model.geom_dataid[gid]
    assert model.mesh_facenum[mesh] == faces
    assert model.mesh_texcoordnum[mesh] == 24
    assert model.geom_matid[gid] == model.material("payload_sensor_color").id
    start = model.mesh_faceadr[mesh]
    indices = np.unique(model.mesh_face[start:start + faces])
    vertices = model.mesh_vert[model.mesh_vertadr[mesh] + indices]
    world = vertices @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
    points = (world - base.xpos) @ right.T
    np.testing.assert_allclose(points[:, 2].min(), .08959314, atol=2e-7)
    if name == "wind":
        np.testing.assert_allclose(points[:, 2].max(), .43959314, atol=2e-7)
    else:
        head = points[points[:, 2] > .41575]
        np.testing.assert_allclose((head.min(0) + head.max(0)) / 2, tip, atol=2e-7)
        np.testing.assert_allclose(np.ptp(head, axis=0), [.06, .06, .03], atol=2e-7)


def test_payload_preserves_actuation_and_stock_body_inertia(assembled):
    orig = Simulation(ASSETS, WORLD).model
    model = assembled.model
    assert model.nu == orig.nu == 12
    assert model.nq == orig.nq and model.nv == orig.nv
    assert [model.actuator(i).name for i in range(model.nu)] == [orig.actuator(i).name for i in range(orig.nu)]
    for body_id in range(1, orig.nbody):
        old = orig.body(body_id)
        new = model.body(old.name)
        np.testing.assert_allclose(new.mass, old.mass)
        np.testing.assert_allclose(new.inertia, old.inertia)


def test_approved_cad_meshes_match_ros_links_and_materials(assembled):
    model = assembled.model
    cad = {model.geom(i).name: model.geom(i) for i in range(model.ngeom)
           if model.geom(i).name.startswith("cad_")}
    assert len(cad) == 31
    assert len({int(g.bodyid[0]) for g in cad.values()}) == 13
    xacro_file = DESCRIPTION / "urdf/go2.urdf.xacro"
    urdf = ET.fromstring(xacro.process_file(str(xacro_file), mappings={"assets": str(ASSETS)}).toxml())
    colors = {m.attrib["name"]: np.fromstring(m.find("color").attrib["rgba"], sep=" ")
              for m in urdf.findall("material")}
    prefix = "package://go2_mujoco_description/cad_skin/meshes/"
    ros_names = []
    for link in urdf.findall("link"):
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None or not mesh.attrib["filename"].startswith(prefix):
                continue
            filename = mesh.attrib["filename"].removeprefix(prefix)
            assert (DESCRIPTION / "cad_skin/meshes" / filename).is_file()
            name = Path(filename).stem
            geom = cad[name]
            expected_link = link.attrib["name"]
            assert model.body(int(geom.bodyid[0])).name == ("base" if expected_link == "base_link" else expected_link)
            assert model.mesh(int(geom.dataid[0])).name == name
            assert int(geom.contype[0]) == int(geom.conaffinity[0]) == 0
            np.testing.assert_allclose(geom.rgba, colors[visual.find("material").attrib["name"]])
            ros_names.append(name)
    assert sorted(ros_names) == sorted(cad)


def test_assembled_sensor_returns_environment_points(assembled):
    xyz = assembled.scan()
    assert xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) > 0
    assert np.isfinite(xyz).all()
    assert np.linalg.norm(xyz, axis=1).max() > 1


@pytest.mark.parametrize(("xyz", "rpy"), [((.21, .01, .16), None), (None, (.1, .2, -.15))])
def test_aperture_overrides_preserve_other_pose_components(assembled, xyz, rpy):
    sim = Simulation(ASSETS, WORLD, xyz, rpy, payload_dir=PAYLOAD)
    default, actual = aperture_pose(assembled), aperture_pose(sim)
    np.testing.assert_allclose(actual[:3, 3], default[:3, 3] if xyz is None else xyz, atol=1e-8)
    np.testing.assert_allclose(actual[:3, :3], default[:3, :3] if rpy is None else rotation(rpy), atol=1e-8)
    site = sim.model.site("lidar")
    assert sim.model.site_bodyid[site.id] == sim.model.body("mid360").id
    np.testing.assert_allclose(site.pos, [0, 0, .047], atol=1e-9)
