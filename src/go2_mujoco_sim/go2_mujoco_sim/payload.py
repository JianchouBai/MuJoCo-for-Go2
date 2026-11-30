"""Attach the articulated CAD exterior and fixed sensor assembly to the Go2 model."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def vector3(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain three finite numbers")
    return result


def rpy_quat(value):
    quat = np.empty(4)
    mujoco.mju_euler2Quat(quat, vector3(value, "Mount RPY"), "XYZ")
    return quat


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _local_pose(element):
    pose = np.eye(4)
    pose[:3, :3] = _rotation(np.fromstring(element.get("quat", "1 0 0 0"), sep=" "))
    pose[:3, 3] = np.fromstring(element.get("pos", "0 0 0"), sep=" ")
    return pose


def _set_mount(assembly, xyz, rpy):
    """Honor base-relative *aperture* overrides by moving the whole LiDAR."""
    parents = {child: parent for parent in assembly.iter("body") for child in parent.findall("body")}
    lidar = assembly.find(".//body[@name='mid360']")
    aperture = lidar.find("site[@name='lidar']")
    ancestors = []
    frame = parents.get(lidar)
    while frame is not None:
        ancestors.append(frame)
        frame = parents.get(frame)
    base_from_mount = np.eye(4)
    for ancestor in reversed(ancestors):
        base_from_mount = base_from_mount @ _local_pose(ancestor)
    lidar_from_aperture = _local_pose(aperture)
    desired = base_from_mount @ _local_pose(lidar) @ lidar_from_aperture
    if xyz is not None:
        desired[:3, 3] = vector3(xyz, "Mount XYZ")
    if rpy is not None:
        desired[:3, :3] = _rotation(rpy_quat(rpy))
    local = np.linalg.inv(base_from_mount) @ desired @ np.linalg.inv(lidar_from_aperture)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, local[:3, :3].flatten())
    lidar.set("quat", " ".join(map(str, quat)))
    lidar.set("pos", " ".join(map(str, local[:3, 3])))


def _apply_cad_skin(robot, directory):
    """Attach the packaged CAD in each link's local frame, preserving its physics."""
    layout = ET.parse(directory / "visuals.xml")
    bodies = {body.get("name"): body for body in robot.iter("body")}
    previous_meshes = set()
    cad_meshes = []
    for entry in layout.findall("body"):
        body = bodies[entry.attrib["name"]]
        old = body.findall("geom[@class='visual']")
        index = list(body).index(old[0]) if old else len(body)
        for geom in old:
            previous_meshes.add(geom.get("mesh"))
            body.remove(geom)
        replacements = entry.findall("geom")
        body[index:index] = replacements
        cad_meshes.extend(geom.attrib["mesh"] for geom in replacements)

    assets = robot.find("asset")
    referenced = {item.get("mesh") for item in robot.iter() if "mesh" in item.attrib}
    replace_assets = (previous_meshes - referenced) | set(cad_meshes)
    for mesh in assets.findall("mesh"):
        name = mesh.get("name") or Path(mesh.attrib["file"]).stem
        if name in replace_assets:
            assets.remove(mesh)
    for name in cad_meshes:
        ET.SubElement(assets, "mesh", name=name, file=str(directory / "meshes" / f"{name}.obj"))


def add_payload(world, include, robot_path, payload_dir, mount_xyz, mount_rpy):
    """Expand the robot include at its original location and add the fixed bodies."""
    payload = Path(payload_dir).resolve()
    robot = ET.parse(robot_path).getroot()
    for item in robot.findall("asset/*[@file]") + robot.findall(".//include[@file]"):
        item.set("file", str(robot_path.parent / item.get("file")))

    _apply_cad_skin(robot, payload.parent / "cad_skin")
    assets = ET.parse(payload / "assets.xml").getroot()
    for item in assets.findall("mesh[@file]"):
        item.set("file", str(payload / item.get("file")))
    robot.find("asset").extend(assets)

    assembly = ET.parse(payload / "attachment.xml").getroot()
    if mount_xyz is not None or mount_rpy is not None:
        _set_mount(assembly, mount_xyz, mount_rpy)
    base = robot.find("worldbody/body[@name='base']")
    base.remove(base.find("site[@name='lidar']"))
    base.extend(assembly)
    index = list(world).index(include)
    world.remove(include)
    world[index:index] = list(robot)
