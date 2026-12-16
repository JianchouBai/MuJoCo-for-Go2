"""Fit massless contact proxies to the assembled Go2 before world compilation."""
import mujoco
import numpy as np


_LEGS = ("FL", "FR", "RL", "RR")
_LEG_SPHERES = {
    (f"{leg}_{link}", f"{leg.lower()}_{link}_{i}")
    for leg in _LEGS for link, count in (("hip", 1), ("thigh", 1), ("calf", 2))
    for i in range(count)
}
_BASE_SPHERES = {
    ((0., 0., 0.), (.057, .04675, .057)),
    ((.285, 0., .01), (.05, .045, 0.)),
    ((.293, 0., -.06), (.047, 0., 0.)),
}


def _old_proxy(body, geom):
    if geom.classname.name != "collision":
        return False
    if body.name == "base" and not geom.name:
        return (tuple(geom.pos), tuple(geom.size)) in _BASE_SPHERES
    return (body.name, geom.name) in _LEG_SPHERES


def _subtree(body):
    yield body
    for child in body.bodies:
        yield from _subtree(child)


def _add_mesh_box(body, geom, model, gid, name):
    mesh = model.geom_dataid[gid]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[gid])
    # Compilation applies mesh scale/refpose, recenters vertices and adjusts
    # geom pose accordingly. Project those vertices back into this body.
    points = vertices @ rotation.reshape(3, 3).T + model.geom_pos[gid]
    low, high = points.min(axis=0), points.max(axis=0)
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=(low + high) / 2, size=np.maximum((high - low) / 2, 1e-7),
                  group=3, mass=0, contype=2, conaffinity=1, condim=geom.condim)


def configure_robot_collisions(spec, profile):
    if profile not in ("sparse", "full"):
        raise ValueError(f"Unknown collision_profile {profile!r}; choose sparse or full")
    bodies = list(_subtree(spec.body("base")))
    # Use the actual world's compiler, assets and inherited defaults. Only the
    # completed model is stepped. A stock sparse body already has its inertia.
    reference = None
    if profile == "full" or any(
        not b.explicitinertial and any((g.contype or g.conaffinity) and g.mass != 0 for g in b.geoms)
        for b in bodies
    ):
        reference = spec.compile()

    used_names = {g.name for g in spec.geoms if g.name}
    # Save the assigned IDs before editing the spec. Later insertions and
    # deletions must not change how we index the original compiled arrays.
    links = [(b, b.id, [(g, g.id) for g in b.geoms]) for b in bodies]
    for body, bid, geoms in links:
        contacts = [g for g, _ in geoms if g.contype or g.conaffinity]
        visuals = [(g, gid) for g, gid in geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH
                   and not (g.contype or g.conaffinity)]
        if reference is not None and not body.explicitinertial and any(g.mass != 0 for g in contacts):
            body.mass = reference.body_mass[bid]
            body.inertia = reference.body_inertia[bid]
            body.ipos = reference.body_ipos[bid]
            body.iquat = reference.body_iquat[bid]
            body.explicitinertial = True

        # The four named foot spheres already represent the rubber feet.
        # Preserve those spheres while fitting the rest of each calf.
        foot = body.name.removesuffix("_calf") if body.name.endswith("_calf") else ""
        has_explicit_contact = False
        for geom in contacts:
            # The probe envelopes in attachment.xml belong to the full profile only.
            if profile == "sparse" and geom.name.startswith("col_probe_"):
                spec.delete(geom)
                continue
            if profile == "full" and _old_proxy(body, geom):
                spec.delete(geom)
                continue
            geom.contype, geom.conaffinity, geom.group, geom.mass = 2, 1, 3, 0.
            if not (foot in _LEGS and geom.name == foot):
                has_explicit_contact = True
        if profile == "sparse" or has_explicit_contact:
            continue
        for visual, gid in visuals:
            if foot in _LEGS and visual.meshname in ("foot", f"cad_{foot.lower()}_calf_dark"):
                continue
            stem = "col_" + (visual.name or f"{body.name}_{visual.meshname}")
            name, suffix = stem, 1
            while name in used_names:
                suffix += 1
                name = f"{stem}_{suffix}"
            _add_mesh_box(body, visual, reference, gid, name)
            used_names.add(name)
