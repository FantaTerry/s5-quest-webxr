"""Low-detail observer model for the S5 WebXR pilot. Visuals only.

Static frame parts use world coordinates and ID -1. The arm components
remain in the original local body frames and move with MuJoCo's xpos/xmat.
"""
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from .quest_mesh import _box


def _cylinder(radius, half, segments=16):
    theta = np.arange(segments)*(2*np.pi/segments)
    n = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    nxt = np.roll(n, -1, axis=0)
    up = np.tile([0., 0., 1.], (segments, 1))
    a, b, h = radius*n, radius*nxt, half*up
    vertices = [a-h,b-h,b+h, a-h,b+h,a+h, h,a+h,b+h, -h,b-h,a-h]
    normals = [n,nxt,nxt, n,nxt,n, up,up,up, -up,-up,-up]
    return tuple(np.stack(vals, axis=1).reshape(-1,3) for vals in (vertices, normals))


def _support_directions():
    # A few latitude rings plus the six cardinal axes preserve part extents.
    t, z = np.meshgrid(np.arange(20)*np.pi/10, [-.97,-.76,-.35,0,.35,.76,.97])
    r = np.sqrt(1-z*z)
    d = np.stack([r*np.cos(t), r*np.sin(t), z], axis=-1).reshape(-1,3)
    return np.vstack([np.eye(3), -np.eye(3), d])


def _shell(points, directions):
    # Keep only extreme CAD vertices, then close the surface. ConvexHull's
    # outward normals define the winding for GL back-face culling.
    choice = np.einsum("vc,dc->vd", points, directions).argmax(axis=0)
    samples = points[np.unique(choice)]
    hull = ConvexHull(samples)
    tri = samples[hull.simplices]
    normal = hull.equations[:,:3]
    cross = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    reverse = (cross*normal).sum(axis=1)<0
    tri[reverse] = tri[reverse,::-1]
    return tri.reshape(-1,3), np.repeat(normal, 3, axis=0)


def _link_surfaces(m, g, rot, directions):
    i = m.geom_dataid[g]
    begin = m.mesh_vertadr[i]
    vertices = m.mesh_vert[begin:begin+m.mesh_vertnum[i]] @ rot.T + m.geom_pos[g]
    name = m.geom(g).name
    x, _, z = vertices.T
    if name.endswith("Link_02_housing"):
        # Two distinct red elbows are stored in one mesh.
        groups = (x<.215, x>=.215)
    elif name.endswith("Link_02_silver"):
        # Keep the round end plates separate from the narrower central shaft.
        groups = ((x<.061)&(z<-.205), (x>.369)&(z<-.205),
                  (x>.056)&(x<.374)&(z>-.205))
    elif name.endswith("Link_03_silver"):
        groups = (x<.10, (x>.073)&(x<.316), (x>.30)&(z>.042))
    else:
        groups = (np.ones(len(x), bool),)
    for keep in groups:
        yield _shell(vertices[keep], directions)


def mini_bytes(m, d):
    """Export one static observer mesh after mj_forward, with mesh_bytes layout."""
    parts = []
    directions = _support_directions()
    roots = {m.body(side+"_Link_00").id for side in ("left","right")}
    arms = set(roots)
    for i in range(1,m.nbody):
        if m.body_parentid[i] in arms:
            arms.add(i)

    def add(body, color, mesh, pos=None, rot=None):
        v, n = mesh
        if rot is not None:
            v, n = v @ rot.T, n @ rot.T
        if pos is not None:
            v = v+pos
        out = np.empty((len(v),10), dtype="<f4")
        out[:,0], out[:,1:4], out[:,4:7], out[:,7:10] = body, v, n, color
        parts.append(out)

    for g in np.flatnonzero(m.geom_group==2):
        body = m.geom_bodyid[g]
        name = m.geom(g).name
        color = m.geom_rgba[g,:3]
        kind = m.geom_type[g]
        size = m.geom_size[g]
        if body not in arms:
            # Use bounds of the principal CAD parts and selected primitives.
            # Skip grilles, hinges and the small service-panel features.
            if name.startswith(("amr_lower_bumper_", "amr_shell_", "load_deck_",
                                "control_cabinet_", "main_tower_")):
                shape = _box(size)
            elif name.startswith(("deck_standoff_", "sensor_stem_", "top_camera_link_case",
                                  "amr_front_window_", "tower_door_", "left_base_plate_",
                                  "right_base_plate_", "base_left_drive_", "base_right_drive_",
                                  "front_fan_")):
                if kind == mj.mjtGeom.mjGEOM_CYLINDER and size[0]>=.02:
                    shape = _cylinder(*size[:2])
                elif kind == mj.mjtGeom.mjGEOM_BOX and max(size)>=.015 and not name.startswith("front_fan_"):
                    shape = _box(size)
                else:
                    continue
            else:
                continue
            add(-1, color, shape, d.geom_xpos[g], d.geom_xmat[g].reshape(3,3))
            continue

        rot = np.empty(9)
        mj.mju_quat2Mat(rot, m.geom_quat[g])
        rot = rot.reshape(3,3)
        pos = m.geom_pos[g]
        if kind == mj.mjtGeom.mjGEOM_MESH:
            if "_Link_" in name or name.endswith("_jaw"):
                for shape in _link_surfaces(m, g, rot, directions):
                    add(body, color, shape)
            else:
                # The gripper's principal inertia axes are tilted. Use its
                # body-frame envelope to keep the rail and sliders aligned.
                i = m.geom_dataid[g]
                start = m.mesh_vertadr[i]
                v = m.mesh_vert[start:start+m.mesh_vertnum[i]] @ rot.T + pos
                lo, hi = v.min(axis=0), v.max(axis=0)
                add(body, color, _box((hi-lo)/2), (lo+hi)/2)
        elif kind == mj.mjtGeom.mjGEOM_CYLINDER and size[0] >= .01:
            add(body, color, _cylinder(*size[:2], segments=12), pos, rot)
        elif kind == mj.mjtGeom.mjGEOM_BOX and "_slot_" not in name:
            add(body, color, _box(size), pos, rot)
    return b"".join(memoryview(part).cast("B") for part in parts)
