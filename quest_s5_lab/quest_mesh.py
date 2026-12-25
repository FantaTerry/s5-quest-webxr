"""Static, body-local visual geometry for the WebXR S5 viewer.

Each non-indexed TRIANGLES vertex is ten little-endian float32 values:
body ID, XYZ (metres), unit normal, display RGB. Only transforms change at run time.
"""
import mujoco as mj
import numpy as np


def _box(size):
    # Circulate the two transverse axes to keep all six faces CCW outside.
    vertices, normals = [], []
    for axis in range(3):
        for sign in (-1, 1):
            n = np.eye(3)[axis]*sign
            u, v = np.eye(3)[[(axis+1)%3, (axis+2)%3]]
            u *= sign
            corners = np.array([n-u-v, n+u-v, n+u+v, n-u+v])
            vertices.append(corners[[0,1,2, 0,2,3]]*size)
            normals.append(np.tile(n, (6,1)))
    return np.vstack(vertices), np.vstack(normals)


def _cylinder(size):
    radius, half = size[:2]
    segments = 48 if radius >= .02 else (24 if radius >= .005 else 12)
    t = np.arange(segments)*(2*np.pi/segments)
    n = np.column_stack((np.cos(t), np.sin(t), np.zeros_like(t)))
    nxt = np.roll(n, -1, axis=0)
    up = np.tile([0., 0., 1.], (segments, 1))
    a, b, h = radius*n, radius*nxt, half*up
    vertices = [a-h,b-h,b+h, a-h,b+h,a+h, h,a+h,b+h, -h,b-h,a-h]
    normals = [n,nxt,nxt, n,nxt,n, up,up,up, -up,-up,-up]
    return tuple(np.stack(vals, axis=1).reshape(-1,3) for vals in (vertices, normals))


def _mesh(m, i):
    # The compiler already transformed the mesh vertices and folded its
    # reference pose into geom_pos/quat. Applying mesh_pos/quat again is wrong.
    start = m.mesh_faceadr[i]
    faces = slice(start, start+m.mesh_facenum[i])
    v = m.mesh_vert[m.mesh_vertadr[i]+m.mesh_face[faces]].astype(np.float64)
    n = m.mesh_normal[m.mesh_normaladr[i]+m.mesh_facenormal[faces]].astype(np.float64)
    # Preserve smooth fillets. At CAD seams a shared normal can point into a
    # different surface, so use this triangle's normal at those corners.
    normal = np.cross(v[:,1]-v[:,0], v[:,2]-v[:,0])
    length = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(length[:,None], 1e-14)
    sharp = np.einsum("fci,fi->fc", n, normal) < .7
    n = np.where((sharp & (length[:,None] > 1e-14))[:,:,None], normal[:,None], n)
    return v.reshape(-1,3), n.reshape(-1,3)


def mesh_bytes(m):
    """Build the mesh once per model. Render with the current body xpos/xmat."""
    roots = {m.body(f"{side}_Link_00").id for side in ("left", "right")}
    bodies = set(roots)
    for body in range(1, m.nbody):
        if m.body_parentid[body] in bodies:
            bodies.add(body)
    parts, cache = [], {}
    for g in np.flatnonzero(m.geom_group == 2):
        body = m.geom_bodyid[g]
        if body not in bodies or m.geom_rgba[g,3] <= 0:
            continue
        kind = m.geom_type[g]
        if kind == mj.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]
            if i not in cache:
                cache[i] = _mesh(m,i)
            v, n = cache[i]
        elif kind == mj.mjtGeom.mjGEOM_BOX:
            v, n = _box(m.geom_size[g])
        elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
            v, n = _cylinder(m.geom_size[g])
        else:
            raise ValueError(f"Unsupported visual geometry {m.geom(g).name}")
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, m.geom_quat[g])
        rot = rot.reshape(3,3)
        vertices = np.empty((len(v),10), dtype="<f4")
        vertices[:,0] = body
        vertices[:,1:4] = v @ rot.T + m.geom_pos[g]
        vertices[:,4:7] = n @ rot.T
        vertices[:,7:10] = m.geom_rgba[g,:3]
        parts.append(vertices)
    return b"".join(memoryview(part).cast("B") for part in parts)
