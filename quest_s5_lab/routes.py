"""Left TCP routes with fixed orientation in the workspace's dual-S5 model.

All coordinates are SI unless otherwise named. Uses the MJCF contact filter
with a positive detection margin. No robot interface and no dynamics here.
"""
from pathlib import Path
import hashlib

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import jaka_s5_sim as s5

OUT = Path(__file__).resolve().parent / "results"
GAP = .010
SIGMA = .020
WRIST = 5.
NAMES = [f"{s}_joint_{i}" for s in ("left", "right") for i in range(1, 7)]
OFFSETS = np.array([[0., 0., 0.]] + [
    [0., r * np.cos(angle), r * np.sin(angle)]
    for r in (.06, .10, .15) for angle in np.arange(8) * (np.pi / 4)
]).round(10)


def point(a, b, offset, t):
    return (1 - t) * a + t * b + 4 * t * (1 - t) * offset


def angle_deg(r, reference):
    return float(np.rad2deg(Rotation.from_matrix(r @ reference.T).magnitude()))


class Scene:
    def __init__(self):
        self.m = m = s5.load_model()
        self.d = d = mj.MjData(m)
        s5.reset(m, d)
        self.hash = hashlib.sha256(s5.MODEL.read_bytes()).hexdigest()
        joints = [m.joint(n).id for n in NAMES]
        self.iq = m.jnt_qposadr[joints]
        self.iv = m.jnt_dofadr[joints]
        self.lo, self.hi = m.jnt_range[joints].T
        self.home = d.qpos[self.iq].copy()
        self.left = m.body("left_tcp").id
        self.right = m.body("right_tcp").id
        self.r0 = d.xmat[self.left].reshape(3, 3).copy()
        self.j = np.zeros((6, m.nv))
        # Do not step this diagnostic model. Positive margin also detects
        # the two base-bearing assembly interfaces, excluded by name only.
        m.geom_margin[:] = GAP
        m.body_margin[:] = GAP
        self.assembly = {frozenset(m.geom(f"{s}_Link_0{i}_collision_0").id for i in (0, 1))
                         for s in ("left", "right")}

    def fk(self, q):
        if len(q) not in (6, 12):
            raise ValueError("Expected left arm or both arms")
        self.d.qpos[self.iq[:len(q)]] = q
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)
        return self.d.xpos[self.left].copy(), self.d.xmat[self.left].reshape(3, 3).copy()

    def jac(self, right=False):
        mj.mj_jacBody(self.m, self.d, self.j[:3], self.j[3:], self.right if right else self.left)
        return self.j[:, self.iv[6:] if right else self.iv[:6]]

    def sigma(self, right=False):
        j = self.jac(right)
        j[:3] /= .5
        return float(np.linalg.svd(j, compute_uv=False)[-1])

    def solve(self, target, r, seed):
        q = seed.copy()
        err = np.empty(6)
        for _ in range(24):
            pos, rot = self.fk(q)
            err[:3] = target - pos
            err[3:] = Rotation.from_matrix(r @ rot.T).as_rotvec()
            if err @ err < 1e-18:
                return q
            try:
                step = np.linalg.solve(self.jac(), err)
            except np.linalg.LinAlgError:
                return None
            q += step / max(1., np.max(np.abs(step)) / .32)
        return None

    def collision(self, gripping_pairs=()):
        mj.mj_fwdPosition(self.m, self.d)
        for c in self.d.contact:
            pair = frozenset((c.geom1, c.geom2))
            if pair in gripping_pairs and c.dist >= -1e-8:
                continue  # internal jaw motion only, never permit overlap
            if c.dist < GAP and pair not in self.assembly:
                return (self.m.geom(c.geom1).name, self.m.geom(c.geom2).name)
        return None

    def quality(self, q, right=False):
        i = 6 if right else 0
        if not np.isfinite(q).all() or (q < self.lo[i:i+6]).any() or (q > self.hi[i:i+6]).any():
            return "joint_limit"
        if abs((q[4]+np.pi/2) % np.pi - np.pi/2) < np.deg2rad(WRIST):
            return "wrist"
        if self.sigma(right) < SIGMA:
            return "singular"
        return None

    def candidate(self, a, b, off, seed, r, segments):
        # Precondition: right arm and first state were checked once per case.
        trajectory = [seed]
        for i in range(1, segments+1):
            q = self.solve(point(a, b, off, i/segments), r, trajectory[-1])
            if q is None or np.max(np.abs(q-trajectory[-1])) > np.deg2rad(15):
                return None
            if self.quality(q) or self.collision():
                return None
            trajectory.append(q)
        return np.array(trajectory)


class ToolGaps:
    """Additional separating-axis test for every left vs right tool box.

    Build at the initial state after fwdPosition. During the kinematic test
    only the left tool translates. A positive gap is a separation lower bound.
    """
    def __init__(self, scene):
        m, d = scene.m, scene.d
        ids = [[i for i in range(m.ngeom) if m.geom_group[i] == 3
                and m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX and m.geom(i).name.startswith(prefix)]
               for prefix in ("left_", "right_")]
        if [len(g) for g in ids] != [12, 12]:
            raise ValueError("Review tool geometry")
        i, j = [a.ravel() for a in np.meshgrid(*ids, indexing="ij")]
        u, v = [d.geom_xmat[g].reshape(-1, 3, 3).transpose(0, 2, 1) for g in (i, j)]
        cross = np.cross(u[:, :, None], v[:, None, :]).reshape(len(i), 9, 3)
        cross /= np.maximum(1e-10, np.linalg.norm(cross, axis=2, keepdims=True))
        self.axes = np.concatenate([u, v, cross], axis=1)
        self.extent = sum(np.einsum("pij,pj->pi", abs(self.axes @ a.transpose(0, 2, 1)),
                                    m.geom_size[g]) for a, g in ((u, i), (v, j)))
        self.base = np.einsum("pij,pj->pi", self.axes, d.geom_xpos[i]-d.geom_xpos[j])
        self.origin = d.xpos[scene.left].copy()

    def path(self, tcp):
        delta = np.asarray(tcp) - self.origin
        proj = np.einsum("pij,tj->tpi", self.axes, delta)
        return (abs(self.base + proj) - self.extent).max(axis=2).min(axis=1)
