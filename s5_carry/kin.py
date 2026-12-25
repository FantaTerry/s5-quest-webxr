"""Two-S5 discrete kinematic executor for the offline carry scenes.

Frame and TCP match Pilot 05. Left then right, metres and rotation matrices,
except for Sim's original finger openings in mm. Static collision fixtures
only. Contact with the carried workpiece belongs to the dynamics solver.
"""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from quest_s5_lab.entry_clearance import _box_gap
from quest_s5_lab.shelf_entry import candidate
from quest_s5_lab.teach_model import PAIRS, STEP_M, STEP_RAD, Sim

# TCP local +Z points along base +X. Opening along base Z. Cameras point
# inward from the outer sides; the same PGI collision boxes are retained.
FORWARD = np.array([[[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]],
                    [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]])
MARGIN = .002
# Local Newton seeds at x=.55, y=+/-.15, z=1.04. The outward elbow
# branch keeps the elbow away from the column. Used ONLY at scene reset.
_SEEDS = np.array([
    [1.999, 1.055, -2.137, 1.082, -1.142, 3.142,
     1.141, 2.087, 2.137, 2.059, 1.141, -3.142],
    [-.567, 2.087, 2.137, 2.059, 2.575, -3.142,
     -2.577, 1.055, -2.137, 1.082, -2.577, 3.142],
])
_LABEL = dict(rack_deck="层板", rack_lip="层板前沿", rack_roof="上层板",
              rack_back="后挡板", rack_divider="隔板", neighbor_left="左侧邻箱",
              neighbor_right="右侧邻箱", table="工作台", floor="地面")


def _rotations(r):
    return (np.isfinite(r).all() and
            np.max(abs(r @ r.transpose(0, 2, 1)-np.eye(3))) < 1e-5 and
            np.min(np.linalg.det(r)) > .999)


class FixedBoxes:
    """Conservative oriented bounds on 05 robot collision geometry.

    Fixture sizes are full dimensions. Nominal floor contact by the two
    drive wheels at z=0 is the only permitted contact with the environment.
    """
    def __init__(self, model, fixtures):
        self.names = [f["name"] for f in fixtures]
        self.center = np.array([f["center"] for f in fixtures], dtype=float)
        self.half = np.array([f["size"] for f in fixtures], dtype=float) * .5
        self.rot = np.array([f.get("rotation", np.eye(3)) for f in fixtures], dtype=float)
        n = len(fixtures)
        if (self.center.shape != (n, 3) or self.half.shape != (n, 3) or
                self.rot.shape != (n, 3, 3) or not np.isfinite(self.center).all() or
                not np.isfinite(self.half).all() or (self.half <= 0).any() or
                not _rotations(self.rot)):
            raise ValueError("Invalid fixed box geometry")
        self.bound = np.einsum("ijk,ik->ij", abs(self.rot), self.half)
        self.ids = np.flatnonzero(model.geom_group == 3)
        self.offset = model.geom_aabb[self.ids, :3]
        self.radius = model.geom_aabb[self.ids, 3:]
        self.mesh = {}
        for i, gid in enumerate(self.ids):
            if model.geom_type[gid] == mj.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[gid]
                start = model.mesh_vertadr[mesh]
                self.mesh[i] = model.mesh_vert[start:start+model.mesh_vertnum[mesh]].astype(float)
        self.skip = np.zeros((len(self.ids), n), bool)
        for j, name in enumerate(self.names):
            if (name == "floor" and np.allclose(self.rot[j], np.eye(3)) and
                    abs(self.center[j, 2]+self.half[j, 2]) < 1e-8):
                self.skip[:, j] = ["drive_wheel" in model.geom(i).name for i in self.ids]

    def check(self, sim):
        m, d = sim.s.m, sim.s.d
        rot = d.geom_xmat[self.ids].reshape(-1, 3, 3)
        center = d.geom_xpos[self.ids] + np.einsum("ijk,ik->ij", rot, self.offset)
        half = np.einsum("ijk,ik->ij", abs(rot), self.radius)
        delta = center[:, None, :] - self.center
        lower = (abs(delta) - half[:, None, :] - self.bound).max(axis=2)
        if not np.isfinite(lower).all():
            return sim._stop("固定件几何无效", "暂停，检查固定件和反馈")
        for i, j in np.argwhere((lower < MARGIN) & ~self.skip):
            # Rotate both boxes to the fixture frame before SAT refinement.
            rt = self.rot[j].T
            gap = _box_gap(rt @ delta[i, j], rt @ rot[i], self.radius[i], self.half[j])
            if gap < MARGIN and i in self.mesh:
                # Refine a conservative mesh OBB near a table edge. If a
                # fixture face separates ALL actual mesh vertices by 2 mm,
                # it separates their full convex hull by at least as much.
                offset = rt @ (d.geom_xpos[self.ids[i]]-self.center[j])
                vertices = self.mesh[i] @ (rt @ rot[i]).T + offset
                bound = np.maximum(vertices.min(axis=0), -vertices.max(axis=0))
                gap = max(gap, float((bound-self.half[j]).max()))
            if gap < MARGIN:
                gid = self.ids[i]
                name = self.names[j]
                label = _LABEL.get(name, name)
                part = m.geom(gid).name
                side = ("左臂" if part.startswith("left_") else
                        "右臂" if part.startswith("right_") else "机身")
                return sim._stop(side+"与"+label+"间隙受限", "沿原路退回，或松握重锚后调整方向",
                                 [int(m.geom_bodyid[gid])], fixture=name, robot_part=part,
                                 gap_bound_mm=round(float(gap)*1000, 3))
        return ""


class ArmPair(Sim):
    """Discrete guarded IK. No asynchronous pursuit and no gripper coupling."""
    def __init__(self, fixtures=()):
        self.fixed = None
        super().__init__()
        fixtures = tuple(fixtures)
        if fixtures:
            self.fixed = FixedBoxes(self.s.m, fixtures)

    def _check(self, q):
        reason = super()._check(q)
        if reason or self.fixed is None:
            return reason
        return self.fixed.check(self)

    def place(self, p, r=FORWARD, gaps=(80., 80.)):
        """Initialize a simulation in free space. Does NOT validate entry from home."""
        p, r = np.asarray(p, float), np.asarray(r, float)
        if (p.shape != (2, 3) or r.shape != (2, 3, 3) or
                not np.isfinite(p).all() or not _rotations(r)):
            raise ValueError("Invalid initial TCP pose")
        old = self.gaps.copy()
        self.set_gaps(gaps)
        errors = []
        for seed in _SEEDS:
            q, reason = candidate(self, p, r, seed)
            reason = reason or self._check(q)
            if not reason:
                self._accept(q)
                self.wanted = self.gaps.copy()
                return self
            errors.append(reason)
        self.set_gaps(old)
        self._restore("")
        raise ValueError("无可用试操起点 · " + " / ".join(dict.fromkeys(errors)))

    def _free(self, p, r, active):
        if not all(active):
            return super()._free(p, r, active)
        # Keep 05's per-sample bounds, using one fraction for a two-arm
        # request. A rejected pose or single-arm IK failure holds both arms.
        dp = p - self.p
        dr = Rotation.from_matrix(r @ self.r.transpose(0, 2, 1)).as_rotvec()
        scale = max(1., np.linalg.norm(dp, axis=1).max()/STEP_M,
                    np.linalg.norm(dr, axis=1).max()/STEP_RAD)
        for fraction in (1., .25, .0625):
            gain = fraction/scale
            pos = self.p + dp*gain
            rot = Rotation.from_rotvec(dr*gain).as_matrix() @ self.r
            q = self.q.copy()
            for i, sl in enumerate(PAIRS):
                arm = self._arm(i, pos[i], rot[i])
                if arm is None:
                    break
                q[sl] = arm
            else:
                reason = self._check(q)
                if reason:
                    return self._restore(reason)
                # Sim._arm may have locally reduced a difficult IK step.
                # In that case retry both at the same reduced fraction.
                ids = [self.s.left, self.s.right]
                if (np.max(abs(self.s.d.xpos[ids]-pos)) > 1e-7 or
                        np.max(abs(self.s.d.xmat[ids].reshape(2,3,3)-rot)) > 1e-7):
                    continue
                self._accept(q)
                return "双臂跟随"
        reason = self._stop("双臂逆解受限", "沿原路退回，减小转腕幅度")
        return self._restore(reason)

    def step(self, p, r, mode="free", active=(True, True)):
        if mode != "free":
            raise ValueError("Carry uses free pose targets only")
        mask = np.broadcast_to(np.asarray(active, bool), (2,))
        return super().step(p, r, mode, mask)
