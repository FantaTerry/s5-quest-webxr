"""Short, advisory S5 pose previews. Never writes a setpoint to the live trial.

All TCP points are expressed in the robot base frame, in metres. The probe
checks the same discrete substeps as the simulation. It is not a path planner
or a clearance guarantee for unobserved objects.
"""
from copy import deepcopy

import mujoco as mj
import numpy as np

from .exercises import AXIAL, MODES
from .pair import FRAMES
from .routes import ToolGaps
from .teach_model import Sim, STEP_M


HORIZON = 3
VISIBLE_M = .003
INTERVAL = .1


class Guidance:
    def __init__(self):
        self.probe = Sim()
        s = self.probe.s
        self.joints = np.column_stack((self.probe.links, [s.left, s.right]))
        self.parts = {}
        for i, body in enumerate(s.m.geom_bodyid):
            if s.m.geom_group[i] == 3:
                self.parts.setdefault(int(body), []).append(i)
        self._key, self._stamp, self._result = None, -np.inf, None

    def sample(self, tr, now):
        """Return an extra display layer only if there is a visible, checked move."""
        live = tr.sim
        if (tr.goal is None or tr.mode not in MODES or tr.mode == "turn" or "夹爪行程受限" in tr.flags
                or live.s.hash != self.probe.s.hash):
            self._key = None
            return None
        p, r = map(np.asarray, tr.goal)
        if (p.shape != (2,3) or r.shape != (2,3,3)
                or not np.isfinite(p).all() or not np.isfinite(r).all()):
            return None
        if tr.mode in AXIAL:
            p = p.copy()
            p[:, [0, 2]] = live.p[:, [0, 2]]
            r = FRAMES
        if tr.mode == "carry":
            if tr.box is None or tr.box.command is None or tr.box.phase in ("paused", "dropped", "settling"):
                return None
            p, r = tr.box.command, FRAMES
        blocked = bool(tr.diagnostic) or (tr.task or {}).get("phase") == "blocked"
        if not blocked and np.max(np.linalg.norm(p-live.p, axis=1)) < .009:
            return None
        # Cache only if joints, aperture, target and blocker are unchanged.
        # Never reuse a box prediction: contact can evolve at a fixed pose.
        key = (tr.reset_id, tr.mode, tr.mapping.active, live.q.tobytes(), live.gaps.tobytes(),
               tr.diagnostic.get("cause"), tuple(tr.diagnostic.get("bodies", ())),
               "gap_bound_mm" in tr.diagnostic, p.tobytes(), r.tobytes())
        if 0 <= now-self._stamp < INTERVAL:
            return self._result if tr.box is None and key == self._key else None
        self._key, self._stamp = key, now
        self._result = self._solve(tr, p, r, blocked)
        return self._result

    def _solve(self, tr, p, r, blocked):
        live, probe = tr.sim, self.probe
        probe.set_gaps(live.gaps)
        if probe._check(live.q):
            return None
        probe._accept(live.q)
        if not blocked:
            return self._preview(tr, p, r, None, None)
        # Do not recommend a retreat unless we can measure and improve the
        # exact limiting condition. Never infer a vector from the label alone.
        margin, sides = self._margin(tr)
        if margin is None:
            return None
        if tr.mapping.independent:
            sides &= tr.mapping.active
        before = margin()
        if (not np.isfinite(before) or
                ("间隙" in tr.diagnostic.get("cause", "") and before <= 0.)):
            return None
        delta = live.p-p
        delta[~sides] = 0.
        if tr.mode in AXIAL:
            # Clipping can be reported before the arm reaches its stop.
            if before > STEP_M:
                return None
        else:
            # Keep the wrist orientation fixed. Reversing hand translation
            # alone can worsen a blocker caused mainly by wrist rotation.
            gradient = self._gradient(sides, margin, before)
            if np.sum(delta*gradient) <= 0 or np.linalg.norm(delta) < .0002:
                delta = gradient
        if tr.box and tr.box.held:
            delta[:] = delta.mean(axis=0)
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        if norm.max() < .0002:
            return None
        retreat = delta * (HORIZON*STEP_M / np.maximum(norm, .0002))
        return self._preview(tr, p, r, retreat, (margin, before))

    def _gradient(self, sides, margin, before):
        """Local first-order estimate only for choosing what to test in Sim."""
        sim = self.probe
        s = sim.s
        q = sim.q.copy()
        gradient = np.zeros_like(sim.p)
        eps = .00005
        for side in np.flatnonzero(sides):
            block = slice(6*side, 6*side+6)
            try:
                dq = np.linalg.solve(s.jac(bool(side)), np.eye(6, 3)*eps)
            except np.linalg.LinAlgError:
                return gradient
            for axis in range(3):
                sim.q[block] = q[block]+dq[:, axis]
                s.d.qpos[s.iq] = sim.q
                mj.mj_fwdPosition(s.m, s.d)
                gradient[side, axis] = (margin()-before)/eps
            sim.q[:] = q
            s.d.qpos[s.iq] = q
            mj.mj_fwdPosition(s.m, s.d)
        return gradient

    def _margin(self, tr):
        """Scalar that must grow at *each* recovery step, and implicated arms."""
        sim = self.probe
        s = sim.s
        ids = tr.diagnostic.get("bodies", [])
        cause = tr.diagnostic.get("cause", "")
        if any(not 0 <= i < s.m.nbody for i in ids):
            return None, None
        sides = np.array([any(s.m.body(i).name.startswith(side) for i in ids)
                          for side in ("left_", "right_")])
        if len(ids) == 2 and "间隙" in cause:
            if "gap_bound_mm" in tr.diagnostic:
                return lambda: ToolGaps(s).path([s.d.xpos[s.left]])[0], sides
            pairs = [(a,b) for a in self.parts.get(ids[0], ()) for b in self.parts.get(ids[1], ())]
            if pairs:
                return lambda: min(mj.mj_geomDistance(s.m, s.d, a, b, .1, None)
                                   for a, b in pairs), sides
        if sides.sum() == 1:
            i = int(sides[1])
            if "奇异" in cause:
                return lambda: s.sigma(bool(i)), sides
            if "腕部" in cause:
                return lambda: abs((sim.q[6*i+4]+np.pi/2) % np.pi - np.pi/2), sides
            if "关节限位" in cause and ids[0] in sim.links[i][1:]:
                j = 6*i+sim.links[i].index(ids[0])-1
                return lambda: min(sim.q[j]-s.lo[j], s.hi[j]-sim.q[j]), sides
        if tr.mode in AXIAL and ("行程" in cause or "范围" in cause or "已分担" in cause):
            if not sides.any():
                sides = (tr.goal[0][:,1]<sim.low) | (tr.goal[0][:,1]>sim.high)
            if sides.any():
                return lambda: np.minimum(sim.p[:,1]-sim.low,sim.high-sim.p[:,1])[sides].min(), sides
        return None, sides

    def _preview(self, tr, p, r, retreat, metric):
        sim = self.probe
        target, rotation = (p,r) if retreat is None else (sim.p+retreat,sim.r)
        mode = tr.mode if tr.mode in AXIAL else "free"
        box = deepcopy(tr.box) if tr.box else None
        if box:
            # Held motion uses the controller anchor. Express a correction in
            # that same command space. Keep the measured jaw opening fixed.
            command = tr.goal[0] + (target-p)
        if metric:
            margin, previous = metric
        for step in range(1, HORIZON+1):
            last = sim.p
            if box:
                box.advance(sim, (command,FRAMES), sim.gaps)
                if (box.phase == "blocked" or box.held != tr.box.held
                        or (not box.held and box.world.contact.any())):
                    return None
            else:
                enabled = tr.mapping.active if tr.mapping.independent else (True, True)
                sim.step(target,rotation,mode,enabled)
            if sim.diagnostic:
                return None
            if metric:
                current = margin()
                if not current > previous+1e-7:
                    return None
                previous = current
            if np.linalg.norm(sim.p-last,axis=1).max() < 1e-6:
                break
        moved = sim.p-tr.sim.p
        mask = np.linalg.norm(moved,axis=1) >= VISIBLE_M
        if not mask.any():
            return None
        if retreat is not None and np.any(np.sum(moved*retreat,axis=1)[mask] <= 0):
            return None
        def data(arr):
            return arr.round(7).tolist()
        return dict(kind="recover" if metric else "follow", target=data(p),targetR=data(r),
                    feasible=data(sim.p),feasibleR=data(sim.r),
                    links=data(sim.s.d.xpos[self.joints]),mask=mask.tolist(),steps=step,
                    hint="侧握松开重握，沿绿箭头小步退让" if metric else "绿色为短程跟随预览")
