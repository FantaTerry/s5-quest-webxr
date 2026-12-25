"""Shelf input and static geometry. No object pose, contact or force inputs."""
import numpy as np

from quest_s5_lab.entry_clearance import _box_gap
from quest_s5_lab.pair_input import PairReference
from quest_s5_lab.teach_model import Sim, JAW_DEADZONE

MATCH_MM = 3.0
MARGIN = .002
LABELS = dict(rack_deck="下层板", rack_lip="层板前沿", rack_roof="上层板",
              rack_back="后挡板", rack_divider="隔板", neighbor_left="左侧固定箱",
              neighbor_right="右侧固定箱")


class KnownRack:
    """Registered *static* workcell prior, not an online object detector."""
    def __init__(self, sim, fixtures):
        self.names = [f["name"] for f in fixtures if f["name"] in LABELS]
        if set(self.names) != set(LABELS):
            raise ValueError("Incomplete stationary shelf model")
        static = [f for f in fixtures if f["name"] in LABELS]
        self.center = np.array([f["center"] for f in static])
        self.half = np.array([f["size"] for f in static]) / 2
        m = sim.s.m
        self.ids = np.flatnonzero(m.geom_group == 3)
        self.offset = m.geom_aabb[self.ids, :3]
        self.radius = m.geom_aabb[self.ids, 3:]

    def check(self, sim):
        m, d = sim.s.m, sim.s.d
        rot = d.geom_xmat[self.ids].reshape(-1, 3, 3)
        center = d.geom_xpos[self.ids] + np.einsum("ijk,ik->ij", rot, self.offset)
        half = np.einsum("ijk,ik->ij", abs(rot), self.radius)
        delta = center[:, None, :] - self.center
        lower = (abs(delta) - half[:, None, :] - self.half).max(axis=2)
        if not np.isfinite(lower).all():
            return sim._stop("货架几何无效", "松开双侧握，复核工位")
        for i, j in np.argwhere(lower < MARGIN):
            gap = _box_gap(delta[i, j], rot[i], self.radius[i], self.half[j])
            if gap < MARGIN:
                gid = self.ids[i]
                label = LABELS[self.names[j]]
                side = "左臂" if m.geom(gid).name.startswith("left") else "右臂"
                return sim._stop(side + "与" + label + "间隙受限",
                                 "固定工位模型限制，沿原路退回或松握重锚",
                                 [int(m.geom_bodyid[gid])], rack=label)
        return ""


class ShelfSim(Sim):
    rack = None

    def _check(self, q):
        reason = super()._check(q)
        if reason or self.rack is None:
            return reason
        return self.rack.check(self)

    def _free(self, p, r, active):
        if self.rack is None or not all(active):
            return super()._free(p, r, active)
        # 05 free mode can let the unconstrained arm proceed. With both
        # engaged on the shelf a refused pair must never advance just one.
        before = self.q.copy()
        message = super()._free(p, r, active)
        if self.diagnostic:
            self.s.fk(before)
            self.s.collision(self.finger_pairs)
            self._accept(before)
        return message


def opening(trigger):
    return 80. * (1. - np.clip((trigger - JAW_DEADZONE) /
                                (1. - 2 * JAW_DEADZONE), 0., 1.))


class ShelfReference(PairReference):
    """Soft takeover at the last measured aperture, not the old command."""
    def __init__(self, sim, independent):
        super().__init__(independent)
        self.sim = sim
        self.need = [False, False]
        self.requested = sim.gaps.copy()

    def update(self, left, right, measured_p, measured_r):
        hands = [dict(left), dict(right)]
        self.need = [False, False]
        if not all("pose" in h for h in hands):
            self.requested = self.sim.gaps.copy()
            return super().update({}, {}, measured_p, measured_r)
        self.requested = opening(np.array([h.get("trigger", 0.) for h in hands]))
        if not self.wait_release:
            down = [h.get("grip", 0.) > self.bridge.grip_threshold for h in hands]
            entering = [on and (not active or h.get("regrip", False))
                        for on, active, h in zip(down, self.active, hands)]
            if not self.independent:
                entering = [all(down) and any(entering)] * 2
            self.need = [bool(start and abs(target - gap) > MATCH_MM)
                         for start, target, gap in zip(entering, self.requested, self.sim.gaps)]
            for i, blocked in enumerate(self.need):
                if blocked:
                    hands[i]["grip"] = 0.
        # A matched hand enters PairReference with no anchor. Its entire
        # displacement while blocked is discarded, including the matching frame.
        return super().update(*hands, measured_p, measured_r)
