"""Pilot 05 exercises plus a separate physically simulated two-bay task."""
import numpy as np

from quest_s5_lab.pilot import Trial as Pilot, SIDES, raw_pose_is_valid
from .control import KnownRack, ShelfReference, ShelfSim
from .world import FIXTURES, World
from .poses import near


class Trial(Pilot):
    def __init__(self):
        self.sim = ShelfSim()
        self.registered = KnownRack(self.sim, FIXTURES)
        self.mode, self.case = "shelf", "center"
        self.independent_requested = False
        self.front = True
        self.reset_id = 0
        self.reset()

    def reset(self):
        self.world = None
        self.sim.rack = None
        self.shelf = None
        self.physics_at = None
        super().reset()
        if self.mode == "shelf":
            self.sim.rack = self.registered
            near(self.sim)
            self.mapping = ShelfReference(self.sim, self.independent_requested)
            self.mapping.suspend()
            self.world = World(self.sim)
            self._panel("等待接管", "先松开双侧握，再对齐扳机")

    def _panel(self, state, hint):
        self.shelf = dict(state=state, hint=hint,
                          gaps=self.sim.gaps.round(1).tolist(),
                          requested=self.mapping.requested.round(1).tolist(),
                          need=list(self.mapping.need))

    def advance(self, raw, now, stamp=None, focused=True):
        if self.world is None:
            return super().advance(raw, now, stamp, focused)
        valid = all(raw_pose_is_valid(raw.get(k, {}).get("pose", ())) for k in SIDES)
        # No shelf phase, pose or contacts enter the input or IK path.
        super().advance(raw, now, stamp, focused)
        self.integrate(now)
        if not focused or not valid or self.mapping.wait_release:
            reason = ("画面未就绪" if not focused else "等待双手柄跟踪" if not valid else "先松开双侧握")
            self._panel("暂停跟随", reason + "，恢复后双松再握")
        elif any(self.mapping.need):
            self._panel("等待接管", "将扳机调到保留的爪距，匹配时重新对齐")
        elif self.diagnostic:
            motion = "双臂受限" if all(self.mapping.active) else "运动受限"
            self._panel(motion + " · " + self.diagnostic["cause"], "沿原路退回，或松侧握清除剩余目标")
        elif self.goal is None:
            self._panel("保持", "握住要控制的一侧" if self.mapping.independent else "双侧握住后跟随")
        elif "跟随限步" in self.flags:
            lag = np.linalg.norm(self.goal[0] - self.sim.p, axis=1) * 1000.
            self._panel("正在追赶", f"左差 {lag[0]:.0f} mm　右差 {lag[1]:.0f} mm　松握可取消")
        else:
            self._panel("跟随", "右格取，左格放 · 抓持与承托未知")
        self.status = self.shelf["state"]

    def integrate(self, now):
        if self.world is None:
            return
        dt = 0. if self.physics_at is None else now - self.physics_at
        if dt > 0:
            # Bounded integration even on a stalled host. Never replay inputs.
            self.world.step(self.sim, min(dt, .05))
        self.physics_at = now

    def environment(self):
        if self.world is not None:
            return dict(kind="shelf", props=self.world.props())
        return self.task

    def row(self, *args, **kwargs):
        row = super().row(*args, **kwargs)
        if self.world is not None:
            row["shelf"] = self.shelf
            row["offline_audit"] = self.world.audit()
        return row
