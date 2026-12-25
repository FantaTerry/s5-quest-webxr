"""Offline spatial controller. Only the 05 free-motion model can receive input.

One Controller per session, with calls serialized by the host. Input and output
poses are [x, y, z, qx, qy, qz, qw] in metres relative to the shoulder midpoint.
The host supplies a common monotonic time base in seconds for t and now.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
TIMEOUT = .250
TO_SHOULDERS = np.array([.0302, 0., -1.304])


def _finite(x):
    return type(x) in (float, int) and -1e100 < x < 1e100 and math.isfinite(x)


def _hand(h):
    if not isinstance(h, dict) or h.get("tracked", True) is not True:
        return None
    pose = h.get("pose")
    if (not isinstance(pose, (list, tuple)) or len(pose) != 7
            or not all(_finite(x) for x in pose)
            or not .9 <= math.hypot(*pose[3:]) <= 1.1
            or not all(_finite(h.get(k)) and 0 <= h[k] <= 1 for k in ("grip", "trigger"))
            or type(h.get("regrip", False)) is not bool):
        return None
    # Whitelist only clutch and aperture. No queued action or mode button.
    return dict(pose=pose, grip=h["grip"], trigger=h["trigger"],
                regrip=h.get("regrip", False))


def _poses(p, r):
    return np.column_stack((p + TO_SHOULDERS, Rotation.from_matrix(r).as_quat())).tolist()


def _bodies(scene):
    # Same body order and WebGL column-major format as s5_carry.usb_xr.
    bodies = np.tile(np.eye(4), (32, 1, 1))
    bodies[:, :3, :3] = scene.d.xmat[44:76].reshape(32, 3, 3)
    bodies[:, :3, 3] = scene.d.xpos[44:76] + TO_SHOULDERS
    return bodies.transpose(0, 2, 1).round(7).ravel().tolist()


class _Guard:
    """Shared fail-closed input admission for simulation and field preview."""
    def _start(self, mapping):
        # The XR client has already converted both translation and rotation
        # into the robot basis, so do not apply the 05 XR conversion twice.
        self.mapping = mapping
        self.mapping.bridge.mapping = np.eye(3).tolist()
        self.seq = -1
        self.clock = self.stamp = self.fence = -math.inf
        return self.stop("等待接管")

    def _suspend(self, reason):
        self.mapping.suspend()
        self.fence = self.clock
        self.reason = reason

    def _advance_clock(self, now):
        if not _finite(now) or now < self.clock:
            self.stop("主机时钟异常")
            return False
        self.clock = now
        if not self.mapping.wait_release and now - self.stamp >= TIMEOUT:
            self.stop("输入中断")
        return True

    def tick(self, now):
        """Watchdog only. A missing input never continues a past reference."""
        self._advance_clock(now)
        return self.snapshot()

    def _packet(self, payload, now):
        if not self._advance_clock(now):
            return None
        if not isinstance(payload, dict):
            self.stop("输入格式异常")
            return None
        seq = payload.get("seq")
        if type(seq) is not int or seq <= self.seq:
            self.stop("输入重复或乱序")
            return None
        # Consume the sequence even when its contents are rejected.
        self.seq = seq
        t = payload.get("t")
        if (not _finite(t) or t <= self.stamp or t < self.fence
                or t > now or now - t >= TIMEOUT):
            self.stop("输入时间失效")
            return None
        self.stamp = t
        if payload.get("valid") is not True or payload.get("stop"):
            self.stop("输入暂停")
            return None
        raw = {s: _hand(payload.get(s)) for s in SIDES}
        if not all(raw.values()):
            self.stop("等待双手有效跟踪")
            return None
        if self.mapping.wait_release and any(h["grip"] >= .4 for h in raw.values()):
            return None
        return raw


class Controller(_Guard):
    """The 05 independent clutches, joint IK, jaw slew and geometric guards.

    No physical scene, force sensor, timestamps or travel limits are inferred
    from recorded images. In particular, free-space IK cannot certify clearance
    from objects in a video. This class never publishes hardware commands.
    """
    def __init__(self):
        from quest_s5_lab.pilot import Trial
        self.trial = Trial()
        self.sim = self.trial.sim
        self.trial.independent_requested = True
        self.reset()

    def reset(self):
        """New offline session. The host must exclude packets from old sessions."""
        self.trial.reset()
        return self._start(self.trial.mapping)

    def reconnect(self):
        """Keep accepted joints and jaws. Require fresh hand tracking and release."""
        from quest_s5_lab.pair_input import PairReference
        self.trial.mapping = PairReference(independent=True)
        return self._start(self.trial.mapping)

    def stop(self, reason="已暂停"):
        """Drop anchors, target and time budget, keeping all accepted joints."""
        self._suspend(reason)
        tr = self.trial
        tr.last_time = tr.raw_goal = tr.goal = None
        tr.flags, tr.diagnostic = [], {}
        tr.budget = tr.substeps = 0
        self.sim.jaws([0., 0.], 0., False)
        return self.snapshot()

    def step(self, payload, now):
        """Consume one fresh robot-frame packet and return the post-step state."""
        raw = self._packet(payload, now)
        if raw is None:
            return self.snapshot()
        # Integrate against sampling time, never against a delayed burst's arrival rate.
        self.trial.advance(raw, self.stamp)
        return self.snapshot()

    def snapshot(self):
        tr, s = self.trial, self.sim
        p, r = tr.goal if tr.goal is not None else (s.p, s.r)
        active = list(tr.mapping.active)
        wait = tr.mapping.wait_release
        flags = list(tr.flags)
        if np.max(abs(s.wanted - s.gaps)) > .01:
            flags.append("夹爪限速")
        if wait:
            state, status, hint = "waiting", self.reason, "恢复跟踪后松开两侧握，再握住要控制的一侧"
        elif not any(active):
            state, status, hint = "idle", "双臂保持", "侧握接管对应手臂"
        elif tr.diagnostic:
            state, status, hint = "blocked", tr.diagnostic["cause"], tr.diagnostic["hint"]
        elif flags:
            state, status, hint = "limited", " · ".join(flags), "保持侧握会继续追赶，松握即停"
        else:
            state, status, hint = "following", tr.status, "松开侧握保持，重握重新对齐"
        return dict(
            seq=self.seq, source="sim", state=state, status=status, hint=hint,
            active=active, waitRelease=wait,
            anchored=[on and not cont for on, cont in zip(active, tr.mapping.continuing)],
            q=s.q.reshape(2, 6).tolist(), bodies=_bodies(s.s), force=[None, None],
            actual=_poses(s.p, s.r), target=_poses(p, r),
            gaps=s.gaps.tolist(), wanted=s.wanted.tolist(),
            lag=(1000 * np.linalg.norm(p - s.p, axis=1)).round(3).tolist(),
            twist=np.rad2deg(Rotation.from_matrix(r @ s.r.transpose(0, 2, 1)).magnitude()).round(3).tolist(),
            diagnostic=dict(tr.diagnostic), flags=flags)
