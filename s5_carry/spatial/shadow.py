"""Read-only field preview. Never connects to an SDK, robot, file or socket.

Call step with the *current* metadata from sensors.Field.read() and the
same server clock as Controller. A bridge item is a visualization record,
not a robot setpoint. It is relative to the last clutch and never additive.
"""
from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from quest_s5_lab.pair_input import PairReference
from .controls import SIDES, TIMEOUT, _Guard, _finite
from .sensors import FRAME, _identifier, _matrix, _rotation


def _poses(p, r):
    return np.column_stack((p, Rotation.from_matrix(r).as_quat())).tolist()


def _force(meta):
    """Use separately verified common-frame external force only, never raw wrench."""
    result = [None, None]
    verified, values = meta.get("calibratedForce"), meta.get("force")
    if not all(isinstance(a, (list, tuple)) and len(a) == 2 for a in (verified, values)):
        return result
    for i in range(2):
        if verified[i] is True:
            try:
                result[i] = _matrix(values[i], (3,), "force").tolist()
            except ValueError:
                pass
    return result


class Shadow(_Guard):
    """Preview hand intent against independent, measured robot TCPs.

    The 05 PairReference uses XRToolKit TeleopCore in the common robot
    frame. A hand's first valid grip anchors both pose and orientation.
    Gaps are always unknown. wanted is a 0..80 mm preview scale, never a
    measured PGI value or an instruction to a gripper.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.identity = self.capture = self.capture_expiry = None
        return self._start(PairReference(independent=True))

    def stop(self, reason="已暂停"):
        self._suspend(reason)
        self.p = self.r = self.goal = self.q = self.bodies = self.bridge = None
        self.wanted, self.force = [None, None], [None, None]
        self.expiry = math.inf
        return self.snapshot()

    def _advance_clock(self, now):
        if not super()._advance_clock(now):
            return False
        if now >= self.expiry:
            self.stop("现场读数过期")
        return True

    def _read(self, meta, now):
        if (not isinstance(meta, dict) or meta.get("source") != "field"
                or meta.get("tcpVerified") is not True or meta.get("registered") is not True
                or not _identifier(meta.get("calibrationId")) or meta.get("frame") != FRAME):
            raise ValueError("Unverified common TCP frame")
        age = meta.get("ageMs")
        if not _finite(age) or not 0 <= age < TIMEOUT*1000:
            raise ValueError("Expired field data")
        p = _matrix(meta.get("tcp"), (2, 3), "tcp")
        r = _matrix(meta.get("rot"), (2, 3, 3), "rot")
        for rotation in r:
            _rotation(rotation)
        q = None if meta.get("q") is None else _matrix(meta["q"], (2, 6), "q").tolist()
        bodies = (None if meta.get("bodies") is None else
                  _matrix(meta["bodies"], (512,), "bodies").tolist())
        capture = meta.get("capture_ns")
        expiry = now + TIMEOUT - age * .001
        # A wrist reading may already be older than this pose.
        if "remainingMs" in meta:
            if not _finite(meta["remainingMs"]) or meta["remainingMs"] <= 0:
                raise ValueError("Stale component")
            expiry = min(expiry, now+meta["remainingMs"]*.001)
        if type(capture) is not int or capture < 0:
            raise ValueError("Bad capture time")
        if self.capture is not None and capture < self.capture:
            raise ValueError("Non-monotonic capture")
        if capture == self.capture:
            # Reusing metadata between two client updates cannot renew it.
            expiry = min(expiry, self.capture_expiry)
        if expiry <= now:
            raise ValueError("Stale TCP")
        self.capture, self.capture_expiry = capture, expiry
        identity = (meta.get("calibrationId"), meta.get("example") is True)
        if self.identity is not None and self.identity != identity:
            self.stop("公共坐标已变化")
        self.identity = identity
        self.p, self.r, self.q, self.bodies = p, r, q, bodies
        self.expiry = expiry
        self.force = _force(meta)

    def step(self, payload, now, meta):
        raw = self._packet(payload, now)
        if not _finite(now) or now != self.clock:
            return self.snapshot()
        try:
            self._read(meta, now)
        except (ValueError, TypeError, OverflowError):
            return self.stop("现场 TCP 缺失、过期或未核验")
        self.goal, self.bridge, self.wanted = None, None, [None, None]
        if raw is None or (self.mapping.wait_release and any(h["grip"] >= .4 for h in raw.values())):
            return self.snapshot()
        self.goal = self.mapping.update(raw["left"], raw["right"], self.p, self.r)
        if self.goal is None:
            return self.snapshot()
        p, r = self.goal
        # Signal the earliest deadline to the host watcher. Its one-use ticket
        # may predate both request arrival and the newest TCP measurement.
        self.expiry = min(self.expiry, self.stamp + TIMEOUT)
        self.bridge = dict(seq=self.seq, t=self.stamp, expires=self.expiry,
                           preview=True, example=self.identity[1], left=None, right=None)
        for i, side in enumerate(SIDES):
            if not self.mapping.active[i]:
                continue
            # Desired displacement from the measured TCP at regrip. The
            # wrist rotation acts on the left in the common robot basis.
            _, _, p0, r0 = self.mapping.anchors[i]
            delta = (p[i] - p0).tolist() + Rotation.from_matrix(r[i] @ r0.T).as_quat().tolist()
            trigger = raw[side]["trigger"]
            if self.mapping.continuing[i]:
                self.wanted[i] = 80. * (1. - float(np.clip((trigger - .03) / .94, 0., 1.)))
            self.bridge[side] = dict(delta=delta, trigger=trigger, request_mm=self.wanted[i],
                                     anchored=not self.mapping.continuing[i])
        return self.snapshot()

    def snapshot(self):
        active = list(self.mapping.active)
        wait = self.mapping.wait_release
        actual = target = None
        lag, twist = [None, None], [None, None]
        if self.p is not None:
            p, r = self.goal if self.goal is not None else (self.p, self.r)
            actual, target = _poses(self.p, self.r), _poses(p, r)
            lag = (1000 * np.linalg.norm(p - self.p, axis=1)).round(3).tolist()
            turn = Rotation.from_matrix(r @ self.r.transpose(0, 2, 1)).magnitude()
            twist = np.rad2deg(turn).round(3).tolist()
        if wait:
            state, status, hint = "waiting", self.reason, "恢复有效反馈，双松后重握"
        elif not any(active):
            state, status, hint = "idle", "已松握", "侧握后以对应实测末端为起点"
        else:
            side = "双手" if all(active) else ("左手" if active[0] else "右手")
            state, status, hint = "preview", side + "意图", "未发送指令，松开侧握清除目标"
        return dict(source="field", seq=self.seq, state=state, status="仅预览 · "+status,
                    example=bool(self.identity and self.identity[1]), hint=hint,
                    active=active, waitRelease=wait, tcpVerified=self.p is not None,
                    anchored=[on and not cont for on, cont in zip(active, self.mapping.continuing)],
                    actual=actual, target=target, lag=lag, twist=twist, force=deepcopy(self.force),
                    q=deepcopy(self.q), bodies=deepcopy(self.bodies), gaps=[None, None],
                    wanted=list(self.wanted), bridge=deepcopy(self.bridge), flags=[], diagnostic={})
