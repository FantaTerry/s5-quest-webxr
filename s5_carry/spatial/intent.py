"""Hand intent over a recorded frame. No motion, IK, hardware output or file I/O.

Recording.bodies contains 05 FK from the two measured joint vectors in the
reconstruction's coordinate system. Only the transforms through Link_06 are
trusted here. For display the *virtual* jaw centre is 160 mm along its local
+Z, exactly the nominal 05 model offset. This does not identify the mounted
tools or equate the two controllers' independent user-coordinate systems.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from quest_s5_lab.pair_input import PairReference
from .controls import SIDES, _Guard, _finite
from .sensors import FRAME, _matrix, _pose

FLANGES = (50, 66)
TOOL_M = .160


def _matched(row, channel):
    record = row.get(channel) if isinstance(row, dict) else None
    if not isinstance(record, dict):
        return False
    sample, dt = record.get("sample"), record.get("dt_ms")
    return (type(sample) is int and sample >= 0 and _finite(dt) and abs(dt) <= 25.)


def _raw_norms(meta, matches):
    """Raw force in N, including tool weight and bias. No torque or direction."""
    result = [None, None]
    values = meta.get("wrench")
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        return result
    for i, row in enumerate(values):
        if _matched(matches[i], "ft"):
            try:
                force = _matrix(row, (6,), "wrench")[:3]
                magnitude = math.hypot(*force)
                if math.isfinite(magnitude):
                    result[i] = magnitude
            except ValueError:
                pass
    return result


def _poses(p, r):
    return np.column_stack((p, Rotation.from_matrix(r).as_quat())).tolist()


def _reference(meta):
    if (not isinstance(meta, dict) or meta.get("frame") != FRAME
            or meta.get("source") not in ("real-1225", "replay")
            or type(meta.get("example")) is not bool):
        raise ValueError("Missing recording provenance")
    matches = meta.get("channelMatch")
    if (not isinstance(matches, (list, tuple)) or len(matches) != 2
            or not all(_matched(row, "q") for row in matches)):
        raise ValueError("Missing or unsynchronized joints")
    ids = meta.get("bodyIds")
    if not isinstance(ids, (list, tuple)) or not all(i in ids for i in FLANGES):
        raise ValueError("Missing flange transforms")
    q = _matrix(meta.get("q"), (2, 6), "q")
    bodies = _matrix(meta.get("bodies"), (512,), "bodies")
    # WebGL matrices are flat, column-major. Do not use unverified tool bodies.
    world = bodies.reshape(32, 4, 4).transpose(0, 2, 1)
    flanges = np.stack([_pose(world[i - 44]) for i in FLANGES])
    r = flanges[:, :3, :3]
    origin = flanges[:, :3, 3]
    p = origin + TOOL_M * r[:, :, 2]
    return dict(flange=_poses(origin, r), actual=_poses(p, r), rawN=_raw_norms(meta, matches),
                toolOffsetMm=TOOL_M * 1000,
                q=q.tolist(), bodies=bodies.tolist(), example=meta["example"],
                recordingSource=meta["source"])


def reference(meta):
    """Return visual references for one replay frame, ignoring reported TCP.

    Raises ValueError when joint feedback or provenance is invalid. Missing
    wrist measurements only clear the corresponding rawN entry.
    """
    ref = _reference(meta)
    return {k: ref[k] for k in ("actual", "flange", "rawN", "toolOffsetMm")}


class Intent(_Guard):
    """Map fresh hand packets into preview targets while a replay runs or pauses.

    Input age uses host time. Archived sample times are only for matching
    channels within a frame. The host must stop the session on source changes.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.identity = None
        return self._start(PairReference(independent=True))

    def stop(self, reason="已暂停"):
        self._suspend(reason)
        self.ref = self.goal = None
        self.wanted = [None, None]
        return self.snapshot()

    def step(self, payload, now, meta):
        hands = self._packet(payload, now)
        if not _finite(now) or now != self.clock:
            return self.snapshot()
        try:
            ref = _reference(meta)
        except (ValueError, TypeError, OverflowError):
            return self.stop("缺少同帧关节或法兰参考")
        identity = (ref["recordingSource"], ref["example"])
        if self.identity is not None and self.identity != identity:
            self.stop("回放来源已变化")
            hands = None
        self.identity, self.ref = identity, ref
        self.goal, self.wanted = None, [None, None]
        if hands is not None:
            anchor = np.asarray(ref["actual"])
            self.goal = self.mapping.update(hands["left"], hands["right"], anchor[:, :3],
                                            Rotation.from_quat(anchor[:, 3:]).as_matrix())
            for i, side in enumerate(SIDES):
                if self.mapping.continuing[i]:
                    value = hands[side]["trigger"]
                    self.wanted[i] = 80. * (1. - float(np.clip((value - .03) / .94, 0., 1.)))
        return self.snapshot()

    def snapshot(self):
        active = list(self.mapping.active)
        wait = self.mapping.wait_release
        src, example = self.identity or (None, False)
        actual = target = flange = bodies = q = None
        raw = [None, None]
        lag, twist = [None, None], [None, None]
        if self.ref is not None:
            ref = self.ref
            bodies, q = list(ref["bodies"]), np.array(ref["q"]).tolist()
            raw, flange = list(ref["rawN"]), np.array(ref["flange"]).tolist()
            a = np.asarray(ref["actual"])
            actual, target = a.tolist(), a.tolist()
            lag, twist = [0., 0.], [0., 0.]
            if self.goal is not None:
                p, r = self.goal
                target = _poses(p, r)
                lag = (1000 * np.linalg.norm(p - a[:, :3], axis=1)).round(3).tolist()
                rot = Rotation.from_matrix(r) * Rotation.from_quat(a[:, 3:]).inv()
                twist = np.rad2deg(rot.magnitude()).round(3).tolist()
        if wait:
            state, status, hint = "waiting", self.reason, "恢复跟踪和回放，松开两侧握再接管"
        elif any(active):
            side = "双手" if all(active) else ("左手" if active[0] else "右手")
            state, status, hint = "preview", side+"请求", "仅显示请求，松握清除目标"
        else:
            state, status, hint = "idle", "已松握", "侧握试调目标，回放双臂不跟随"
        prefix = "合成测试" if example else "离线预览"
        return dict(source="record", recordingSource=src, seq=self.seq, state=state,
                    status=prefix+" · "+status, hint=hint, example=example,
                    active=active, waitRelease=wait, preview=True, tcpVerified=False,
                    anchored=[a and not c for a, c in zip(active, self.mapping.continuing)],
                    actual=actual, target=target, lag=lag, twist=twist, flange=flange,
                    toolOffsetMm=TOOL_M*1000, rawN=raw, force=[None, None], gaps=[None, None],
                    q=q, bodies=bodies, wanted=list(self.wanted), bridge=None, flags=[], diagnostic={})
