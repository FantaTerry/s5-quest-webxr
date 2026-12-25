"""Local, selective Quest event capture. The UI owns opt-in and the clock."""
from collections import deque
import json
import math
import os
from pathlib import Path

import numpy as np

from . import pair, routes, teach_model
from .pilot import LOGS, SIDES, Recording, raw_pose_is_valid


WINDOW_S = 2.
SAMPLE_HZ = 20
MAX_SECONDS = 15 * 60.
MAX_BYTES = 16 * 1024 * 1024
MAX_EVENTS = 2048
MAX_DT = .25


def settings(tr):
    s, bridge = tr.sim.s, tr.mapping.bridge
    return dict(model_xml_sha256=s.hash,
                independent_requested=tr.independent_requested,
                joint_limits_rad=np.column_stack((s.lo, s.hi)).tolist(),
                min_sigma=routes.SIGMA, wrist_min_deg=routes.WRIST,
                geometry_margin_mm=routes.GAP*1000,
                ignored_geom_pairs=sorted(sorted(s.m.geom(int(i)).name for i in ids)
                                          for ids in s.assembly),
                gripper=dict(mapping="continuous", deadzone=teach_model.JAW_DEADZONE,
                             carry_min_mm=26, max_mm=80,
                             speed_mm_s=teach_model.JAW_RATE, step_mm=teach_model.JAW_STEP,
                             opposing_finger_contacts=len(tr.sim.finger_pairs),
                             opposing_finger_rule="touch allowed, penetration rejected"),
                max_substeps=3,reference_hz=60,step_mm=teach_model.STEP_M*1000, step_deg=math.degrees(teach_model.STEP_RAD),
                joint_step_deg=math.degrees(teach_model.JOINT_STEP),
                midpoint_budget_mm=pair.LIMIT_MM, axis_reserve_mm=pair.RESERVE_MM,
                axis_bounds_mm=(np.stack((tr.sim.low, tr.sim.high))*1000).tolist(),
                smooth_alpha=bridge.smooth_alpha, grip_threshold=bridge.grip_threshold,
                pose_scale=bridge.pose_scale, mapping_matrix=np.asarray(bridge.mapping).tolist())


def angle(a, b):
    cos = (np.sum(a*b, axis=(1, 2))-1)*.5
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def errors(tr):
    """Per-arm tracking errors in the controlled dimensions only."""
    if tr.goal is None:
        return None
    p, r = tr.goal
    if tr.mode=="carry" and tr.task and "command_m" in tr.task:
        if tr.task["command_m"] is None:
            return None
        p = np.asarray(tr.task["command_m"])
    dp = p-tr.sim.p
    if tr.mode in ("solo", "share"):
        return np.r_[np.abs(dp[:, 1])*1000, 0., 0.]
    turn = np.zeros(2) if tr.mode=="carry" else angle(r, tr.sim.r)
    return np.r_[np.linalg.norm(dp, axis=1)*1000, turn]


def classify(tr, tracked, operating):
    """Identify controller decisions independently of tracking errors."""
    status = getattr(tr,"diagnostic",{}).get("cause") or tr.status
    if tr.goal is None:
        if operating:
            if "中断" in status or "停滞" in status:
                yield "stream", status
            elif not tracked or "跟踪" in status:
                yield "tracking", "手柄跟踪丢失"
        return
    for flag in getattr(tr, "flags", ()):
        if flag in ("夹爪行程受限", "跳变保护", "姿态变化限幅"):
            yield "guard", flag
    if status == "双臂分担":
        yield "share", status
        return
    if (tr.task or {}).get("phase") == "blocked":
        yield "carry", status
        return
    for tag, parts in (
        ("gap", ("间隙", "碰撞")), ("singular", ("奇异", "腕部受限")),
        ("joint", ("关节", "限位")), ("ik", ("逆解",)),
        ("clip", ("受限", "范围", "截断", "限幅", "无效", "跳变保护")),
    ):
        if any(word in status for word in parts):
            yield tag, status
            return


def step_capped(tr, prev, err):
    if err is None:
        return False
    if "跟随限步" in getattr(tr, "flags", ()):
        return True
    # Sim.step can cap translation/rotation while its status remains 跟随.
    # Require both a measured full step and a residual in that dimension.
    if prev is not None and np.max(err) > 1e-3:
        p, r = prev
        dist = np.linalg.norm(tr.sim.p-p, axis=1)
        turn = angle(tr.sim.r, r)
        if (np.any((dist >= teach_model.STEP_M-1e-7) & (err[:2] > 1e-3))
                or np.any((turn >= math.degrees(teach_model.STEP_RAD)-1e-5) & (err[2:] > 1e-3))):
            return True
    return False


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class EventLog(Recording):
    """A bounded Replay-compatible log plus per-event statistics at full rate.

    Adjacent samples with the same reason, mode and reset id count once.
    Pure redistribution is an intervention, not a failure to progress.
    """
    def __init__(self, folder=LOGS):
        super().__init__(Path(folder))
        self.blocks = 0
        self.summary = ""
        self.report_path = None
        self._limited = False
        self._ring = deque(maxlen=int(WINDOW_S*SAMPLE_HZ)+4)
        self._next = -math.inf
        self._last_display = None

    @property
    def active(self):
        return self.file is not None

    def _begin(self, tr, now):
        origin = self._ring[0][0] if self._ring else now
        super().start(origin, "quest", tr.sim.s.hash)
        self.report_path = self.path.with_suffix(".summary.json")
        self.blocks, self.summary = 0, ""
        self._size = self.path.stat().st_size
        self._until, self._last_report = now+WINDOW_S, -math.inf
        self._last, self._prev, self._context = now, None, None
        self._open, self._operating = {}, False
        self._stage, self._step_start = set(), None
        self._report = dict(format="s5-events-1", trace=self.path.name, settings=settings(tr),
                            limits=dict(window_s=WINDOW_S, hz=SAMPLE_HZ, max_s=MAX_SECONDS,
                                        max_jsonl_bytes=MAX_BYTES, max_events=MAX_EVENTS),
                            first_grip_s=round(now-origin, 6), events=[], manual_marks_s=[], task_changes=[],views=[],
                            frames_written=0, frames_processed=0, clips_s=[],
                            peak_order=["left_mm","right_mm","left_deg","right_deg"],
                            peak_error=None, controlled_dimensions="solo/share:y; carry/gauge:xyz; turn:roll; others:xyz+rotation",
                            duration_rule="observed host intervals, capped at 250 ms each",
                            by_reason={}, by_mode={}, step_limit_by_mode={})

    def _snapshot(self, now, reason="active"):
        report = self._report
        report.update(end_reason=reason, elapsed_s=round(now-self.start_time, 6),
                      blocks=self.blocks, marks=self.marks, jsonl_bytes=self._size)
        tmp = self.report_path.with_suffix(".tmp")
        tmp.write_text(_encode(report)+"\n", encoding="utf8")
        tmp.replace(self.report_path)
        self._last_report = now

    def _flush(self):
        while self._ring:
            _, row = self._ring.popleft()
            row["t"] = round(row["t"]-self.start_time, 6)
            line = _encode(row)
            size = len(line.encode("utf8"))+len(os.linesep)
            if self._size+size > MAX_BYTES:
                self._finish("size_limit")
                return
            self.file.write(line+"\n")
            self._size += size
            self._report["frames_written"] += 1
            clips = self._report["clips_s"]
            if not clips or row["t"]-clips[-1][1] > MAX_DT:
                clips.append([row["t"],row["t"]])
            else:
                clips[-1][1] = row["t"]

    def _finish(self, reason):
        if self.active:
            super().stop()
            if self.report_path is not None:
                self._snapshot(self._last, reason)
        self._limited = reason.endswith("_limit")
        self._ring.clear()
        self._next = -math.inf

    def stop(self):
        self._finish("stopped")

    def _events(self, tr, kinds, t, dt, context):
        report = self._report
        changed = kinds != set(self._open) or context != self._context
        for key, event in list(self._open.items()):
            event["duration_s"] = round(event["duration_s"]+dt, 6)
            event["end_s"] = t
            totals = report["by_reason"][event["reason"]]
            totals["duration_s"] = round(totals["duration_s"]+dt, 6)
            if key not in kinds or context != self._context:
                del self._open[key]
        for tag, reason in sorted(kinds):
            if (tag, reason) not in self._open:
                if len(report["events"]) >= MAX_EVENTS:
                    self._finish("events_limit")
                    return False
                blocked = tag != "share"
                if blocked:
                    self.blocks += 1
                    self.summary = reason
                event = dict(id=len(report["events"])+1, kind=tag, reason=reason, blocked=blocked,
                             mode=tr.mode, case=tr.case, reset_id=tr.reset_id,
                             start_s=t, end_s=t, duration_s=0., frames=0, peak_error=None)
                report["events"].append(event)
                self._open[tag, reason] = event
                totals = report["by_reason"].setdefault(reason, dict(count=0,duration_s=0.))
                totals["count"] += 1
            self._open[tag, reason]["frames"] += 1
        return changed

    def _step_stats(self, mode, capped, t, dt):
        """Single-frame slew limiting is common and does not mean blocked."""
        steps = self._report["step_limit_by_mode"]
        if self._step_start is not None:
            prev = steps[self._context[0]]
            prev["duration_s"] = round(prev["duration_s"]+dt, 6)
        if not capped:
            self._step_start = None
            return False
        stats = steps.setdefault(mode, dict(count=0, frames=0, duration_s=0., first_sustained_s=None))
        if self._step_start is None or self._context[0]!=mode:
            stats["count"] += 1
            self._step_start = t
        stats["frames"] += 1
        if stats["first_sustained_s"] is None and t-self._step_start >= .25:
            stats["first_sustained_s"] = self._step_start
            return True
        return False

    def update(self, tr, raw, now, allow, mark=False):
        if not allow:
            self._last_display = None
            self._finish("disabled")
            return
        if self._limited:
            return
        # X switches the view after the old frame was drawn. Its last age
        # must not carry over to the new view, even in the pre-grip buffer.
        display = tr.view, tr.view_tilt
        age = tr.feed_age
        if (display != self._last_display or tr.view not in ("fusion","cameras")
                or type(age) is not int or not 0 <= age < 60000):
            age = None
        self._last_display = display
        while self._ring and self._ring[0][0] < now-WINDOW_S:
            self._ring.popleft()
        tracked = all(raw_pose_is_valid(raw.get(k, {}).get("pose", ())) for k in SIDES)
        if not self.active:
            if not tracked:
                self._ring.clear()
                return
            if tr.goal is None:
                self._sample(tr, raw, now, age=age)
                return
            self._begin(tr, now)
        if now-self.start_time >= MAX_SECONDS:
            self._finish("time_limit")
            return

        dt = min(MAX_DT, max(0., now-self._last))
        self._last = now
        t = round(now-self.start_time, 6)
        report = self._report
        report["frames_processed"] += 1
        views = report["views"]
        change_view = not views or (views[-1]["view"], views[-1]["tilt"]) != display
        if change_view:
            views.append(dict(view=tr.view, tilt=tr.view_tilt, t=t,
                              camera_age_peak_ms=None, guide_follow=0, guide_recover=0))
        period = views[-1]
        if age is not None:
            period["camera_age_peak_ms"] = max(period["camera_age_peak_ms"] or 0, age)
        kind = (tr.guide or {}).get("kind")
        if tr.view in ("fusion","model") and kind in ("follow","recover"):
            period["guide_"+kind] += 1
        context = (tr.mode, tr.case, tr.reset_id)
        if context != self._context:
            self._prev, self._operating = None, False
            self._stage = set()
        err = errors(tr)
        kinds = set(classify(tr, tracked, self._operating))
        step_clip = self._step_stats(tr.mode, step_capped(tr,self._prev,err), t, dt)
        self._prev = (tr.sim.p.copy(), tr.sim.r.copy()) if tr.goal is not None else None
        self._operating = tr.goal is not None or bool(kinds)
        prior = bool(self._open)
        changed = self._events(tr, kinds, t, dt, context)
        if not self.active:
            return
        self._context = context
        task = getattr(tr,"task",None) or {}
        stage = {k for k in ("held","done") if task.get(k)}
        if task.get("phase") in ("missed","dropped"):
            stage.add(task["phase"])
        transitions = sorted(stage - self._stage)
        self._stage = stage
        for name in transitions:
            report["task_changes"].append(dict(t=t,mode=tr.mode,stage=name,reset_id=tr.reset_id))
        if err is not None and np.isfinite(err).all():
            mode = report["by_mode"].setdefault(tr.mode,dict(frames=0, peak_error=None))
            mode["frames"] += 1
            for dest in (report, mode, *self._open.values()):
                dest["peak_error"] = np.maximum(err,dest["peak_error"] or 0).round(6).tolist()
        if mark:
            report["manual_marks_s"].append(t)
            self.marks += 1
        # Missing input has no useful pose stream. Keep its onset and recovery.
        # A long stationary block needs the onset and release, not identical
        # pose samples throughout. Its duration still includes all observed frames.
        if change_view or mark or transitions or step_clip or (changed and (kinds or prior)):
            self._until = now+WINDOW_S
        if tracked or changed or mark:
            self._sample(tr, raw if tracked else {}, now, bool(mark),
                         change_view or changed or transitions or step_clip, age=age)
        if now <= self._until:
            self._flush()
        if self.active and (mark or (changed and not tracked) or ((tracked or changed) and now-self._last_report >= 1.)):
            self._snapshot(now)

    def _sample(self, tr, raw, now, mark=False, force=False, age=None):
        if now+1e-9 < self._next and not (mark or force):
            return
        if now+1e-9 >= self._next:
            self._next = self._next+1/SAMPLE_HZ if now-self._next < 1/SAMPLE_HZ else now+1/SAMPLE_HZ
        row = tr.row(now, raw, "quest", mark=mark)
        row.update(view=tr.view, tilt=tr.view_tilt, feed_age_ms=age, guide=tr.guide)
        for hand in row["hands"].values():
            for key in ("grip","trigger"):
                if not math.isfinite(hand.get(key, 0.)):
                    hand[key] = 0.
        if self.active and self._open:
            row["event_ids"] = [event["id"] for event in self._open.values()]
        self._ring.append((now, row))
