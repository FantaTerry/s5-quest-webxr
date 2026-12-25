"""Local-only MuJoCo pilot. No ROS, JAKA connection or hardware commands."""
import argparse
import bisect
from datetime import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import mujoco as mj
import numpy as np
import pygame as pg

from XRToolKit.VR_safe.src.vr_safe_teleop.vr_safe_teleop.quest_source import SdkQuestSource
from XRToolKit.VR_safe.src.vr_safe_teleop.vr_safe_teleop.xrt_adapter import raw_pose_is_valid
from .pair_input import PairReference
from .teach_model import Sim, STEP_M, STEP_RAD
from . import exercises
from .exercises import MODES, AXIAL, RULES

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "pilot_logs"
SIDES = ("left", "right")
CASES = {"center": "居中", "left": "左侧偏紧", "right": "右侧偏紧"}
SIZE = (1100, 684)
W, H = 734, 484
BG = "#101822"
PANEL = "#1E2C3A"
WHITE = "#F3F7F9"
FAINT = "#B4C4D2"
AQUA = "#5EE1CB"
GOLD = "#FFBC65"
RED = "#FF817D"


def sample(left_x=-.20, right_x=.20, grip=True):
    """Synthetic Quest-format samples for a bench check without an SDK."""
    return {side: dict(pose=[x, 1.2, -.4, 0., 0., 0., 1.], grip=float(grip))
            for side, x in zip(SIDES, (left_x, right_x))}


def keyboard(raw, keys, dt, free):
    for side, letters in zip(SIDES, ("adwsqe", "jlikuo")):
        hand = raw[side]
        hand["grip"] = float(not keys[pg.K_SPACE])
        if hand["grip"]:
            a, d, w, s, q, e = (int(keys[ord(k)]) for k in letters)
            inc = np.array([d-a, w-s if free else 0, q-e if free else 0])
            hand["pose"][:3] = (np.array(hand["pose"][:3]) + .065*min(.05, dt)*inc).tolist()
    return raw


class Timestamp:
    """Detect a stalled SDK source clock, without assuming its epoch."""
    def __init__(self):
        self.stamp = self.when = None

    def ok(self, stamp, now):
        if stamp is None:
            return True  # source cannot report freshness, shown on screen
        if self.stamp != stamp:
            self.stamp, self.when = stamp, now
        return stamp > 0 and now-self.when < .25


class Trial:
    def __init__(self):
        self.sim = Sim()
        self.mode, self.case = "free", "center"
        self.independent_requested = False
        self.front = True
        self.reset_id = 0
        self.reset()

    def reset(self):
        self.reset_id += 1
        if self.mode in ("targets","turn","gauge","carry"):
            self.case="center"
        self.sim.reset(self.case)
        # These two tasks can command both arms from a single shared goal.
        self.mapping = PairReference(self.independent_requested and self.mode not in ("carry", "share"))
        self.raw = sample()
        self.goal = None
        self.status = "已就绪"
        self.clock = Timestamp()
        self.last_time = None
        self.flags = []
        self.task = None
        self.box = None
        self.inside = None
        self.diagnostic = {}
        self.raw_goal = None
        self.substeps = 0
        self.guide=None
        self.view="desktop"
        self.view_tilt=None
        self.feed_age=None
        self.budget = 0.
        exercises.setup(self)
        if self.mode == "carry":
            from .box_task import BoxTask
            self.box = BoxTask()
            self.task = self.box.state()
        elif self.mode == "targets":
            self.task = dict(points=[[.53,.19,1.09],[.445,-.21,1.02]],
                             hint="左右分别对准两个光环，保持半秒",done=False)

    def points(self,now):
        dist = np.linalg.norm(self.sim.p-np.asarray(self.task["points"]),axis=1)*1000
        self.task["errors_mm"]=dist.round(1).tolist()
        if self.task["done"]:
            return
        if np.max(dist) <= 18:
            if self.inside is None:
                self.inside=now
            if now-self.inside>=.5:
                self.task.update(done=True,hint="对准完成 · 松开侧握后短按 B 重试")
        else:
            self.inside=None
        if not self.task["done"]:
            self.task["hint"]=f"两侧进入 18 mm 内保持半秒    左 {dist[0]:.0f}   右 {dist[1]:.0f} mm"

    def advance(self, raw, now, stamp=None, focused=True):
        self.goal = None
        self.raw_goal = None
        self.substeps = 0
        self.diagnostic = {}
        self.flags = []
        dt = 0. if self.last_time is None else max(0.,now-self.last_time)
        self.last_time = now
        # Reject invalid bilateral data before asking for any target.
        valid = all(raw_pose_is_valid(raw.get(k, {}).get("pose", ())) for k in SIDES)
        fresh = self.clock.ok(stamp, now)
        if not focused or not fresh or not valid:
            self.budget=0.
            self.sim.jaws([0,0],dt,False)
            self.inside=None
            if self.box:
                self.box.advance(self.sim,None,self.sim.gaps)
                self.task=self.box.state()
            self.mapping.update({}, {}, self.sim.p, self.sim.r)
            if not focused:
                self.status = "窗口暂停"
            else:
                self.status = "输入时戳停滞" if not fresh else "等待双手跟踪"
            return
        self.goal = self.mapping.update(raw["left"], raw["right"], self.sim.p, self.sim.r)
        triggers = [float(raw[k].get("trigger") or 0) for k in SIDES]
        if self.goal is None:
            self.budget=0.
            self.sim.jaws(triggers,dt,False)
            self.inside=None
            if self.box:
                self.box.advance(self.sim,None,self.sim.gaps)
                self.task=self.box.state()
        if self.mapping.stopped:
            self.status = "已停止 · 按退格键复位"
        elif self.mapping.bridge.dual_arm_mode:
            self.status = "请按 B 退出单手复制"
        elif self.mapping.wait_release:
            self.status = "请先松开两侧 Grip"
        elif self.goal is None:
            self.status = ("此任务需双握 · 双臂保持" if self.independent_requested and not self.mapping.independent
                           else "离合松开 · 保持当前位置")
        else:
            first = not any(self.mapping.continuing)
            if first and self.box:
                # A release can also occur between two browser packets.
                self.box.advance(self.sim, None, self.sim.gaps)
            self.raw_goal=self.goal
            exercises.constrain(self)
            p,r=self.goal
            enabled = self.mapping.continuing if self.mapping.independent else (True, True)
            if not all(enabled):
                # Do not let a task projection or residual IK error move a held side.
                p,r = p.copy(),r.copy()
                held = ~np.asarray(enabled)
                p[held], r[held] = self.sim.p[held], self.sim.r[held]
                self.goal = p,r
            # Compensate for a slow browser without enlarging individual IK
            # steps. Discard excess time and never pursue a stale target.
            elapsed=0. if first else min(.05,dt)
            self.budget=min(3.,self.budget+60*elapsed)
            count=max(1,int(self.budget+1e-6))
            self.budget=max(0.,self.budget-count)
            for _ in range(count):
                self.substeps+=1
                if not self.sim.jaws(triggers,elapsed/count,enabled,26. if self.box else 0.):
                    self.flags.append("夹爪行程受限")
                    self.diagnostic=dict(self.sim.diagnostic)
                if self.box:
                    self.status=self.box.advance(self.sim,self.goal,self.sim.gaps,dt=elapsed/count)
                    self.task=self.box.state()
                else:
                    self.status=self.sim.step(p,r,self.mode if self.mode in AXIAL else "free",enabled)
                    if self.status in ("双臂跟随","沿轴跟随") and not all(self.mapping.active):
                        self.status = "左跟随 · 右保持" if self.mapping.active[0] else "左保持 · 右跟随"
                if self.sim.diagnostic:
                    self.diagnostic=dict(self.sim.diagnostic)
                if self.diagnostic or (self.task or {}).get("phase")=="blocked":
                    break
            if self.mode=="targets":
                self.points(now)
            elif self.mode in ("turn","gauge"):
                exercises.update(self,now)
            intended=self.box.command if self.box else p
            if intended is not None and not self.diagnostic and self.mode not in AXIAL:
                delta=np.linalg.norm(intended-self.sim.p,axis=1)
                angular=np.trace(r @ self.sim.r.transpose(0,2,1),axis1=1,axis2=2)
                if np.any(delta>.0001) or (not self.box and np.any(angular<2.999999)):
                    self.flags.append("跟随限步")

    def row(self, t, raw, source, stamp=None, mark=False):
        def vector(v):
            return np.asarray(v).round(9).tolist()
        # Store only controller poses and relevant buttons. No headset or images.
        hands = {}
        for key in SIDES:
            h = raw.get(key, {})
            pose = h.get("pose", ())
            hands[key] = dict(pose=vector(pose) if raw_pose_is_valid(pose) else None,
                              grip=float(h.get("grip", 0.)),
                              trigger=float(h.get("trigger") or 0.),
                              pressed=[b for b in ("A", "B", "X", "Y", "second", "axis_click") if h.get(b)])
        return dict(t=round(t, 6), source=source, stamp_ns=stamp, case=self.case,
                    front=self.front, reset_id=self.reset_id,
                    independent=self.mapping.independent, active_hands=self.mapping.active,
                    anchored_now=[active and not prev for active,prev in
                                  zip(self.mapping.active,self.mapping.continuing)],
                    gaps_mm=vector(self.sim.gaps),task=dict(self.task) if self.task else None,flags=self.flags.copy(),
                    diagnostic=self.diagnostic.copy(),substeps=self.substeps,
                    raw_goal_m=vector(self.raw_goal[0]) if self.raw_goal and self.mode in ("turn","gauge") else None,
                    raw_goal_R=vector(self.raw_goal[1]) if self.raw_goal and self.mode in ("turn","gauge") else None,
                    mode=self.mode, hands=hands, status=self.status, mark=bool(mark),
                    target_m=None if self.goal is None else vector(self.goal[0]),
                    target_R=None if self.goal is None else vector(self.goal[1]),
                    q_rad=vector(self.sim.q), actual_m=vector(self.sim.p), actual_R=vector(self.sim.r))


class Recording:
    def __init__(self, folder=LOGS):
        self.folder, self.file, self.path = folder, None, None
        self.marks = 0

    def start(self, now, source, digest):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{source}.jsonl"
        self.file = self.path.open("x", encoding="utf8", buffering=1)
        self.file.write(json.dumps(dict(format="s5-pilot-1", model=digest, source=source,
                                        mujoco=mj.__version__, clock="host_monotonic_seconds"))+"\n")
        self.start_time, self.marks = now, 0

    def append(self, trial, now, raw, source, stamp=None, mark=False):
        rec = trial.row(now-self.start_time, raw, source, stamp, mark)
        self.file.write(json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")
        self.marks += int(mark)

    def stop(self):
        if self.file:
            self.file.close()
            self.file = None


class Replay:
    """Play recorded joint states by host time, not by running the controller again."""
    def __init__(self, path, digest):
        if str(path) == "latest":
            path = max(LOGS.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, default=None)
            if path is None:
                raise ValueError("pilot_logs 中尚无录制文件")
        with Path(path).open(encoding="utf8") as f:
            info = json.loads(f.readline())
            if info.get("format") != "s5-pilot-1" or info.get("model") != digest:
                raise ValueError("记录格式或仿真模型版本不匹配")
            self.rows = [json.loads(line) for line in f if line.strip()]
        self.ts = [r["t"] for r in self.rows]
        if not self.ts or not np.isfinite(self.ts).all() or np.any(np.diff(self.ts) < 0):
            raise ValueError("记录为空或时间戳无效")
        self.marks = [r["t"] for r in self.rows if r["mark"]]
        self.clips = [t for i,t in enumerate(self.ts) if i==0 or t-self.ts[i-1]>.25]
        self.source = info["source"]
        self.t, self.running, self.next_mark = 0., True, 0

    def next_clip(self):
        self.t = self.clips[bisect.bisect_right(self.clips, self.t) % len(self.clips)]
        self.running = True

    def seek_mark(self):
        if self.marks:
            self.t = max(0., self.marks[self.next_mark]-2.)
            self.next_mark = (self.next_mark+1) % len(self.marks)
            self.running = True

    def show(self, trial):
        self.t = float(np.clip(self.t, 0, self.ts[-1]))
        idx=max(0, bisect.bisect_right(self.ts, self.t)-1)
        if self.running and idx+1<len(self.rows) and self.ts[idx+1]-self.ts[idx]>.25 and self.t>self.ts[idx]+.2:
            idx+=1
            self.t=self.ts[idx]
        row = self.rows[idx]
        if self.t >= self.ts[-1]:
            self.running = False
        q = np.asarray(row["q_rad"])
        if q.shape != (12,) or not np.isfinite(q).all():
            raise ValueError("回放关节数据无效")
        s = trial.sim.s
        trial.sim.set_gaps(row.get("gaps_mm",[80,80]))
        trial.task=row.get("task")
        trial.flags=row.get("flags",[])
        trial.diagnostic=row.get("diagnostic",{})
        s.fk(q)
        mj.mj_forward(s.m, s.d)
        trial.sim.q = q
        b = [s.left, s.right]
        trial.sim.p = s.d.xpos[b].copy()
        trial.sim.r = s.d.xmat[b].reshape(2, 3, 3).copy()
        if np.max(np.abs(trial.sim.p-np.asarray(row["actual_m"]))) > 1e-5:
            raise ValueError("记录末端位置与关节回放不符")
        trial.mode, trial.case, trial.status = row["mode"], row["case"], row["status"]
        trial.front = row["front"]
        trial.goal = (np.array(row["target_m"]), np.array(row["target_R"])) if row["target_m"] else None


@lru_cache(None)
def font(size, bold):
    # pygame's Windows font enumeration may encounter a non-string registry value.
    if os.name=="nt":
        face=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/("msyhbd.ttc" if bold else "msyh.ttc")
        if face.is_file():
            return pg.font.Font(str(face),size)
    path = None
    for key in ["microsoftyahei", "notosanscjksc", "notosanscjkregular",
                "notosanscjkjp", "wenquanyizenhei", "simhei", "pingfangsc"]:
        path = pg.font.match_font(key, bold=bold)
        if path:
            break
    if not path:
        for item in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                     "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
            if Path(item).exists():
                path = item
                break
    if not path:
        raise RuntimeError("Install a Chinese font such as fonts-noto-cjk for the pilot UI.")
    return pg.font.Font(path, size)


def text(canvas, x, y, value, size=17, color=WHITE, bold=False, width=None):
    face = font(size, bold)
    if width and face.size(value)[0] > width:
        while value and face.size(value+"…")[0] > width:
            value = value[:-1]
        value += "…"
    canvas.blit(face.render(value, True, color), (x, y))


def draw_exercise(scene,task):
    """Visual-only exercise guides, also reconstructed in desktop replays."""
    def geom(center,size,color,kind=mj.mjtGeom.mjGEOM_BOX):
        g=scene.geoms[scene.ngeom]
        mj.mjv_initGeom(g,kind,np.asarray(size,dtype=float)/2,
                        np.asarray(center,dtype=float),np.eye(3).ravel(),np.array(color,dtype=np.float32))
        scene.ngeom+=1
    if not task:
        return
    mint=[.22,.95,.74,1.]
    amber=[1.,.69,.18,1.]
    if "points" in task:
        for i,p in enumerate(task["points"]):
            col=mint if task["done"] or task.get("ok",[False]*2)[i] else amber
            if task.get("kind")=="turn":
                for angle,color in [(20,amber),(task["angles"][i],mint)]:
                    a=np.deg2rad(angle)*(1 if i==0 else -1)
                    for h in np.arange(.005,.067,.005):
                        geom(np.array(p)+[0,h*np.sin(a),h*np.cos(a)],[.007]*3,color)
            elif task.get("kind")=="gauge":
                geom(p,[.054,task["widths"][i]*.001,.025],col)
            else:
                geom(p,[.036]*3,col[:3]+[.6],mj.mjtGeom.mjGEOM_SPHERE)
    elif "handles" in task:
        geom(task["center"],task["size"],mint if task["done"] else [.21,.55,.83,1.])
        for handle in task["handles"]:
            geom(handle,[.114,.026,.022],mint if task["held"] else amber)
            for sign in (-1,1):
                geom(np.asarray(handle)+[sign*.049,0,-.021],[.015,.022,.046],[.21,.55,.83,1.])
        g=np.array(task["goal"])
        w,h,z=task["size"]
        for sign in (-1,1):
            geom(g+[w*sign/2,0,z/2],[.006,h,.005],mint)
            geom(g+[0,h*sign/2,z/2],[w,.006,.005],mint)


def draw_view(renderer, trial, front):
    s = trial.sim.s
    cam = mj.MjvCamera()
    cam.lookat[:] = (.34, 0, 1.12) if front else (.33, 0, 1.02)
    cam.azimuth, cam.elevation, cam.distance = (180, -9, 1.40) if front else (0, -66, 1.34)
    renderer.update_scene(s.d, camera=cam)
    draw_exercise(renderer.scene,trial.task)
    image = pg.image.frombuffer(renderer.render().tobytes(), (W, H), "RGB").copy()
    if front:
        image = pg.transform.flip(image, True, False)
    left, right = renderer.scene.camera
    def project(xyz):
        rel = xyz - .5*(left.pos+right.pos)
        f = H*left.frustum_near/(left.frustum_top-left.frustum_bottom)
        uv = np.column_stack((np.cross(left.forward, left.up), -left.up))
        xy = np.rint([W/2, H/2] + (rel @ uv)*(f/np.maximum(.05, rel @ left.forward))[:, None]).astype(int)
        if front:
            xy[:, 0] = W-1-xy[:, 0]
        return xy
    target = trial.sim.p.copy()
    if trial.goal:
        if trial.mode=="carry" and trial.task and "command_m" in trial.task:
            if trial.task["command_m"] is not None:
                target[:] = trial.task["command_m"]
        elif trial.mode not in AXIAL:
            target[:] = trial.goal[0]
        else:
            target[:, 1] = trial.goal[0][:, 1]
    for side, (x, y), (u, v) in zip(("左", "右"), project(trial.sim.p), project(target)):
        if trial.goal:
            pg.draw.line(image, BG, (x, y), (u, v), 3)
            pg.draw.line(image, GOLD, (x, y), (u, v), 2)
            pg.draw.circle(image, BG, (u, v), 12, 4)
            pg.draw.circle(image, GOLD, (u, v), 11, 3)
        pg.draw.circle(image, BG, (x, y), 7)
        pg.draw.circle(image, AQUA, (x, y), 5)
        pg.draw.rect(image, BG, (x-17, y+17, 34, 28), border_radius=7)
        text(image, x-8, y+19, side, 16, WHITE, True)
    pg.draw.rect(image, BG, (12, H-39, 120, 29), border_radius=6)
    text(image, 23, H-36, "正面 · 镜像" if front else "上方 · 俯视", 16, WHITE)
    return image


def paint(canvas, ren, tr, source, rec, replay=None, front=True, now=0., unknown_clock=False):
    canvas.fill(BG)
    text(canvas, 24, 16, "双臂试操", 26, WHITE, True)
    text(canvas, 159, 24, "JAKA S5    /    MuJoCo    ·    运动学仿真", 17, FAINT)
    if replay:
        badge = f"回放   {replay.t:.1f} / {replay.ts[-1]:.1f} s     标记 {len(replay.marks)}"
        color = GOLD if any(abs(replay.t-m)<.4 for m in replay.marks) else AQUA
    elif rec.file:
        badge, color = f"●   正在记录   {now-rec.start_time:05.1f} s     标记 {rec.marks}", RED
    else:
        badge, color = ("已保存到 pilot_logs" if rec.path else "未记录"), FAINT
    text(canvas, 776, 21, badge, 17, color, True, 300)
    canvas.blit(draw_view(ren, tr, front), (22, 65))
    pg.draw.rect(canvas, PANEL, (774, 65, 304, H), border_radius=12)
    src = "Quest" if source == "quest" else "键盘"
    text(canvas, 794, 82, f"{src}    /    {CASES[tr.case]}", 18, FAINT)
    text(canvas, 794, 112, MODES[tr.mode], 27, WHITE, True)
    status = "跟随限步" if tr.status=="双臂跟随" and "跟随限步" in tr.flags else tr.status
    text(canvas, 794, 161, status, 17, GOLD if status=="跟随限步" else AQUA, True, 275)
    pg.draw.line(canvas, "#384B5C", (794, 202), (1058, 202))
    text(canvas, 794, 220, "两工具间距" if tr.mode not in AXIAL else "两工具横向间距", 17, FAINT)
    def gap(p):
        return 1000*np.linalg.norm(p[0]-p[1]) if tr.mode not in AXIAL else 1000*(p[0, 1]-p[1, 1])
    text(canvas, 794, 245, f"{gap(tr.sim.p):.1f} mm", 30, AQUA, True)
    ref = tr.goal[0] if tr.goal is not None else None
    wanted = "—" if ref is None else f"{gap(ref):.1f} mm"
    text(canvas, 794, 302, f"手柄目标    {wanted}", 18, GOLD)
    delta = "—" if ref is None else f"{1000*(tr.sim.p[:, 1]-ref[:, 1]).mean():+.1f} mm"
    if ref is not None and tr.mode not in AXIAL:
        cmd = (tr.task or {}).get("command_m",ref)
        error = "—" if cmd is None else "左 %.0f   右 %.0f mm"%tuple(
            np.linalg.norm(np.asarray(cmd)-tr.sim.p,axis=1)*1000)
        text(canvas, 794, 339, f"位置差   {error}", 17, WHITE)
    else:
        text(canvas, 794, 339, f"中点横向偏差    {delta}", 17, WHITE)
    pg.draw.line(canvas, "#384B5C", (794, 386), (1058, 386))
    text(canvas, 794, 407, "●  模拟末端", 17, AQUA)
    text(canvas, 794, 441, "○  当前操作目标", 17, GOLD)
    info = "无源时戳 · 仅看动作" if unknown_clock else ("夹爪   左 %.0f   右 %.0f mm"%tuple(tr.sim.gaps))
    text(canvas, 794, 499, info, 16, FAINT)
    if replay:
        lines = ["空格   暂停 / 播放      ← →   前后 1 秒      M   下一标记前 2 秒      Home   从头回放",
                 "N   下一片段        C   切换视角        Esc   退出       回放读取已记录的关节状态，不连接手柄。"]
    else:
        lines = [("双 Grip   操作      X   录制 / 结束      A   标记      松开任一 Grip   停住" if source=="quest"
                  else "A D / J L   左右手横移      W S / I K   升降      Q E / U O   纵深      空格   松开重握"),
                 "1   自由跟手       2   独立横移       3   协同横移       Tab   换起点       退格   复位       C   换视角"]
    text(canvas, 25, 564, lines[0], 18, WHITE, True)
    text(canvas, 25, 605, lines[1], 17, FAINT)
    note = (tr.diagnostic.get("hint") or (tr.task or {}).get("hint") or RULES[tr.mode]) if replay else "R   开始 / 结束记录       M   标记当前时刻       Esc   退出"
    text(canvas, 25, 644, note, 16, GOLD if replay else FAINT)


def run(args):
    source = "quest" if args.quest else "keyboard"
    sdk = None
    rec = Recording()
    try:
        if args.quest:
            sdk = SdkQuestSource()
        tr = Trial()
        replay = Replay(args.replay, tr.sim.s.hash) if args.replay else None
        if replay:
            source = replay.source
        pg.display.init()
        pg.font.init()
        pg.display.set_caption("Quest × 双 S5  |  仅仿真")
        info = pg.display.Info()
        scale = min(1., (info.current_w-20)/SIZE[0], (info.current_h-75)/SIZE[1])
        screen = pg.display.set_mode(tuple(int(v*max(.5, scale)) for v in SIZE), pg.RESIZABLE)
        canvas = pg.Surface(SIZE)
        was_a, was_x, focused = False, False, True
        flip_replay = False
        clock = pg.time.Clock()
        stamp_getter = getattr(sdk._xrt, "get_time_stamp_ns", None) if sdk else None
        with mj.Renderer(tr.sim.s.m, height=H, width=W) as renderer:
            if args.preview:
                tr.advance(sample(), 0.)
                paint(canvas, renderer, tr, source, rec)
                pg.image.save(canvas, args.preview)
                return
            while True:
                dt = clock.tick(60)/1000.
                now = time.monotonic()
                mark = toggle = reset = False
                for event in pg.event.get():
                    if event.type == pg.QUIT:
                        return
                    if event.type == pg.WINDOWFOCUSLOST:
                        focused = False
                    if event.type == pg.WINDOWFOCUSGAINED:
                        focused = True
                    if event.type != pg.KEYDOWN:
                        continue
                    key = event.key
                    if key == pg.K_ESCAPE:
                        return
                    if key == pg.K_c:
                        if replay:
                            flip_replay = not flip_replay
                        else:
                            tr.front = not tr.front
                    if replay:
                        if key == pg.K_SPACE:
                            if replay.t >= replay.ts[-1]:
                                replay.t = 0.
                            replay.running = not replay.running
                        elif key == pg.K_m:
                            replay.seek_mark()
                        elif key == pg.K_n:
                            replay.next_clip()
                        elif key == pg.K_HOME:
                            replay.t, replay.running = 0., True
                        elif key in (pg.K_LEFT, pg.K_RIGHT):
                            replay.t += 1 if key==pg.K_RIGHT else -1
                        continue
                    if key == pg.K_r:
                        toggle = True
                    if key == pg.K_m:
                        mark = True
                    if key in (pg.K_1, pg.K_2, pg.K_3):
                        tr.mode = ("free","solo","share")[key-pg.K_1]
                        reset = True
                    if key == pg.K_TAB:
                        tr.case = tuple(CASES)[(tuple(CASES).index(tr.case)+1) % 3]
                        reset = True
                    reset |= key == pg.K_BACKSPACE
                if replay:
                    if replay.running:
                        replay.t += dt
                    replay.show(tr)
                else:
                    if reset:
                        tr.reset()
                        tr.mapping.wait_release = bool(sdk)
                    if sdk:
                        raw = sdk.read()
                        stamp = int(stamp_getter()) if stamp_getter else None
                        a, x = raw["right"]["A"], raw["left"]["X"]
                        mark |= a and not was_a and focused
                        toggle |= x and not was_x and focused
                        was_a, was_x = a, x
                    else:
                        stamp = None
                        raw = keyboard(tr.raw, pg.key.get_pressed(), dt, tr.mode=="free") if focused else tr.raw
                        if not focused:
                            tr.raw = sample()
                    tr.advance(raw, now, stamp, focused)
                    if not sdk and focused and tr.mapping.wait_release:
                        tr.mapping.wait_release = False
                    if toggle:
                        if rec.file:
                            rec.stop()
                        else:
                            rec.start(now, source, tr.sim.s.hash)
                    if rec.file:
                        rec.append(tr, now, raw, source, stamp, mark)
                paint(canvas, renderer, tr, source, rec, replay, tr.front != flip_replay,
                      now, bool(sdk and not stamp_getter))
                pg.transform.scale(canvas, screen.get_size(), screen)
                pg.display.flip()
    finally:
        rec.stop()
        if sdk:
            sdk.close()
        font.cache_clear()
        pg.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--quest", action="store_true", help="Read only the XRoboToolkit controllers")
    inputs.add_argument("--replay", metavar="FILE", help="Read one local .jsonl or 'latest'")
    inputs.add_argument("--preview", metavar="PNG", help="Render a single keyboard UI frame and exit")
    args = parser.parse_args()
    if args.preview:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
