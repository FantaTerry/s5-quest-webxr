"""Loopback WebXR service. No robot or robot SDK connection."""
import argparse
import gzip
import json
from pathlib import Path
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np

from quest_s5_lab import usb_xr as pilot
from quest_s5_shelf import usb_xr as shelf
from quest_s5_lab.mini_mesh import mini_bytes
from quest_s5_lab.quest_mesh import mesh_bytes

from quest_s5_shelf.camera_stream import CameraStream
from .trial import Trial
from .cell import yaw

DIR = Path(__file__).resolve().parent
LOGS = DIR / "logs"
PORT = 8727
VERSION = "carry-1"
_OFFSET = time.monotonic()-time.perf_counter()


def clock():
    # Keep 05 watchdog epoch, avoid 15.6 ms Windows GetTickCount64 quantization.
    return _OFFSET+time.perf_counter()
VIEWS = {"fusion", "cameras", "model"}


MODES={"press":"固定开度夹抱","spread":"同箱张爪对照","fixed":"凸缘工位","long":"长件转运","shelf":"货架换格","plain":"普通薄板","squeeze":"张爪侧抱"}


class Monitor(shelf.Monitor):
    def __init__(self,folder=LOGS):
        super().__init__(folder)
        self.start_mode="press"
        self.method="direct"
        self.variant=0

    def receive(self,payload):
        with self.ready:
            new=payload.get("id")!=self.client
            mode=payload.get("mode","press")
            method=payload.get("method","direct")
            variant=payload.get("variant",0)
            if (not isinstance(mode,str) or mode not in MODES or
                    method not in ("direct","A","B","C") or variant not in (0,1)):
                return False
            if not super().receive(payload):
                return False
            self.last=(clock(),*self.last[1:])
            if new:
                self.method,self.variant=method,int(variant)
            self.start_mode=mode
            pick=payload.get("choose")
            self.choose=pick if isinstance(pick,str) and pick in MODES else None
            return True


class Handler(pilot.Handler):
    def do_GET(self):
        if not self.valid_host():
            return self.send_error(403)
        m = self.server.monitor
        path = self.path.partition("?")[0]
        if path == "/":
            m.opened += 1
            return self.send_bytes((DIR / "quest_usb.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/desktop.html":
            return self.send_bytes((DIR / "desktop.html").read_bytes(), "text/html; charset=utf-8")
        if path in ("/xr_arms.js", "/xr_panel.js", "/xr_input.js", "/xr_vision.js", "/desktop.js"):
            return self.send_bytes((DIR / path[1:]).read_bytes(), "text/javascript; charset=utf-8")
        if path == "/status":
            state = dict(m.stats, version=VERSION, opened=m.opened, packets=m.packet,
                         pad_sensing=m.pad_sensing,
                         view=m.view, tilt=m.tilt, camera_wait=m.camera_wait,
                         camera_error=bool(m.sensors and m.sensors.error), feed_age_ms=m.feed,
                         roundtrip_ms=m.delay, video=m.video.stage)
            return self.send_bytes(json.dumps(state).encode(), "application/json")
        super().do_GET()


class Session(shelf.Session):
    def __init__(self,folder=LOGS,feedback=True):
        pilot.Session.__init__(self,folder)
        self.tr=Trial("press",feedback=feedback)
        self.received_at=None
        self.suppress_mark=True

    def update(self,m,now):
        if m.client!=self.uid:
            self.tr.method,self.tr.variant=m.method,m.variant
        super().update(m,now)
        if m.last:
            m.stats.update(method=self.tr.method,variant=self.tr.variant)
            if self.tr.coupled and not all(self.tr.mapping.active):
                m.stats["activeHands"]=[False,False]

    def publish(self, m):
        tr = self.tr
        if tr.world is None:
            return super().publish(m)
        # Only renderer and explicitly selected developer view see ground truth.
        key = (self.uid, tr.reset_id, m.view, m.tilt)
        if key != self.stream_key:
            self.stream_key, self.first_packet = key, self.num
        model = m.view == "model"
        sim, d = tr.sim, tr.sim.s.d
        if not model and m.sensors is not None:
            m.sensors.submit(sim.q, sim.gaps, tr.environment(), self.num,
                             tilt=m.tilt, cloud=m.view == "fusion")
        bodies = np.tile(np.eye(4), (32, 1, 1))
        bodies[:, :3, :3] = d.xmat[44:76].reshape(32, 3, 3)
        bodies[:, :3, 3] = d.xpos[44:76]
        desired = lag = twist = None
        if tr.goal is not None:
            p, r = tr.goal
            lag = np.rint(np.linalg.norm(p - sim.p, axis=1) * 1000).tolist()
            angle = np.arccos(np.clip((np.sum(r * sim.r, axis=(1, 2)) - 1) * .5, -1., 1.))
            twist = np.rint(np.degrees(angle)).tolist()
            if m.view != "cameras":
                desired = dict(p=p.round(5).tolist(), r=r.round(5).tolist(),
                               gaps=sim.wanted.round(1).tolist())
        rec = self.rec
        obs=tr.observe()
        mask=tr.mapping.active if not tr.coupled or all(tr.mapping.active) else [False,False]
        feedback=dict(forceN=obs["force_n"],touch=obs["touch"],coupled=tr.coupled,
                      upN=tr.world.upward_reading(tr.feedback_enabled))
        # Registered, fixed teach points only. These never move with the workpiece.
        c=tr.cell
        for name,point,angle in (("A",c.start,0.),("B",c.end,c.angle)):
            diff=point+c.offset@yaw(angle).T-sim.p
            feedback["to"+name+"mm"]=np.round(1000.*diff,1).tolist()
            if c.mode in ("squeeze","press","spread"):
                from .squeeze import DOWN
                relative=sim.r@DOWN.transpose(0,2,1)
                delta=angle-np.degrees(np.arctan2(relative[:,1,0],relative[:,0,0]))
            else:
                delta=angle-np.degrees(np.arctan2(sim.r[:,1,2],sim.r[:,0,2]))
            feedback["yawTo"+name+"deg"]=np.round((delta+180)%360-180,1).tolist()
        packet = dict(session=self.uid, modeId=tr.mode, mode=MODES[tr.mode], rule="移动至绿色区域",
                      feedback=feedback,method=tr.method,variant=tr.variant,
                      info=tr.status, diagnostic=tr.diagnostic, packet=self.num,
                      minCamera=self.first_packet, view=m.view, tilt=m.tilt,
                      desired=desired, guide=None, lag=lag, twist=twist,
                      bodies=bodies.transpose(0, 2, 1).round(6).ravel().tolist(),
                      actual=sim.p.round(5).tolist(), gripped=self.engaged,
                      independent=tr.mapping.independent, activeHands=mask,
                      gaps=sim.gaps.round(1).tolist(), control=self.control,
                      task=tr.environment() if model else None, shelf=tr.shelf,
                      flags=tr.flags, limited=rec._limited, saveError=self.error,
                      allowed=self.allow, blocks=rec.blocks, record=rec.active, marks=rec.marks)
        m.pose = json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        with m.ready:
            m.done = self.num
            m.ready.notify_all()

    
def prepare(m, session):
    m.pad_sensing = session.tr.feedback_enabled
    s = session.tr.sim.s
    m.mini = gzip.compress(mini_bytes(s.m, s.d), compresslevel=2)
    m.mesh = gzip.compress(mesh_bytes(s.m), compresslevel=2)
    session.guide = None
    m.sensors = CameraStream()
    session.poster(m)
    session.publish(m)


tick = shelf.tick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--minutes", type=int, default=180)
    parser.add_argument("--no-pad-sensing",action="store_true")
    args = parser.parse_args()
    m, session = Monitor(), Session(feedback=not args.no_pad_sensing)
    prepare(m, session)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.monitor = m
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(f"仅仿真 | http://127.0.0.1:{server.server_port}/ | Ctrl+C 停止", flush=True)
            deadline = time.monotonic() + 60 * args.minutes
            while time.monotonic() < deadline:
                tick(m, session, clock())
                time.sleep(.002)
            server.shutdown()
    finally:
        m.sensors.close()
        m.video.finish()
        session.stop()


if __name__ == "__main__":
    main()
