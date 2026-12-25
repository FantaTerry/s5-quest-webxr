"""Loopback WebXR service. No robot or robot SDK connection."""
import argparse
import gzip
import json
from pathlib import Path
import threading
import time
from http.server import ThreadingHTTPServer

import cv2
import numpy as np

from quest_s5_lab import usb_xr as pilot
from quest_s5_lab.flight import MAX_SECONDS
from quest_s5_lab.guidance import Guidance
from quest_s5_lab.mini_mesh import mini_bytes
from quest_s5_lab.quest_mesh import mesh_bytes

from .camera_stream import CameraStream, _Sensors, _Snapshot
from .trial import Trial

DIR = Path(__file__).resolve().parent
LOGS = DIR / "logs"
PORT = 8726
VERSION = "shelf-1"
VIEWS = {"fusion", "cameras", "model"}


class Monitor(pilot.Monitor):
    def __init__(self, folder=LOGS):
        super().__init__(folder)
        self.view = "fusion"
        self.start_mode = "shelf"

    def receive(self, payload):
        with self.ready:
            view = payload.get("view", self.view)
            if not isinstance(view, str) or view not in VIEWS:
                return False
            if type(payload.get("id")) is not int or (
                    payload.get("exit") is not True and type(payload.get("seq")) is not int):
                return False
            if (self.last and not self.end and payload.get("id") != self.client and
                    time.monotonic() - self.last[0] < .25):
                return False
            previous = self.view, self.tilt
            if not super().receive(dict(payload, view=view)):
                return False
            if payload.get("mode") == "shelf":
                self.start_mode = "shelf"
            if payload.get("choose") == "shelf":
                self.choose = "shelf"
            if previous != (self.view, self.tilt) or (
                    self.view != "model" and (self.feed is None or self.feed >= 450)):
                self.camera_wait = True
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
                         view=m.view, tilt=m.tilt, camera_wait=m.camera_wait,
                         camera_error=bool(m.sensors and m.sensors.error), feed_age_ms=m.feed,
                         roundtrip_ms=m.delay, video=m.video.stage)
            return self.send_bytes(json.dumps(state).encode(), "application/json")
        super().do_GET()


class Session(pilot.Session):
    def __init__(self, folder=LOGS):
        super().__init__(folder)
        self.tr = Trial()
        self.received_at = None
        self.suppress_mark = True

    def update(self, m, now):
        if not m.last:
            return
        received = m.last[0]
        if self.received_at is not None and received - self.received_at >= .25:
            # Even if the main loop missed the watchdog tick, never bridge
            # the hand motion across the gap.
            self.tr.mapping.suspend()
        self.received_at = received
        raw = m.last[1]
        invalid = (m.camera_wait or now-received >= .25 or self.uid != m.client or
                   self.tr.mapping.wait_release or not all("pose" in raw[k] for k in pilot.SIDES))
        new_grip = any((raw[k].get("grip", 0.) > .5 and
                       (not self.tr.mapping.active[i] or raw[k].get("regrip")))
                       for i, k in enumerate(pilot.SIDES))
        if invalid:
            self.suppress_mark = True
            m.choose = None
            raw["right"]["second"] = False
        elif not raw["right"].get("first"):
            self.suppress_mark = False
        elif new_grip:
            self.suppress_mark = True
        if self.suppress_mark:
            raw["right"]["first"] = raw["right"]["A"] = False
        super().update(m, now)
        if self.tr.world is not None:
            if m.end:
                self.tr._panel("已退出", "本次试操已结束")
            elif now - received >= .25:
                self.tr._panel("输入中断", "停止跟随，恢复后双松再握")
            m.stats.update(status=self.tr.shelf["state"], shelf=self.tr.shelf)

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
        packet = dict(session=self.uid, modeId="shelf", mode="货架取放", rule="右格取，左格放",
                      info=tr.status, diagnostic=tr.diagnostic, packet=self.num,
                      minCamera=self.first_packet, view=m.view, tilt=m.tilt,
                      desired=desired, guide=None, lag=lag, twist=twist,
                      bodies=bodies.transpose(0, 2, 1).round(6).ravel().tolist(),
                      actual=sim.p.round(5).tolist(), gripped=self.engaged,
                      independent=tr.mapping.independent, activeHands=tr.mapping.active,
                      gaps=sim.gaps.round(1).tolist(), control=self.control,
                      task=tr.environment() if model else None, shelf=tr.shelf,
                      flags=tr.flags, limited=rec._limited, saveError=self.error,
                      allowed=self.allow, blocks=rec.blocks, record=rec.active, marks=rec.marks)
        m.pose = json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        with m.ready:
            m.done = self.num
            m.ready.notify_all()

    def poster(self, m):
        """Static preview of the simulated starting cameras, not a live monitor."""
        sim = self.tr.sim
        renderer = _Sensors()
        try:
            frame = _Snapshot(sim.q, sim.gaps, self.tr.environment(), 0, 53, False)
            head, left, right = [v[0] for v in renderer.capture(frame)]
            image = np.vstack((cv2.resize(head, (768, 432)), np.hstack((left, right))))
            m.picture = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))[1].tobytes()
        finally:
            renderer.close()


def prepare(m, session):
    s = session.tr.sim.s
    m.mini = gzip.compress(mini_bytes(s.m, s.d), compresslevel=2)
    m.mesh = gzip.compress(mesh_bytes(s.m), compresslevel=2)
    session.guide = Guidance()
    m.sensors = CameraStream()
    session.poster(m)
    session.publish(m)


def tick(m, session, now):
    with m.ready:
        if m.video.stage == "recording" and now - m.video.last > pilot.IDLE_TIMEOUT:
            m.video.finish(timeout=pilot.IDLE_TIMEOUT)
        overdue = session.rec.active and now - session.rec.start_time >= MAX_SECONDS
        expired = m.stats.get("fresh") and now - m.last[0] >= .25
        if session.num != m.packet or expired or overdue:
            session.update(m, now)
            session.publish(m)
        elif session.tr.world is not None and m.last and not m.end:
            # Gravity still acts without hand samples, including an outage.
            previous = session.tr.physics_at
            if previous is not None and now - previous >= .03:
                session.tr.integrate(now)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--minutes", type=int, default=180)
    args = parser.parse_args()
    m, session = Monitor(), Session()
    prepare(m, session)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.monitor = m
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(f"仅仿真 | http://127.0.0.1:{server.server_port}/ | Ctrl+C 停止", flush=True)
            deadline = time.monotonic() + 60 * args.minutes
            while time.monotonic() < deadline:
                tick(m, session, time.monotonic())
                time.sleep(.002)
            server.shutdown()
    finally:
        m.sensors.close()
        m.video.finish()
        session.stop()


if __name__ == "__main__":
    main()
