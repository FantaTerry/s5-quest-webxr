"""USB loopback WebXR bridge for an unloaded MuJoCo pilot. Never connects to a robot."""
import argparse
import io
import json
import math
import os
from pathlib import Path
import threading
import time
import gzip
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .pilot import Trial, paint, pg, mj, SIZE, BG, AQUA, WHITE, text, font, SIDES, MODES, CASES, AXIAL, LOGS
from .flight import EventLog,MAX_SECONDS
from .eye_clip import EyeClip, MAX_FRAME, IDLE_TIMEOUT
from .exercises import RULES

DIR = Path(__file__).resolve().parent
PORT = 8717


def parse_hand(data):
    if not isinstance(data, dict):
        return {}
    p = data.get("pose")
    g = data.get("grip", 0.)
    if not isinstance(p, list) or len(p) != 7 or not all(type(x) in (float, int) and
            math.isfinite(x) and abs(x)<100 for x in p+[g]):
        return {}
    if not .95 < sum(x*x for x in p[3:]) < 1.05 or not 0 <= g <= 1:
        return {}
    trigger=data.get("trigger",0.)
    if type(trigger) not in (int,float) or not 0<=trigger<=1:
        return {}
    return dict(pose=p, grip=g, trigger=trigger, regrip=data.get("regrip") is True,
                first=data.get("first") is True, second=data.get("second") is True)


class Monitor:
    def __init__(self,folder=LOGS):
        self.video=EyeClip(folder)
        self.sensors=None
        self.view="model"
        self.tilt=53
        self.feed=None
        self.camera_wait=False
        self.capture=False
        self.choose=None
        self.picture = b""
        self.stats = {}
        self.info = "waiting"
        self.last = None
        self.packet = 0
        self.opened = 0
        self.pose = b"{}"
        self.mesh = None
        self.mini = None
        self.end = False
        self.start_mode = "free"
        self.independent = False
        self.delay = 0.
        self.last_screen = 0.
        self.ready = threading.Condition()
        self.done = 0
        self.client = None
        self.seq = -1
        self.retired = []

    def receive(self, payload):
        uid, seq = payload.get("id"), payload.get("seq")
        if uid is not None:
            if type(uid)!=int or uid in self.retired:
                return False
            if uid!=self.client:
                if payload.get("exit") is True or (seq is not None and seq!=1 and self.client is not None):
                    return False
                if self.client is not None:
                    self.retired=(self.retired+[self.client])[-32:]
                self.client,self.seq=uid,-1
                self.independent = payload.get("independent") is True
            if self.end and self.seq>=0:
                return False
            if seq is not None:
                if type(seq)!=int or seq<=self.seq:
                    return False
                self.seq=seq
        raw = {k:parse_hand(payload.get(k)) for k in SIDES}
        raw["left"]["X"] = raw["left"].get("first", False)
        raw["right"]["A"] = raw["right"].get("first", False)
        self.end = payload.get("exit") is True
        if not self.end:
            display=payload.get("view")
            self.view=display if display in ("fusion","cameras","model","flat") else "model"
            self.tilt=18 if payload.get("tilt")==18 else 53
            age=payload.get("feed")
            self.feed=age if type(age)==int and 0<=age<60000 else None
        self.camera_wait=payload.get("waitCamera") is True and not self.end
        self.capture=uid is not None and payload.get("video") is True and not self.end
        selection=payload.get("choose")
        self.choose=selection if isinstance(selection,str) and selection in MODES else None
        mode=payload.get("mode")
        self.start_mode=mode if isinstance(mode,str) and mode in MODES else "free"
        if self.end:
            raw={k:{} for k in SIDES}
        rtt=payload.get("ms",0)
        self.delay=round(rtt,1) if type(rtt) in (int,float) and 0<=rtt<10000 else 0.
        self.packet += 1
        self.last = (time.monotonic(), raw, self.packet, payload.get("record") is True, payload.get("id"))
        return True


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send_bytes(self, content, typ="text/plain", code=200):
        self.send_response(code)
        self.send_header("Content-Type", typ)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def valid_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}",f"localhost:{port}")

    def do_GET(self):
        if not self.valid_host():
            return self.send_error(403)
        m = self.server.monitor
        path = self.path.partition("?")[0]
        if path == "/":
            m.opened += 1
            self.send_bytes((DIR/"quest_usb.html").read_bytes(), "text/html; charset=utf-8")
        elif path in ("/xr_view.js", "/xr_arms.js", "/xr_panel.js", "/xr_input.js","/xr_capture.js","/xr_vision.js"):
            self.send_bytes((DIR/path[1:]).read_bytes(), "text/javascript; charset=utf-8")
        elif path in ("/arms.bin","/mini.bin") and m.mesh and m.mini:
            mesh=m.mesh if path=="/arms.bin" else m.mini
            self.send_response(200)
            self.send_header("Content-Type","application/octet-stream")
            self.send_header("Content-Encoding","gzip")
            self.send_header("Content-Length", str(len(mesh)))
            self.send_header("Cache-Control","private,max-age=3600")
            self.end_headers()
            self.wfile.write(mesh)
        elif path == "/pose":
            self.send_bytes(m.pose, "application/json")
        elif path == "/sensors":
            packet=m.sensors.latest() if m.sensors is not None else b""
            self.send_bytes(packet,"application/octet-stream",200 if packet else 204)
        elif path == "/frame.jpg":
            m.last_screen=time.monotonic()
            self.send_bytes(m.picture, "image/jpeg")
        elif path == "/status":
            self.send_bytes(json.dumps(dict(m.stats, browser=m.info, opened=m.opened,
                packets=m.packet,version="pilot-5",video=m.video.stage,film_frames=m.video.count,
                film=m.video.summary(m.client),view=m.view,tilt=m.tilt,feed_age_ms=m.feed,
                camera_wait=m.camera_wait,camera_error=bool(m.sensors and m.sensors.error),
                roundtrip_ms=m.delay)).encode(), "application/json")
        else:
            self.send_error(404)

    def do_POST(self):
        m = self.server.monitor
        if not self.valid_host() or self.headers.get("Origin") != "http://"+self.headers["Host"]:
            return self.send_error(403)
        if self.path in ("/eye","/eye/end"):
            try:
                uid=int(self.headers["X-Session"])
                length=int(self.headers.get("Content-Length",0))
                if not m.capture or m.client!=uid:
                    return self.send_error(403)
                if self.path=="/eye/end" and length==0:
                    m.video.finish(uid,client_stats=self.headers.get("X-Eye-Stats"))
                    return self.send_bytes(json.dumps(m.video.summary(uid)).encode(),"application/json")
                if not 0<length<=MAX_FRAME or self.headers.get_content_type()!="image/jpeg":
                    return self.send_error(400)
                result=m.video.frame(uid,int(self.headers["X-Millis"]),self.rfile.read(length))
                return self.send_bytes(result.encode())
            except Exception as exc:
                print("Clip:",type(exc).__name__,flush=True)
                return self.send_error(400)
        if self.path not in ("/input","/state") or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            length = int(self.headers.get("Content-Length","0"))
            if not 0 < length <= 4096:
                return self.send_error(413)
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload,dict):
                return self.send_error(400)
            if self.path == "/state":
                m.info = str(payload.get("event",""))[:140]
            else:
                accepted=m.receive(payload)
                if payload.get("spatial") is True:
                    index = m.packet
                    with m.ready:
                        if accepted:
                            m.ready.wait_for(lambda: m.done >= index, timeout=.04)
                    return self.send_bytes(m.pose,"application/json")
        except (ValueError, OverflowError, RecursionError):
            return self.send_error(400)
        self.send_bytes(b"ok")


class Session:
    def __init__(self,folder=LOGS):
        self.tr = Trial()
        self.guide=None
        self.first_packet=0
        self.stream_key=None
        self.rec = EventLog(folder)
        self.old = [False]*4
        self.uid = None
        self.num = 0
        self.engaged = False
        self.moves = [0,0]
        self.releases = 0
        self.allow=False
        self.control=[{},{}]
        self.error=False

    def _disable_log(self,exc):
        self.error=True
        print("Local capture stopped:",exc,flush=True)
        try:
            if self.rec.file:
                self.rec.file.close()
        except OSError:
            pass
        self.rec.file=None

    def stop(self):
        if not self.error:
            try:
                self.rec.stop()
            except OSError as exc:
                self._disable_log(exc)

    def publish(self, m):
        tr = self.tr
        sensors=m.view in ("fusion","cameras")
        key=(self.uid,tr.reset_id,m.view,m.tilt)
        if key!=self.stream_key:
            self.stream_key=key
            self.first_packet=self.num
        if m.sensors is not None and (sensors or self.num==0):
            m.sensors.submit(tr.sim.q,tr.sim.gaps,tr.task,self.num,tilt=m.tilt,cloud=m.view!="cameras")
        d = tr.sim.s.d
        matrices = np.tile(np.eye(4), (32,1,1))
        matrices[:, :3, :3] = d.xmat[44:76].reshape(32,3,3)
        matrices[:, :3, 3] = d.xpos[44:76]
        target = None
        if tr.goal is not None:
            target = tr.goal[0].copy()
            if tr.mode in AXIAL:
                target[:,[0,2]] = tr.sim.p[:,[0,2]]
            if tr.box:
                target=tr.box.command
            target=target.round(5).tolist() if target is not None else None
        delta=None
        if target is not None:
            delta=np.linalg.norm(np.array(target)-tr.sim.p,axis=1)
        angular=None
        if tr.goal is not None and tr.mode in ("free","targets","turn"):
            angular=np.degrees(np.arccos(np.clip((np.sum(tr.goal[1]*tr.sim.r,axis=(1,2))-1)/2,-1.,1.)))
        # In the two observed views never send an object's pose, contact state
        # or alignment hint to the display. The scorer can announce completion.
        info=tr.status
        if sensors and self.engaged and tr.task:
            info="练习完成" if tr.task.get("done") else RULES[tr.mode]
        desired=None
        if tr.goal is not None and m.view in ("fusion","model"):
            intent=tr.raw_goal if tr.raw_goal is not None else tr.goal
            desired=dict(p=intent[0].round(5).tolist(),r=intent[1].round(5).tolist(),
                         gaps=tr.sim.wanted.round(1).tolist())
        if sensors and tr.box:
            target=desired["p"] if desired else None
            delta=np.linalg.norm(np.array(target)-tr.sim.p,axis=1) if target is not None else None
        guide=None
        if desired and tr.guide:
            # Only the probed result is needed. In particular, do not send
            # the automatic centring command to the observed views.
            guide={k:v for k,v in tr.guide.items() if k not in ("target","targetR")}
        m.pose=json.dumps(dict(session=self.uid,modeId=tr.mode,rule=RULES[tr.mode],diagnostic=tr.diagnostic,
            packet=self.num,minCamera=self.first_packet,view=m.view,tilt=m.tilt,
            desired=desired,guide=guide,
            lag=None if delta is None else np.rint(delta*1000).tolist(),
            twist=None if angular is None else np.rint(angular).tolist(),
            bodies=matrices.transpose(0,2,1).round(6).ravel().tolist(),
            target=target, actual=tr.sim.p.round(5).tolist(), info=info,
            mode=MODES[tr.mode], case=CASES[tr.case],gripped=self.engaged,
            independent=tr.mapping.independent,activeHands=tr.mapping.active,
            gaps=tr.sim.gaps.round(1).tolist(), control=self.control, task=None if sensors else tr.task,
            flags=tr.flags,limited=self.rec._limited,saveError=self.error,allowed=self.allow,
            blocks=self.rec.blocks,lastBlock=self.rec.summary,
            record=self.rec.active,marks=self.rec.marks),ensure_ascii=False,
            separators=(",",":")).encode()
        with m.ready:
            m.done=self.num
            m.ready.notify_all()

    def update(self, m, now):
        if not m.last:
            self.tr.status = "请在头显中进入仿真"
            return
        received, raw, num, allow, uid = m.last
        fresh = now-received < .25
        if fresh and num == self.num:
            return
        self.num = num
        tr = self.tr
        if uid != self.uid:
            self.stop()
            self.rec = EventLog(self.rec.folder)
            self.error=False
            self.engaged=False
            self.moves=[0,0]
            self.releases=0
            self.uid = uid
            self.old = [False]*4
            tr.mode,tr.case=m.start_mode,"center"
            tr.independent_requested=m.independent
            tr.reset()
            tr.mapping.wait_release=True
        self.allow = allow
        self.control=[dict(tracked=bool(fresh and "pose" in raw[k]),
                      grip=raw[k].get("grip",0.) if fresh else 0.,
                      trigger=raw[k].get("trigger",0.) if fresh else 0.,
                      one=raw[k].get("first",False),two=raw[k].get("second",False)) for k in SIDES]
        good = fresh and all("pose" in raw[k] for k in SIDES)
        buttons = [raw[k].get(b,False) and good for k in SIDES for b in ("first","second")]
        x,y,a,b = [k and not o for k,o in zip(buttons,self.old)]
        self.old = buttons
        released=good and all(raw[k]["grip"]<.4 for k in SIDES)
        y,b=bool(released and m.choose and m.choose!=tr.mode),b and released
        if y:
            tr.mode=m.choose
            tr.case="center"
        if b and tr.mode in AXIAL:
            tr.case = tuple(CASES)[(tuple(CASES).index(tr.case)+1)%3]
        if y or b:
            tr.reset()
            tr.mapping.wait_release = True
        before = tr.sim.p.copy()
        if m.end:
            tr.mapping.suspend()
            tr.goal=None
            tr.diagnostic={}
            tr.flags=[]
            tr.status="试操已结束"
        else:
            tr.advance(raw if fresh else {"left":{}, "right":{}}, now, num,focused=not m.camera_wait)
            if m.camera_wait and good:
                tr.status="等待模拟相机 · 暂停跟随"
        if not fresh:
            tr.status = "输入中断 · 已停住"
        active = tr.goal is not None
        tr.view=m.view
        tr.view_tilt=m.tilt
        tr.feed_age=m.feed
        tr.guide=None
        if active and m.view in ("model","fusion") and self.guide is not None:
            tr.guide=self.guide.sample(tr,now)
        self.releases += int(good and self.engaged and not active and not (y or b))
        self.engaged = active
        if active:
            for i in range(2):
                self.moves[i] += int(sum((before[i]-tr.sim.p[i])**2) > .0001**2)
        if not self.error:
            try:
                if not m.end:
                    self.rec.update(tr,raw if fresh else {},now,allow,a)
                if m.end:
                    self.rec.stop()
            except OSError as exc:
                self._disable_log(exc)
        m.stats = dict(fresh=fresh and not m.end,both=good,gripped=active,steps=self.moves.copy(),
                       independent=tr.mapping.independent,activeHands=tr.mapping.active,
                       releases=self.releases,mode=tr.mode,case=tr.case,status=tr.status,
                       gaps=tr.sim.gaps.round(1).tolist(),blocks=self.rec.blocks,
                       recording=self.rec.active,markers=self.rec.marks)

    def render(self, m, ren, canvas, now):
        paint(canvas,ren,self.tr,"quest",self.rec,front=True,now=now)
        canvas.fill(BG,(0,550,SIZE[0],134))
        clutch = "独立侧握 · 松哪侧停哪侧" if self.tr.mapping.independent else "双握操作 · 松一侧两臂停"
        text(canvas,25,564,clutch+"  ·  扳机合爪  ·  双松后 Y 选任务  /  B 复位  /  长按 B 退出",19,WHITE,True)
        allow = m.last and m.last[3]
        text(canvas,25,606,f"事件记录   ·   已识别 {self.rec.blocks} 段受限   /   A 标记" if allow else "本机模拟    ·    选择模式后开始",17,AQUA)
        text(canvas,25,644,self.tr.diagnostic.get("hint") or (self.tr.task or {}).get("hint") or RULES[self.tr.mode],16,WHITE)
        out=io.BytesIO()
        pg.image.save(canvas,out,"screen.jpg")
        m.picture=out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=PORT)
    parser.add_argument("--minutes",type=int,default=180)
    args = parser.parse_args()
    os.environ["SDL_VIDEODRIVER"]="dummy"
    pg.display.init()
    pg.font.init()
    canvas = pg.Surface(SIZE)
    m, session = Monitor(), Session()
    from .quest_mesh import mesh_bytes
    from .mini_mesh import mini_bytes
    from .camera_stream import CameraStream
    from .guidance import Guidance
    try:
        import cv2
        from PIL import Image
    except ImportError:
        pass
    m.mini=gzip.compress(mini_bytes(session.tr.sim.s.m,session.tr.sim.s.d),compresslevel=2)
    m.mesh=gzip.compress(mesh_bytes(session.tr.sim.s.m),compresslevel=2)
    session.guide=Guidance()
    m.sensors=CameraStream()
    session.publish(m)
    started = time.monotonic()
    try:
        with mj.Renderer(session.tr.sim.s.m,height=484,width=734) as ren, \
                ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
            server.monitor=m
            session.render(m,ren,canvas,started)
            threading.Thread(target=server.serve_forever,daemon=True).start()
            print(f"MuJoCo only | http://127.0.0.1:{args.port}/ | Ctrl+C to stop",flush=True)
            last_pic=started
            last_num=0
            while time.monotonic()-started < args.minutes*60:
                now=time.monotonic()
                if m.video.stage=="recording" and now-m.video.last>IDLE_TIMEOUT:
                    m.video.finish(timeout=IDLE_TIMEOUT)
                overdue=session.rec.active and now-session.rec.start_time>=MAX_SECONDS
                if session.num!=m.packet or (m.stats.get("fresh") and now-m.last[0]>=.25) or overdue:
                    session.update(m,now)
                    session.publish(m)
                if now-m.last_screen<.45 and ((now-last_pic>=1/36 and last_num!=m.packet) or now-last_pic>=.35):
                    last_pic=now
                    last_num=m.packet
                    session.render(m,ren,canvas,now)
                time.sleep(.0015)
            server.shutdown()
    finally:
        m.sensors.close()
        m.video.finish()
        session.stop()
        font.cache_clear()
        pg.quit()


if __name__=="__main__":
    main()
