"""Test desktop or simulated WebXR on a short-lived loopback port. No headset or ADB."""
import argparse
import json
import math
import shutil
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

from .cell import task, yaw
from .demo import script as script_for_test
from .usb_xr import clock, DIR, Handler, ThreadingHTTPServer, Monitor, Session, prepare, tick


XR_CASES={"xr-press": ("press", "direct"), "xr-long": ("long", "B"), "xr-shelf": ("shelf","C"), "xr-plain": ("plain", "direct"),
          "xr-squeeze": ("squeeze", "direct")}


class Smoke(Handler):
    def handle(self):
        try:
            return super().handle()
        except (ConnectionResetError,ConnectionAbortedError,BrokenPipeError):
            # Chrome exits as soon as its screenshot is captured.
            if not self.server.result and getattr(self,"path",None)!="/sensors":
                raise

    def do_POST(self):
        if self.server.mode == "xr-wrist" and self.path in ("/wrist-up", "/wrist-down"):
            size = int(self.headers["Content-Length"])
            if not 25000 < size < 5_500_000:
                return self.send_error(400)
            raw = self.rfile.read(size)
            if raw[:8] != bytes.fromhex("89504e470d0a1a0a"):
                return self.send_error(400)
            (DIR / "ui_results" / ("xr-" + self.path[1:] + ".png")).write_bytes(raw)
            return self.send_bytes(b"ok")
        if self.path == "/segment":
            self.server.segment = self.rfile.read(int(self.headers["Content-Length"])).decode()
            return self.send_bytes(b"ok")
        if self.path == "/result":
            self.server.result = self.rfile.read(int(self.headers["Content-Length"])).decode()
            return self.send_bytes(b"ok")
        super().do_POST()

    def do_GET(self):
        if self.path == "/test":
            mode=self.server.mode
            page = "quest_usb.html" if mode.startswith("xr") or mode=="page" else "desktop.html"
            script=(DIR / "ui_check.js").read_text(encoding="utf8")
            setup="window.testMode="+repr(mode)+";"
            if mode in ("carry","press-keys","wrist"):
                # This one synthetic keyboard test has a nominal work order.
                # Only deltas and direction are supplied, no measured payload.
                c=task("fixed" if mode=="carry" else "press")
                plan=dict(push=c.approach,move=(c.end-c.start).tolist(),lift=c.rise,yaw=c.angle)
                setup+="window.testSteps="+json.dumps(plan)+";"
            if mode in XR_CASES or mode=="xr-wrist":
                name,method=XR_CASES["xr-press" if mode=="xr-wrist" else mode]
                inputs=list(script_for_test(task(name),method))
                setup+="window.testSteps="+json.dumps(dict(mode=name,method=method,inputs=inputs))+";"
            inject='<script>'+setup+script+'</script><img src="/wait" hidden>'
            html=(DIR/page).read_text(encoding="utf8")
            return self.send_bytes(html.replace("</body>",inject+"</body>").encode(),
                                   "text/html; charset=utf-8")
        if self.path == "/wait":
            self.server.event.wait(timeout=70)
            return self.send_bytes(b"ok")
        super().do_GET()


def verify_transfer(trace, folder, mode):
    name,method=XR_CASES.get(mode, ("press" if mode=="press-keys" else "fixed","direct"))
    desktop=mode in ("carry","press-keys")
    tag="keyboard" if mode=="carry" else mode
    c=task(name)
    start,end=trace[0]["audit"],trace[-1]["audit"]
    margin=math.dist(c.end,end["p"])
    supported=[x for x in trace if x["segment"]=="transfer"
               and x["audit"]["height_m"]>(.001 if name=="shelf" else .025)
               and x["audit"]["support_n"]<.1 and min(x["audit"]["normal_n"])>1.]
    angle=lambda r:math.degrees(math.atan2(r[1][0],r[0][0]))
    peak_yaw=max(abs(angle(x["audit"]["R"])) for x in trace)
    end_yaw=angle(end["R"])
    withdraw=min(math.dist(x,y) for x,y in zip(trace[-1]["tcp"], c.end+c.offset@yaw(c.angle).T))
    coupled=bool(supported) and all(x["feedback"]["coupled"] for x in supported)
    airborne=[x for x in trace if x["segment"] in ("draw","transfer","square","insert")]
    clear=bool(airborne) and all(
        x["audit"]["support_n"]<.1 and x["audit"]["height_m"]>.001
        and min(x["audit"]["normal_n"])>1. and x["gripped"]
        for x in airborne)
    lateral=[x for x in trace if x["segment"] in ("transfer","square")]
    # Include the moving rear corners, not just the centre of the object.
    shelf_margin=None
    if name=="shelf" and lateral:
        rack=next(b for b in c.fixtures if b["name"]=="rack_divider")
        shelf_margin=rack["center"][0]-rack["size"][0]*.5-max(x["audit"]["rear_m"] for x in lateral)
    fixed_gap=all(all(abs(g-80.)<.1 for g in x["gap_mm"]) for x in trace)
    success=((name!="press" or fixed_gap) and max(start["normal_n"])<.1 and bool(supported) and clear and
             end["stable"] and max(end["normal_n"])<.1 and
             not end["unexpected"] and margin<.01 and abs(end_yaw-c.angle)<3. and
             (coupled or method not in ["B","C"]) and withdraw>.035 and
             (name!="shelf" or peak_yaw>5. and shelf_margin is not None and shelf_margin>.002))
    report=dict(scope="Headless Chrome, synthetic "+("key events" if desktop else "WebXR controllers")+
                      ". Loopback only; no XR device or robot.",
                mode=name, method=method, gaps_fixed_80mm=fixed_gap, coupled_during_transfer=coupled, max_abs_yaw_deg=peak_yaw,
                final_yaw_deg=end_yaw, tcp_retreat_min_m=withdraw, all_transfer_samples_raised=clear,
                min_lateral_clearance_to_divider_m=shelf_margin,
                transport_samples=len(airborne), transport_min_height_m=min((x["audit"]["height_m"] for x in airborne),default=None),
                timing="Wall-clock event timing varies by machine. Full payload audit is server-side only.",
                success=success, start_m=start["p"], end_m=end["p"], end_error_m=margin,
                raised_transfer_samples=len(supported), max_height_m=max(x["audit"]["height_m"] for x in trace),
                final_deck_support_n=end["support_n"], final_finger_n=end["normal_n"],
                final_stable=end["stable"], unexpected=end["unexpected"])
    print(report)
    (folder/(tag+".json")).write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    with (folder/(tag+".jsonl")).open("w",encoding="utf8") as f:
        for row in trace:
            f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    from .ui_trace import build
    build()
    assert success,report


def check(browser,mode):
    with TemporaryDirectory() as logs:
        smoke(browser,mode,logs)


def smoke(browser,mode,logs,out=None):
    m, session = Monitor(logs), Session(logs,feedback=mode!="wrist-off")
    prepare(m, session)
    try:
        with ThreadingHTTPServer(("127.0.0.1", 0), Smoke) as server, TemporaryDirectory() as tmp:
            server.monitor, server.event = m, threading.Event()
            server.mode, server.result = mode, None
            server.segment, trace = "start", []
            threading.Thread(target=server.serve_forever, daemon=True).start()
            dest = (out or DIR / "ui_results") / (mode+".png")
            dest.parent.mkdir(exist_ok=True,parents=True)
            size = "1296,1018" if mode.startswith("xr") else ("1400,1220" if mode=="page" else "1480,1190")
            cmd = [browser, "--headless", "--no-first-run", "--no-default-browser-check",
                   "--window-size=" + size, "--user-data-dir=" + tmp,
                   "--disable-background-networking", "--screenshot=" + str(dest),
                   f"http://127.0.0.1:{server.server_port}/test"]
            with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
                until = time.monotonic() + 80
                try:
                    while proc.poll() is None:
                        tick(m, session, clock())
                        if (mode in ("carry","press-keys") or mode in XR_CASES) and m.packet and (not trace or trace[-1]["packet"]!=session.num):
                            p=json.loads(m.pose)
                            trace.append(dict(packet=session.num,state=p["shelf"]["state"],t_s=float(session.tr.world.d.time),
                                              segment=server.segment,tcp=p["actual"],gap_mm=p["gaps"],
                                              gripped=p["gripped"],feedback=p.get("feedback"),
                                              audit=session.tr.world.audit()))
                        if server.result:
                            server.event.set()
                        if time.monotonic() >= until:
                            raise TimeoutError("Browser smoke test")
                        time.sleep(.002)
                finally:
                    if proc.poll() is None:
                        proc.kill()
            server.shutdown()
            print(mode,server.result,m.info,m.packet,"packets")
            if not server.result or not server.result.startswith("ok") or proc.returncode:
                raise RuntimeError(str(m.stats))
            assert dest.stat().st_size > 25000
            if mode in ("carry","press-keys") or mode in XR_CASES:
                verify_transfer(trace,dest.parent,mode)
    finally:
        m.sensors.close()
        session.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", default=shutil.which("chromium") or
                        r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    parser.add_argument("mode",nargs="?",default="desktop",
                        choices=["desktop","xr","page","carry","long","shelf","plain","press","press-keys","wrist","wrist-off","xr-wrist","spread",*XR_CASES])
    check(**vars(parser.parse_args()))
