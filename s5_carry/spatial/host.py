"""Isolated loopback WebXR host: no ROS, robot SDK, outbound socket or write to a control bus."""
from __future__ import annotations
import argparse, contextlib, gzip, json, math, secrets, struct, tempfile, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from collections import OrderedDict
from urllib.parse import urlsplit,parse_qs
import numpy as np
from quest_s5_lab.quest_mesh import mesh_bytes
from .controls import Controller
from . import sensors
HERE=Path(__file__).resolve().parent
FILES={'/':'index.html','/app.js':'app.js','/view.js':'view.js','/registration.js':'registration.js',
       '/fusion.js':'fusion.js',
       '/guide.html':'guide.html','/marks.html':'marks.html','/style.css':'style.css'}
PORT=8736
OFFSET=time.monotonic()-time.perf_counter()
def clock():
    return OFFSET+time.perf_counter()

DEMO=dict(calibrationId='paper-only',points=[[.36,.110,-.465],[.36,-.110,-.465],
          [.50,.110,-.465],[.50,-.110,-.465]],labels=['左下','右下','左上','右上'])

def dump(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()

@contextlib.contextmanager
def example_source(with_cameras=False):
    """Opt-in, disposable example. No reads from or fallback to a real feed."""
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'latest.json'
        board=Path(d)/'marks.json'
        board.write_bytes(dump(dict(DEMO,calibrationId='example-only')))
        if with_cameras:
            from .field_demo import snapshot_factory
            build=snapshot_factory()
        else:build=sensors.example_snapshot
        stop=threading.Event()
        def publish():
            seq=0
            previous=-1
            tmp=path.with_suffix('.part')
            while not stop.is_set():
                seq+=1
                packet=build(seq)
                if packet['t_ns']<=previous:
                    stop.wait(.01)
                    continue
                previous=packet['t_ns']
                tmp.write_bytes(dump(packet))
                # A short-lived reader may prevent replacement on Windows.
                # Never advance the capture clock or revive an older packet.
                for _ in range(4):
                    try:
                        tmp.replace(path)
                        break
                    except PermissionError:stop.wait(.002)
                stop.wait(1/15 if with_cameras else .03)
        thread=threading.Thread(target=publish,daemon=True)
        thread.start()
        try:yield path,board
        finally:stop.set();thread.join()

def encode(packet):
    # All fields come from one capture. JPEGs are length delimited, XYZ is aligned for Float32Array.
    data=[v or b'' for v in packet['images']]
    meta=dump({k:packet[k] for k in ('i','t','complete','meta')})
    head=struct.pack('<4I',len(meta),*map(len,data))+meta+b''.join(data)
    return head+b'\0'*(-len(head)%4)+packet['cloud']+packet.get('z16',b'')

def marks(path):
    d=json.loads(Path(path).read_text('utf-8-sig'))
    pts=np.asarray(d['points'],float)
    if (not isinstance(d.get('calibrationId'),str) or not d['calibrationId'].strip()
        or d['calibrationId']=='paper-only' or pts.shape!=(4,3) or not np.isfinite(pts).all()
        or len(d.get('labels',[]))!=4 or any(not isinstance(s,str) or not 1<=len(s)<=16 for s in d['labels'])):
        raise ValueError('需提供同一工位标定编号、四点坐标与四个点名')
    return dict(calibrationId=d['calibrationId'],labels=d['labels'],points=pts.tolist())

class Station:
    def __init__(self,source=None,stations=None,replay=None):
        self.lock=threading.RLock()
        self.sim=Controller()
        self.camera=None
        self.shadow=None
        self.field=None
        self.reg=marks(stations) if stations else DEMO
        if source:
            if not stations:raise ValueError('现场模式必须指定 --marks')
            from .shadow import Shadow
            self.field=sensors.Field(Path(source))
            self.field.prepare_model()
            self.shadow=Shadow()
        self.rec=None
        self.depth=self.intent=self.replay=None
        self.references=OrderedDict()
        self.reader_lock=threading.Lock()
        if replay is not None:
            from .replay import Replay
            self.replay=Replay(replay if replay!='sample' else None)
        elif (sensors.TAKE/'source'/'sync.csv').exists():
            try:self.rec=sensors.Recording()
            except (ValueError,FileNotFoundError,ImportError,KeyError) as exc:
                print('本地实录未加载',type(exc).__name__,flush=True)
        if self.rec:
            from .depth import Depth
            self.depth=Depth(self.rec)
            self.replay=self.rec
        if self.replay:
            from .intent import Intent
            self.intent=Intent()
        self.sid=None
        self.expires=0.
        self.current='none'
        self.mesh=None
        self.generation=0
        self.closed=threading.Event()
        self.fence=0.
        self.last=None
        self.watcher=threading.Thread(target=self.watch,daemon=True)
        self.watcher.start()
    def info(self):
        return dict(version='spatial-1',recording=bool(self.rec),field=bool(self.field),
                    example=self.reg['calibrationId']=='example-only',
                    fusion=bool(self.replay),sample=bool(getattr(self.replay,'example',False)),
                    count=self.replay.count if self.replay else 0,marks=self.reg,simulationMarks=DEMO,
                    duration=self.replay.duration if self.replay else 0,hardwareOutput=False)
    def rays(self):
        if not self.replay:raise ValueError('没有回放')
        return (self.depth or self.replay).ray_bytes()
    def fusion(self,t):
        from .intent import reference
        with self.reader_lock:
            idx=self.replay.index(max(0.,min(t,self.replay.duration)))
            frame=self.replay.read(idx,cloud=False)
            data=self.depth.read(idx) if self.depth else self.replay.read_depth(idx)
            if len(data)!=848*480*2:raise ValueError('深度尺寸错误')
            m=frame['meta']
            ref=reference(m)
            with self.lock:
                self.references[idx]=m
                self.references.move_to_end(idx)
                while len(self.references)>16:self.references.popitem(last=False)
            return {**frame,'cloud':b'','z16':data,
                    'meta':{**m,'reference':ref,'zBytes':len(data)}}
    def arm_mesh(self):
        with self.lock:
            if self.mesh is None:
                self.mesh=gzip.compress(mesh_bytes(self.sim.sim.s.m),compresslevel=1)
            return self.mesh
    def stop(self,reason):
        if self.current in ('sim','ar'):self.last=self.sim.stop(reason)
        elif self.current=='field':self.last=self.shadow.stop(reason)
        elif self.current=='fusion':self.last=self.intent.stop(reason)
    def watch(self):
        while not self.closed.wait(.025):
            with self.lock:
                if self.sid and clock()-self.fence>=.250:
                    self.stop('输入中断')
                    self.sid=None
                elif self.sid and self.current=='field' and clock()>=self.shadow.expiry:
                    self.last=self.shadow.tick(clock())
    def release(self,sid):
        with self.lock:
            if self.sid and sid==self.sid:
                self.stop('已退出')
                self.sid=None
    def read_field(self):
        data=self.field.read()
        m=data['meta']
        if m.get('calibrationId')!=self.reg['calibrationId']:
            raise ValueError('工位标定编号不匹配')
        if bool(m.get('example')) != (self.reg['calibrationId']=='example-only'):
            raise ValueError('测试源与工位类型不一致')
        return data
    def start(self,mode):
        with self.lock:
            if (mode not in ('sim','ar','field','fusion') or (mode=='field' and not self.field)
                    or (mode=='fusion' and not self.replay)):raise ValueError('无此数据源')
            if self.sid and clock()-self.fence<.25:raise ValueError('已有控制会话，请先退出')
            if mode=='fusion':
                self.intent.reset()
                self.last=self.intent.stop('请松开两侧握')
                self.row=-1
            elif mode=='field':
                self.shadow.reset()
                self.last=self.shadow.stop('现场仅预览')
            else:
                if mode=='sim' and self.camera is None:
                    from .sim_camera import SimCamera
                    self.camera=SimCamera()
                if self.camera:self.camera.reset()
                self.sim.reconnect()
                self.last=self.sim.stop('请松开两侧握')
            self.current=mode
            self.generation+=1
            self.sid=secrets.token_hex(16)
            self.fence=clock()
            self.ticket=secrets.token_hex(12)
            self.seq=-1
            self.first=time.monotonic()
            return dict(sid=self.sid,ticket=self.ticket,mode=mode,pose=self.last)
    def step(self,p):
        with self.lock:
            if not self.sid or self.sid!=p.get('sid'):raise ValueError('会话失效，请松开两侧握')
            now=clock()
            if (now-self.fence>=.250 or p.get('ticket')!=self.ticket or type(p.get('seq'))!=int
                 or p['seq']<=self.seq):
                self.release(self.sid)
                raise ValueError('输入中断或乱序，松开双手重新接管')
            self.seq=p['seq']
            # A ticket is single-use and predates this sample. Delivery age cannot be
            # hidden with a client-supplied timestamp or a queued burst of old requests.
            p={**p,'t':self.fence}
            self.fence=now
            self.ticket=secrets.token_hex(12)
            ok=p.get('valid') is True
            if self.current in ('ar','field') and p.get('registered') is not True:
                ok=False
            p['valid']=ok
            if self.current=='fusion':
                row=p.get('row')
                meta=self.references.get(row) if type(row) is int else None
                if meta is None or row<self.row or p.get('cameraFresh') is not True:
                    self.last=self.intent.stop('等待当前回放帧，松开两侧握')
                else:
                    self.row=row
                    self.last=self.intent.step(p,now,meta)
                    self.last.update(row=row)
            elif self.current=='field':
                try:
                    packet=self.read_field()
                    self.last=self.shadow.step(p,now,packet['meta'])
                    self.last.update(fieldSeq=packet['i'],fieldTime=packet['t'],example=bool(packet['meta'].get('example')),
                                     ageMs=packet['meta']['ageMs'])
                except (ValueError,OSError,KeyError) as e:
                    self.last=self.shadow.stop('现场数据无效或过期')
            else:
                if self.current=='sim':
                    frame=self.camera.get()
                    if (not frame or not (0<=time.monotonic()-frame['t']<.45)
                            or frame['t']<self.first or p.get('cameraFresh') is not True):
                        p['valid']=False
                self.last=self.sim.step(p,now)
                if self.current=='sim':
                    self.camera.submit(self.last)
            deadline=p['t']+.250
            if self.current=='field':
                deadline=min(deadline,self.shadow.expiry)
            return dict(sid=self.sid,ticket=self.ticket,mode=self.current,pose=self.last,
                        remainingMs=max(0.,1000*(deadline-clock())))
    def read(self,source,t):
        if source=='fusion' and self.replay and math.isfinite(t):
            return self.fusion(t)
        if source=='record' and self.rec and math.isfinite(t):
            return self.rec.read(self.rec.index(max(0.,min(t,self.rec.duration))))
        if source=='field' and self.field:
            with self.lock:
                packet=self.read_field()
                packet['age']=time.monotonic()-packet['t']
                packet['meta']['ageMs']=max(0.,packet['age']*1000)
                return packet
        if source=='sim' and self.camera and self.current=='sim':
            frame=self.camera.get()
            if frame and frame['t']>=self.first and 0<=time.monotonic()-frame['t']<.45:
                return {**frame,'meta':{**frame['meta'],'ageMs':1000*(time.monotonic()-frame['t'])}}
        raise ValueError('暂无新鲜观测')
    def close(self):
        self.closed.set()
        self.watcher.join(timeout=1)
        if self.depth:self.depth.close()
        if self.replay and self.replay is not self.rec:self.replay.close()
        if self.rec:self.rec.close()
        if self.camera:self.camera.close()

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*_):pass
    def valid(self):
        return self.headers.get('Host') in ('127.0.0.1:'+str(self.server.server_port),'localhost:'+str(self.server.server_port))
    def send(self,b,kind='application/json',status=200,gz=False):
        self.send_response(status)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; frame-ancestors 'none'")
        self.send_header('Content-Type',kind)
        if gz:self.send_header('Content-Encoding','gzip')
        self.send_header('Content-Length',str(len(b)))
        self.end_headers()
        try:self.wfile.write(b)
        except (OSError,ConnectionError):self.close_connection=True
    def do_GET(self):
        if not self.valid():return self.send_error(403)
        st=self.server.station
        url=urlsplit(self.path)
        path=url.path
        if path in FILES:
            file=HERE/FILES[path]
            mime={'.html':'text/html','.js':'text/javascript','.css':'text/css'}[file.suffix]
            return self.send(file.read_bytes(),mime+'; charset=utf-8')
        if path=='/info':return self.send(dump(st.info()))
        if path=='/mesh':return self.send(st.arm_mesh(),'application/octet-stream',gz=True)
        if path=='/rays' and st.replay:return self.send(st.rays(),'application/octet-stream')
        if path=='/capture':
            try:
                q=parse_qs(url.query)
                frame=st.read(q['source'][0],float(q.get('t',['0'])[0]))
                return self.send(encode(frame),'application/octet-stream')
            except (KeyError,ValueError,OverflowError,OSError):return self.send(b'{}',status=409)
        return self.send_error(404)
    def do_POST(self):
        if not self.valid() or self.headers.get('Origin')!='http://'+self.headers['Host']:
            return self.send_error(403)
        st=self.server.station
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<=8192 or self.headers.get_content_type()!='application/json':raise ValueError('输入格式')
            data=json.loads(self.rfile.read(n))
            if not isinstance(data,dict):raise ValueError('输入格式')
            if self.path=='/start':answer=st.start(data['mode'])
            elif self.path=='/step':answer=st.step(data)
            elif self.path=='/release':st.release(data.get('sid'));answer={}
            else:return self.send_error(404)
            self.send(dump(answer))
        except (TypeError,ValueError,KeyError,OverflowError) as e:
            self.send(dump(dict(error=str(e)[:90])),status=409)

    def handle(self):
        try:super().handle()
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):
            self.close_connection=True

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port',type=int,default=PORT)
    ap.add_argument('--field',type=Path)
    ap.add_argument('--marks',type=Path)
    ap.add_argument('--replay',help='本机离线回放目录，或 sample 使用标注的纯合成样例')
    ap.add_argument('--example',action='store_true',help='用显式标注的合成 TCP 和腕力测试透视叠加')
    ap.add_argument('--open',action='store_true')
    ap.add_argument('--quest',action='store_true')
    a=ap.parse_args()
    if bool(a.field)!=bool(a.marks):ap.error('--field 和 --marks 一起指定')
    if a.replay and (a.field or a.example):ap.error('回放目录与现场源分开使用')
    if a.example:
        if a.field:ap.error('--example 不能与现场数据共用')
        with example_source(with_cameras=True) as (a.field,a.marks):
            print('合成测试 · 纸面四点 · 无现场数据',flush=True)
            serve(a)
    else:serve(a)

def serve(a):
    use=a.replay
    if not use and not a.field and not (sensors.TAKE/'source'/'sync.csv').exists():use='sample'
    st=Station(a.field,a.marks,use)
    try:
        with ThreadingHTTPServer(('127.0.0.1',a.port),Handler) as s:
            s.station=st
            url=f'http://127.0.0.1:{s.server_port}/'
            print('S5 空间视图 · 本机回环 · 无机器人输出',url,flush=True)
            if a.quest:
                from quest_s5_lab.connect_usb import find_adb,run_adb,wait_device
                adb=find_adb(None)
                dev=wait_device(adb,None)
                dest='tcp:'+str(s.server_port)
                run_adb(adb,'-s',dev,'reverse','--no-rebind',dest,dest)
                try:
                    run_adb(adb,'-s',dev,'shell','am','start','-a','android.intent.action.VIEW','-d',url)
                    s.serve_forever()
                finally:
                    run_adb(adb,'-s',dev,'reverse','--remove',dest)
            else:
                if a.open:webbrowser.open(url)
                s.serve_forever()
    except KeyboardInterrupt:pass
    finally:st.close()
