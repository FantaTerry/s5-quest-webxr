"""Offscreen isolated tests. The production web server never serves this harness."""
import argparse,json,subprocess,tempfile,threading,time,contextlib
from pathlib import Path
from http.server import ThreadingHTTPServer
from . import host
HERE=Path(__file__).resolve().parent
OUT=HERE/'checks'
CHROME=Path('C:/Program Files/Google/Chrome/Application/chrome.exe')

class Check(host.Handler):
    def do_GET(self):
        if self.path=='/check':
            html=(HERE/'index.html').read_text('utf8').replace('<script src="registration.js">','<script src="/fixture.js"></script><script src="registration.js">')
            self.send(html.replace('</body>','<img src="/pending" hidden></body>').encode(),'text/html; charset=utf-8')
        elif self.path=='/fixture.js':
            self.send(('const TEST='+json.dumps(self.server.test)+';\n').encode()+(HERE/'browser_check.js').read_bytes(),'text/javascript; charset=utf-8')
        elif self.path=='/pending':
            self.server.done.wait(65)
            self.send(b'','image/png')
        else:super().do_GET()
    def do_POST(self):
        if self.path=='/report':
            reply=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            self.server.report=reply
            self.send(b'{}')
            self.server.done.set()
        else:super().do_POST()

def check(mode):
    source=host.example_source(mode=='vector') if mode in ('vector','field') else contextlib.nullcontext((None,None))
    with source as (src,marks):
        st=host.Station(src,marks,'sample' if mode in ('sample','lifecycle','sample_stereo') else None)
        try:
            with ThreadingHTTPServer(('127.0.0.1',0),Check) as server,tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
                server.station=st;server.done=threading.Event();server.test=mode;server.report=None
                thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                target=OUT/(mode+'.png')
                cmd=[str(CHROME),'--headless','--no-first-run','--no-default-browser-check','--disable-background-networking',
                     '--disable-sync','--window-size=1480,'+('840' if mode in ('vr','ar','field','stereo','sample_stereo') else '1030'),
                     '--enable-unsafe-swiftshader','--user-data-dir='+profile,
                     '--screenshot='+str(target),f'http://127.0.0.1:{server.server_port}/check']
                try:
                    r=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=80)
                finally:
                    server.done.set();server.shutdown();thread.join()
                print(mode,r.returncode,server.report,flush=True)
                (OUT/(mode+'.json')).write_bytes(host.dump(server.report))
                if r.returncode or not server.report or not server.report.get('pass'):
                    raise RuntimeError(r.stderr[-600:])
        finally:st.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('modes',nargs='*')
    OUT.mkdir(exist_ok=True)
    errors=[]
    modes=['sample','sample_stereo','lifecycle','vector','sim','ar','field','vr']
    if (host.sensors.TAKE/'source'/'sync.csv').exists():modes+=['record','space','fusion','stereo']
    for name in parser.parse_args().modes or modes:
        if name not in modes:raise ValueError(name)
        try:check(name)
        except Exception as e:
            print(name,e,flush=True);errors.append(name)
    if errors:raise SystemExit('Failed: '+str(errors))
