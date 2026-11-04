"""CampusAI V4 classroom local server (standard library, localhost only).
Run: python server.py ; open http://127.0.0.1:8765
No internet and no remote access required.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from mission_v2 import run
from mission_v6 import run as run_v6
from ai_algorithms import GRID,LIB,ENG

ROOT=Path(__file__).resolve().parent
MODES={'full','no_bayes','no_nn','no_coord','no_replan','no_safety'}
def param(raw):
    def number(name,default):
        x=float(raw.get(name,default))
        if not (0 < x < 1):raise ValueError(name+' must lie strictly between 0 and 1')
        return x
    mode=raw.get('mode','full')
    if mode not in MODES:raise ValueError('Invalid mode')
    seed=int(raw.get('seed',5))
    if not (0<=seed<=10000):raise ValueError('seed must be 0..10000')
    tick=int(raw.get('event_tick',5))
    if not 0<=tick<=35:raise ValueError('event_tick must be 0..35')
    hazard=raw.get('hazard',True)
    if not isinstance(hazard,bool):raise ValueError('hazard must be boolean')
    blocked=raw.get('extra_blocked',[])
    if not isinstance(blocked,list) or len(blocked)>35:raise ValueError('extra_blocked must be a list of up to 35 cells')
    clean=[]
    for p in blocked:
        if not isinstance(p,list) or len(p)!=2 or any(type(v)!=int for v in p):raise ValueError('Bad cell coordinates')
        r,c=p
        if not (0<=r<len(GRID) and 0<=c<len(GRID[0])) or GRID[r][c]=='#':raise ValueError('Cell is outside traversable map')
        if (r,c) in (LIB,ENG,(0,9),(0,2)):raise ValueError('Cannot block a start or destination')
        if p not in clean:clean.append(p)
    return dict(extra_blocked=clean,mode=mode,seed=seed,prior=number('prior',0.20),sensitivity=number('sensitivity',0.85),false_alarm=number('false_alarm',0.15),threshold=number('threshold',0.70),event_tick=tick,hazard=hazard)

class Handler(BaseHTTPRequestHandler):
    def respond(self,status,data):
        data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if urlsplit(self.path).path in ('/','/index.html'):
            body=(ROOT/'index.html').read_bytes()
            self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        elif urlsplit(self.path).path=='/api/world':self.respond(200,dict(grid=GRID,lib=LIB,eng=ENG,support_start=[0,9],support_goal=[0,2]))
        else:self.respond(404,{'error':'Not found'})
    def do_POST(self):
        if urlsplit(self.path).path not in ('/api/run','/api/compare','/api/v6'):return self.respond(404,{'error':'Not found'})
        try:
            length=int(self.headers.get('Content-Length',0))
            if length>8192:raise ValueError('Request too large')
            raw=json.loads(self.rfile.read(length))
            cfg=param(raw)
            if self.path=='/api/v6':
                payload=run_v6(seed=cfg['seed'],prior=cfg['prior'],sensitivity=cfg['sensitivity'],false_alarm=cfg['false_alarm'],threshold=cfg['threshold'],hazard=cfg['hazard'],pedestrian_tick=cfg['event_tick'],added_walls=cfg['extra_blocked'])
            elif self.path=='/api/run':payload=run(**cfg)
            else:
                base=cfg.copy();base['mode']='full'
                # Baseline differs only in mechanism mode (same environment, same params and seed).
                payload={'baseline':run(**base),'comparison':run(**cfg),'changed':cfg['mode']}
            self.respond(200,payload)
        except (ValueError,TypeError,KeyError,json.JSONDecodeError) as exc:self.respond(400,{'error':str(exc)})
        except Exception as exc:
            self.log_error('Simulation failed: %s',exc)
            self.respond(500,{'error':'Simulation failed. See server log.'})
    def log_message(self,fmt,*args):pass

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',8765),Handler)
    print('CampusAI V6 已启动：http://127.0.0.1:8765')
    print('停止服务：在终端按 Ctrl+C')
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
