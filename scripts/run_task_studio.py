"""Isolated simulation studio. Loopback by default, explicit IP allowlist on LAN."""
import argparse
from ipaddress import IPv4Address
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
from shutil import copyfileobj
import sys
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua import ROOT
from nexarm_fastrua.lab_service import TrainingLab, artifact
from nexarm_fastrua.weld_service import WeldLab
from nexarm_fastrua.weld_mix_service import MixedLab
from nexarm_fastrua.weld_skill import Skills
from nexarm_fastrua.task_catalog import TASKS, SIM_TASKS
from nexarm_fastrua.task_plans import parse_task
from nexarm_fastrua.workbench_shell import brand

WEB=ROOT/'nexarm_fastrua/web'
LAB='/fastrua/api/rl/lab/'
WELD='/fastrua/api/rl/weld/'
STATIC={**{'/fastrua/rl/'+f:f for f in ('weld-lab.js','weld-lab.css','mig.webm','mig-track.json')},
        '/fastrua/shell.css':'shell.css','/fastrua/rl/style.css':'rl.css',
        '/fastrua/rl/app.js':'rl.js','/fastrua/plans.js':'plans.js',
        '/fastrua/rl/lab.js':'lab.js','/fastrua/rl/lab.css':'lab.css',
        '/fastrua/rl/weld.js':'weld.js','/fastrua/rl/weld.css':'weld.css',
        '/fastrua/rl/weld3d.js':'weld3d.js','/fastrua/rl/weld-three.js':'weld-three.js'}


class Studio(BaseHTTPRequestHandler):
    def respond(self,body,status=200,mime='application/json'):
        if not isinstance(body,bytes):
            body=json.dumps(body,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        return (self.client_address[0] in self.server.clients
                and self.headers.get('Host') in self.server.hosts)

    def do_GET(self):
        if not self.allowed():
            return self.respond({'error':'本地访问地址无效'},403)
        url=urlsplit(self.path)
        path=url.path
        params={k:v[0] for k,v in parse_qs(url.query).items()}
        if path in ('/','/fastrua/rl/'):
            html=(WEB/'rl.html').read_text(encoding='utf-8')
            html=html.replace('<!-- workbench-brand -->',brand().replace('/#control','#tasks'))
            flags=' data-trainer' if not self.server.lab.local else ''
            return self.respond(html.replace('<body>',f'<body data-local{flags}>').encode(),mime='text/html')
        if path in STATIC:
            mime={'css':'text/css','webm':'video/webm','json':'application/json'}.get(path.split('.')[-1],'text/javascript')
            return self.respond((WEB/STATIC[path]).read_bytes(),mime=mime)
        if path=='/fastrua/api/session':
            return self.respond({'key':self.server.key})
        if path=='/fastrua/api/catalog':
            return self.respond({'tasks':TASKS,'suites':SIM_TASKS})
        if path in (LAB+'corpus',LAB+'sample',LAB+'transfer'):
            from nexarm_fastrua import weld_study
            try:
                if path==LAB+'corpus':
                    return self.respond(weld_study.report(params.get('dataset')))
                if path==LAB+'sample':
                    image=weld_study.sample(params['dataset'],params['clip'],params.get('window',''))
                    return self.respond(image.read_bytes(),mime='image/jpeg')
                return self.respond(weld_study.replay(params['dataset'],params['clip'],params['joint']))
            except (ValueError,OSError,KeyError):
                return self.respond({'error':'该版本没有可用的示范或回放'},404)
        if path==LAB+'status':
            return self.respond(self.server.lab.status(params.get('run_id'),params.get('dataset')))
        if path.startswith((WELD+'mix/',WELD+'skill/')) and path!=WELD+'mix/file':
            try:
                if path==WELD+'mix/status':
                    return self.respond(self.server.mixed.status(params.get('id')))
                if path==WELD+'mix/replay':
                    return self.respond(self.server.mixed.replay(params['id'],params['joint'],float(params['noise']),
                                                                 int(params['seed']),int(params['episode'])))
                if path==WELD+'skill/list':
                    return self.respond(self.server.skills.list())
                if path==WELD+'skill/get':
                    return self.respond(self.server.skills.get(params['id']))
                if path==WELD+'skill/replay':
                    return self.respond(self.server.skills.simulate(params['id'],params['joint'],params.get('mix'),self.server.mixed))
            except (ValueError,TypeError,OSError,KeyError,ImportError) as exc:
                return self.respond({'error':str(exc)},422)
        if path==WELD+'status':
            return self.respond(self.server.weld.status(params.get('id')))
        if path==WELD+'episode':
            try:
                return self.respond(self.server.weld.episode(params['id'],int(params['index'])))
            except (ValueError,OSError,KeyError):
                return self.respond({'error':'仿真回合不存在'},404)
        if path in (WELD+'file',WELD+'mix/file') or (path==LAB+'file' and params.get('kind') in ('dataset','train','val','metrics','weights')):
            try:
                lab=self.server.mixed if path==WELD+'mix/file' else self.server.weld
                file=(lab.file(params.get('id'),params.get('kind')) if path.startswith(WELD)
                      else artifact(params['kind'],params.get('id')))
                stream=file.open('rb')
            except (ValueError,OSError):
                return self.respond({'error':'文件不存在'},404)
            with stream:
                self.send_response(200)
                self.send_header('Content-Type','application/octet-stream')
                self.send_header('Content-Disposition',f'attachment; filename="{file.parent.name}-{file.name}"')
                self.send_header('Content-Length',str(file.stat().st_size))
                self.end_headers()
                copyfileobj(stream,self.wfile)
            return
        self.respond({'error':'本地工作台不提供该接口'},404)

    def do_POST(self):
        if (not self.allowed() or self.headers.get('Origin')!='http://'+self.headers['Host']
                or not secrets.compare_digest(self.headers.get('X-Sim-Key',''),self.server.key)):
            return self.respond({'error':'会话过期，请重试'},403)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=2_000_000:
                raise ValueError('请求大小无效')
            data=json.loads(self.rfile.read(length))
            if not isinstance(data,dict):
                raise ValueError('请求格式无效')
            weld=self.server.weld
            if self.path==WELD+'mix/start':
                return self.respond(self.server.mixed.start(data))
            if self.path==WELD+'mix/stop':
                return self.respond(self.server.mixed.stop(data.get('id')))
            if self.path==WELD+'skill/learn':
                return self.respond(self.server.skills.learn(data))
            if self.path==WELD+'scene':
                return self.respond(weld.scene(data))
            if self.path==WELD+'start':
                return self.respond(weld.start(data))
            if self.path==WELD+'stop':
                return self.respond(weld.stop(data.get('id')))
            if self.path=='/fastrua/api/real/plan':
                return self.respond({'plan':parse_task(data.get('task'))})
            if self.path==LAB+'train' and not self.server.lab.local:
                return self.respond(self.server.lab.train(data))
            if self.path==LAB+'stop' and not self.server.lab.local:
                return self.respond(self.server.lab.stop(data.get('id')))
            if self.path==LAB+'build' and data.get('source') in ('templates','reviewed','welding'):
                return self.respond(self.server.lab.create(data))
            self.respond({'error':'此操作需要服务器'},404)
        except ModuleNotFoundError:
            self.respond({'error':'焊缝仿真需要 NumPy。请使用项目的 .venv 启动本地服务。'},503)
        except (ValueError,TypeError,OSError) as exc:
            self.respond({'error':str(exc)},422)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8794)
    parser.add_argument('--training',action='store_true',help='Enable isolated, offline LoRA training')
    parser.add_argument('--bind',type=IPv4Address,default=IPv4Address('127.0.0.1'))
    parser.add_argument('--allow-client',type=IPv4Address,action='append',default=[])
    args=parser.parse_args()
    if args.bind.is_unspecified or (not args.bind.is_loopback and
            (not args.bind.is_private or not args.allow_client)):
        parser.error('LAN mode requires a private interface IP and --allow-client IP')
    with ThreadingHTTPServer((str(args.bind),args.port),Studio) as server:
        server.clients={'127.0.0.1',str(args.bind),*map(str,args.allow_client)}
        server.hosts={f'{args.bind}:{server.server_port}'}
        if args.bind.is_loopback:
            server.hosts.add(f'localhost:{server.server_port}')
        server.key=secrets.token_urlsafe(32)
        server.lab=TrainingLab(local=not args.training)
        server.weld=WeldLab()
        server.mixed=MixedLab()
        server.skills=Skills()
        print(f'http://{args.bind}:{server.server_port}/fastrua/rl/',flush=True)
        server.serve_forever()
