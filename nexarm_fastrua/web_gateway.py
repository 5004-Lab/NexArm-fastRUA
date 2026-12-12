"""Add authenticated simulation routes to the existing LAN gateway."""
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import secrets
import sqlite3
from urllib.parse import urlsplit,parse_qs
import time
import gzip
from io import BytesIO
from shutil import copyfileobj
from tempfile import TemporaryFile
from zipfile import ZipFile
from . import calibration_dashboard as calibration
from .console_history import HistoryIndex
from .motion_receipts import Geometry, MOTION_ACTIONS, Receipts
from .manual_motion import ManualMotion
from .real_jobs import RealJobs,media_path,video_path
from .cameras import depth_preview
from .workbench_shell import render_shell
from .task_catalog import TASKS, SIM_TASKS

WEB=Path(__file__).parent/'web'
CAL_URL='/fastrua/api/real/calibration/'
CAL_PAGE='/fastrua/real/calibration/'


def application(base,host,port,sim_port=18881,*,history_database=None,console_source=None,upstream_port=8765):
    token=secrets.token_urlsafe(32)
    geometry=Geometry(console_source) if console_source else None
    real=RealJobs(geometry)
    dashboard=calibration.CalibrationDashboard(real)
    history=HistoryIndex(history_database) if history_database else None
    receipts=Receipts(geometry) if geometry else None
    manual=ManualMotion(real,receipts,calibration.CONFIG) if geometry else None
    real.manual=manual
    if receipts:
        receipts.serve(upstream_port)

    class Handler(base):
        def reply(self, code, value, **headers):
            if receipts and code == 200 and self.command == 'GET' and self.path == '/api/state':
                value['tool_pose'] = receipts.geometry.live_pose(value)
                value['console_motion'] = manual.status
            return super().reply(code, value, **headers)

        def relay(self, path, body=None):
            action = path.removeprefix('/api/')
            if manual is not None and body is not None and action in MOTION_ACTIONS:
                try:
                    payload = json.loads(body)
                    opening = payload.get('jaw') if action == 'jog' and isinstance(payload, dict) else None
                    if action == 'park' or opening is not None:
                        return self.reply(200, manual.start(action, self.headers.get('X-Operator'), opening))
                    if manual.status.get('active'):
                        return self.reply(409, {'error':'机械臂正在执行复位或夹爪操作'})
                except calibration.EXPECTED_ERRORS as error:
                    return self.reply(409, {'error':str(error)})
            if receipts is None or body is None or action not in MOTION_ACTIONS:
                return super().relay(path, body)
            submitted = time.time()
            connection = HTTPConnection('127.0.0.1', upstream_port, timeout=8)
            try:
                connection.request('GET', '/api/session')
                key = json.loads(connection.getresponse().read())['key']
                connection.request('POST', path, body, {
                    'Origin': f'http://127.0.0.1:{upstream_port}', 'Content-Type': 'application/json',
                    'X-Operator': self.headers.get('X-Operator', ''), 'X-Control-Key': key,
                })
                response = connection.getresponse()
                code, answer = response.status, json.loads(response.read())
            except (OSError, HTTPException, KeyError, ValueError):
                self.close_connection = True
                return
            finally:
                connection.close()
            try:
                payload = json.loads(body)
                if isinstance(payload, dict) and isinstance(answer, dict):
                    receipts.submitted(action, payload, answer, submitted, code == 200, 'console')
            except (OSError, sqlite3.Error, ValueError, KeyError) as error:
                self.log_error('Motion receipt: %s', error)
            self.reply(code, answer)

        def calibration_get(self,path,query):
            identifier=query.get('id',[None])[0]
            if path=='status':
                return self.reply(200,dashboard.status(identifier))
            folder=calibration.session_folder(identifier)
            if path=='image':
                data=calibration.evidence(folder,query.get('name',[''])[0]).read_bytes()
                self.send_response(200)
                self.send_header('Content-Type','image/jpeg')
                self.send_header('Content-Length',str(len(data)))
                self.end_headers()
                if self.command!='HEAD':self.wfile.write(data)
                return
            if path=='report':
                name=query.get('name',[''])[0]
                if not name.startswith('report-') or not name.endswith('.json') or not name[7:-5].isdigit():
                    return self.reply(404,{'error':'计算记录不存在'})
                return self.reply(200,calibration.read(folder/name))
            if path=='export':
                with TemporaryFile() as output:
                    with ZipFile(output,'w') as archive:
                        for item in sorted(folder.rglob('*')):
                            if item.is_file() and item.suffix in ('.json','.jpg','.npy'):
                                archive.write(item,item.relative_to(folder))
                    self.send_response(200)
                    self.send_header('Content-Type','application/zip')
                    self.send_header('Content-Disposition',f'attachment; filename="NexArm-calibration-{identifier}.zip"')
                    self.send_header('Content-Length',str(output.tell()))
                    self.end_headers()
                    if self.command!='HEAD':
                        output.seek(0)
                        copyfileobj(output,self.wfile)
                return
            return self.reply(404,{'error':'未知的标定资源'})

        def real_camera(self,view):
            route={'head':'/api/camera/realsense','external':'/api/camera/external','wrist':'/api/camera','depth':'/api/depth'}.get(view)
            if not route:return self.reply(404,{'error':'Unknown camera'})
            self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame');self.send_header('Cache-Control','no-store');self.end_headers()
            try:
                missing=0
                while True:
                    source=HTTPConnection('127.0.0.1',8765,timeout=3)
                    try:
                        source.request('GET',route);response=source.getresponse();data=response.read()
                        kind=response.getheader('Content-Type','')
                        if view=='depth' and response.status==200:
                            from PIL import Image
                            if response.getheader('Content-Encoding')=='gzip':data=gzip.decompress(data)
                            color=depth_preview(data)
                            stream=BytesIO();Image.fromarray(color).save(stream,format='JPEG',quality=85);data=stream.getvalue();kind='image/jpeg'
                        if response.status==200 and kind.startswith('image/'):
                            missing=0
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data+b'\r\n');self.wfile.flush()
                        else:
                            missing+=1
                            if missing>=10:return
                    finally:source.close()
                    time.sleep(.12)
            except (OSError,ConnectionError):pass

        def simulation_relay(self,path,body=None):
            connection=HTTPConnection('127.0.0.1',sim_port,timeout=15)
            sent=False
            try:
                headers={name:self.headers[name] for name in ('Range','If-Range') if name in self.headers}
                if body is not None:headers['Content-Type']='application/json'
                connection.request('POST' if body is not None else 'GET',path,body,
                                   headers)
                response=connection.getresponse()
                self.send_response(response.status)
                self.send_header('Content-Type',response.getheader('Content-Type','application/json'))
                for name in ('Content-Length','Content-Range','Accept-Ranges'):
                    if response.getheader(name):self.send_header(name,response.getheader(name))
                self.close_connection=True
                self.send_header('Connection','close')
                self.send_header('Cache-Control','no-store');self.end_headers();sent=True
                if self.command!='HEAD':
                    while chunk:=response.read1(65536):
                        self.wfile.write(chunk);self.wfile.flush()
            except OSError:
                if not sent:self.reply(503,{'error':'仿真服务暂未连接，请检查 GPU 仿真服务与隧道'})
            finally:connection.close()

        def replay_file(self,stream,size,mime,name,inline=False):
            start,end=0,size-1
            requested=self.headers.get('Range') if inline else None
            if requested:
                import re
                match=re.fullmatch(r'bytes=(\d*)-(\d*)',requested.strip())
                if match and any(match.groups()):
                    first,last=match.groups()
                    start=int(first) if first else max(0,size-int(last))
                    if first and last:end=min(end,int(last))
                else:
                    start=size
                if start>end:
                    self.send_response(416)
                    self.send_header('Content-Range',f'bytes */{size}')
                    self.send_header('Content-Length','0')
                    self.end_headers()
                    return
            self.send_response(206 if requested else 200)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Disposition',('inline' if inline else 'attachment')+f'; filename="{name}"')
            if inline:self.send_header('Accept-Ranges','bytes')
            if requested:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            remaining=end-start+1
            self.send_header('Content-Length',str(remaining))
            self.send_header('Cache-Control','private, no-store')
            self.end_headers()
            if self.command=='HEAD':return
            try:
                stream.seek(start)
                while remaining:
                    data=stream.read(min(remaining,256*1024))
                    if not data:break
                    self.wfile.write(data)
                    remaining-=len(data)
            except (ConnectionError,TimeoutError):pass

        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/api/history/sessions' and history is not None:
                if not self.authorized():return
                try:return self.reply(200,history.read())
                except (OSError,sqlite3.Error,ValueError):return self.reply(503,{'error':'暂时无法读取历史记录'})
            if not path.startswith('/fastrua/'):
                return super().do_GET()
            if not self.authorized():return
            if path=='/fastrua/api/session':return self.reply(200,{'key':token})
            if path=='/fastrua/api/catalog':
                return self.reply(200,{'tasks':TASKS,'suites':SIM_TASKS})
            if path=='/fastrua/api/motions' and receipts:
                try:return self.reply(200,{'receipts':receipts.recent()})
                except sqlite3.Error:return self.reply(503,{'error':'暂时无法读取运动回执'})
            if path.startswith(CAL_URL):
                try:return self.calibration_get(path[len(CAL_URL):],parse_qs(urlsplit(self.path).query))
                except calibration.EXPECTED_ERRORS as error:return self.reply(404,{'error':str(error)})
            if path.startswith('/fastrua/api/real/'):
                query=parse_qs(urlsplit(self.path).query)
                try:
                    if path.endswith('/status'):return self.reply(200,real.status(query.get('id',[None])[0]))
                    if path.endswith('/runs'):return self.reply(200,{'runs':real.list(),'trash':real.trash_info()[0]})
                    if path.endswith('/camera'):return self.real_camera(query.get('view',['external'])[0])
                    if path.endswith('/archive'):
                        identifier=query.get('id',[''])[0]
                        batch=query.get('batch',[None])[0]
                        with TemporaryFile() as stream:
                            real.archive(identifier,stream,batch)
                            if batch is not None:identifier='records-'+batch[:8]
                            return self.replay_file(stream,stream.seek(0,2),'application/zip',
                                                    f'Fast-RUA-{identifier}.zip')
                    if path.endswith('/video'):
                        identifier=query.get('id',[''])[0]
                        view=query.get('view',['all'])[0]
                        if view=='report':
                            from .real_report import report_video
                            file=report_video(video_path(identifier,'all'),real.read(identifier))
                        else:
                            file=video_path(identifier,view)
                        with file.open('rb') as stream:
                            return self.replay_file(stream,stream.seek(0,2),'video/mp4',
                                                    f'Fast-RUA-{identifier}-{view}.mp4',
                                                    query.get('play')==['1'])
                    if path.endswith('/media'):
                        file=media_path(query.get('path',[''])[0]);data=file.read_bytes();self.send_response(200)
                        self.send_header('Content-Type','image/jpeg' if file.suffix=='.jpg' else 'image/png' if file.suffix=='.png' else 'text/plain; charset=utf-8')
                        self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
                except (ValueError,OSError) as error:return self.reply(404,{'error':str(error)})
                return self.reply(404,{'error':'Unknown real-robot endpoint'})
            if path.startswith(('/fastrua/api/sim/','/fastrua/api/rl/')):
                return self.simulation_relay(self.path[len('/fastrua'):])
            filename={'/fastrua/':'index.html','/fastrua/app.js':'app.js','/fastrua/style.css':'style.css','/fastrua/shell.css':'shell.css','/fastrua/real/':'real.html','/fastrua/real.js':'real.js','/fastrua/real.css':'real.css',
                      CAL_PAGE:'calibration.html',CAL_PAGE+'calibration.js':'calibration.js',CAL_PAGE+'calibration.css':'calibration.css',
                      '/fastrua/plans.js':'plans.js','/fastrua/rl/lab.js':'lab.js','/fastrua/rl/lab.css':'lab.css',
                      **{'/fastrua/rl/'+f:f for f in ('weld-lab.js','weld-lab.css','mig.webm','mig-track.json')},
                      '/fastrua/rl/weld.js':'weld.js','/fastrua/rl/weld.css':'weld.css',
                      '/fastrua/rl/weld3d.js':'weld3d.js','/fastrua/rl/weld-three.js':'weld-three.js',
                      '/fastrua/rl/':'rl.html','/fastrua/rl/app.js':'rl.js','/fastrua/rl/style.css':'rl.css'}.get(path)
            if not filename:return self.reply(404,{'error':'资源不存在'})
            file=WEB/filename
            page={'index.html':'simulation','real.html':'real','calibration.html':'calibration','rl.html':'reinforcement'}.get(filename)
            data=render_shell(file.read_text(encoding='utf-8'),page).encode() if page else file.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type',{'html':'text/html; charset=utf-8','js':'text/javascript; charset=utf-8','css':'text/css; charset=utf-8','webm':'video/webm','json':'application/json'}[filename.rsplit('.',1)[-1]])
            self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-cache');self.end_headers()
            if self.command!='HEAD':self.wfile.write(data)

        do_HEAD=do_GET

        def do_POST(self):
            if not urlsplit(self.path).path.startswith('/fastrua/'):
                return super().do_POST()
            if not self.authorized():return
            if self.headers.get('Origin')!=f'http://{host}:{port}' or not secrets.compare_digest(self.headers.get('X-Sim-Key',''),token):
                return self.reply(403,{'error':'请从当前工作台页面操作'})
            if self.path.startswith(CAL_URL):
                try:
                    size=int(self.headers.get('Content-Length','0'))
                    if not 0<size<=4096:return self.reply(400,{'error':'请求大小无效'})
                    body=json.loads(self.rfile.read(size))
                    if not isinstance(body,dict):raise ValueError('请求内容无效')
                    return self.reply(200,dashboard.operate(self.path[len(CAL_URL):],body))
                except calibration.EXPECTED_ERRORS as error:return self.reply(409,{'error':str(error)})
            if self.path=='/fastrua/api/real/plan':
                try:
                    size=int(self.headers.get('Content-Length','0'))
                    if not 0<size<=4096:raise ValueError('请求大小无效')
                    body=json.loads(self.rfile.read(size))
                    if not isinstance(body,dict):raise ValueError('请求内容无效')
                    return self.reply(200,real.preview(body.get('task')))
                except (ValueError,RuntimeError,OSError) as error:return self.reply(422,{'error':str(error)})
            if self.path=='/fastrua/api/real/records':
                try:
                    size=int(self.headers.get('Content-Length','0'))
                    if not 0<size<=65536:raise ValueError('请求大小无效')
                    body=json.loads(self.rfile.read(size))
                    if not isinstance(body,dict):raise ValueError('请求内容无效')
                    return self.reply(200,real.change_record(body))
                except (ValueError,OSError) as error:return self.reply(409,{'error':str(error)})
            if self.path in ('/fastrua/api/real/start','/fastrua/api/real/stop'):
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4096:return self.reply(400,{'error':'请求大小无效'})
                try:
                    body=json.loads(self.rfile.read(size))
                    if not isinstance(body,dict):raise ValueError('请求内容无效')
                    return self.reply(200,real.start(body.get('task'),body.get('preview_id')) if self.path.endswith('/start') else real.stop())
                except (ValueError,OSError) as error:return self.reply(409,{'error':str(error)})
            if self.path in ('/fastrua/api/rl/lab/build','/fastrua/api/rl/lab/train','/fastrua/api/rl/lab/stop',
                             '/fastrua/api/rl/weld/mix/start','/fastrua/api/rl/weld/mix/stop','/fastrua/api/rl/weld/skill/learn',
                             '/fastrua/api/rl/weld/scene','/fastrua/api/rl/weld/start','/fastrua/api/rl/weld/stop'):
                try:size=int(self.headers.get('Content-Length','0'))
                except ValueError:size=0
                if not 0<size<=2_000_000:return self.reply(400,{'error':'单次标注请求需小于 2 MB'})
                return self.simulation_relay(self.path[len('/fastrua'):],self.rfile.read(size))
            if self.path not in ('/fastrua/api/sim/start','/fastrua/api/sim/stop','/fastrua/api/rl/start','/fastrua/api/rl/stop'):
                return self.reply(404,{'error':'资源不存在'})
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=4096:return self.reply(400,{'error':'请求大小无效'})
            self.simulation_relay(self.path[len('/fastrua'):],self.rfile.read(size))
    return Handler
