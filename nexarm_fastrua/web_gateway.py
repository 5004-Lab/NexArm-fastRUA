"""Add authenticated simulation routes to the existing LAN gateway."""
from http.client import HTTPConnection
import json
from pathlib import Path
import secrets
from urllib.parse import urlsplit

WEB=Path(__file__).parent/'web'


def application(base,host,port,sim_port=18881):
    token=secrets.token_urlsafe(32)
    class Handler(base):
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

        def do_GET(self):
            path=urlsplit(self.path).path
            if not path.startswith('/fastrua/'):
                return super().do_GET()
            if not self.authorized():return
            if path=='/fastrua/api/session':return self.reply(200,{'key':token})
            if path.startswith('/fastrua/api/sim/'):
                return self.simulation_relay(self.path[len('/fastrua'):])
            filename={'/fastrua/':'index.html','/fastrua/app.js':'app.js','/fastrua/style.css':'style.css'}.get(path)
            if not filename:return self.reply(404,{'error':'资源不存在'})
            data=(WEB/filename).read_bytes();self.send_response(200)
            self.send_header('Content-Type',{'html':'text/html; charset=utf-8','js':'text/javascript; charset=utf-8','css':'text/css; charset=utf-8'}[filename.rsplit('.',1)[-1]])
            self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-cache');self.end_headers()
            if self.command!='HEAD':self.wfile.write(data)

        do_HEAD=do_GET

        def do_POST(self):
            if not urlsplit(self.path).path.startswith('/fastrua/'):
                return super().do_POST()
            if not self.authorized():return
            if self.headers.get('Origin')!=f'http://{host}:{port}' or not secrets.compare_digest(self.headers.get('X-Sim-Key',''),token):
                return self.reply(403,{'error':'请从仿真页面操作'})
            if self.path not in ('/fastrua/api/sim/start','/fastrua/api/sim/stop'):
                return self.reply(404,{'error':'资源不存在'})
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=4096:return self.reply(400,{'error':'请求大小无效'})
            self.simulation_relay(self.path[len('/fastrua'):],self.rfile.read(size))
    return Handler
