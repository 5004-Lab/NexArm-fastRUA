"""Run the upstream agent while publishing model/tool events and real frames."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from nexarm_fastrua.model_runtime import GPU_URL, ensure_models


def prepare_model(startup_file):
    started=time.monotonic()
    def report(kind,text):
        with startup_file.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'kind':kind,'text':text,'t':round(time.monotonic()-started,2)},ensure_ascii=False)+'\n')
        print(text,flush=True)
    try:
        ensure_models(GPU_URL, report)
    except RuntimeError as exc:
        report('model_start_error',str(exc))
        return False
    return True


if os.environ.get('NEXARM_SIM_MODEL_STARTUP') and not prepare_model(Path(os.environ['NEXARM_SIM_MODEL_STARTUP'])):
    sys.exit(1)

from rua_harness.benches import session
from rua_harness.runtime.episode import Episode

original_start=session.SimServer.start


def start(self):
    if self.module!='rua_harness.benches.libero.server' or self.address:return original_start(self)
    ours,theirs=socket.socketpair()
    env=session.server_env(self.env_file,self.egl_device)
    env['NEXARM_SIM_STREAM_DIR']=os.environ['NEXARM_SIM_STREAM_DIR']
    log=open(self.log_path,'ab') if self.log_path else subprocess.DEVNULL
    try:
        self.proc=subprocess.Popen([self.python,str(ROOT/'scripts/stream_libero_server.py'),str(theirs.fileno())],
            pass_fds=(theirs.fileno(),),env=env,cwd=str(self.log_path.parent if self.log_path else ROOT),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    finally:
        theirs.close()
        if log is not subprocess.DEVNULL:log.close()
    ours.settimeout(self.timeout_s);self.sock=ours


session.SimServer.start=start
dispatch=session.ArmSession.dispatch


def show_tool(self,name,args,kwargs):
    identifier=str(time.monotonic_ns())
    self.rec.event({'kind':'tool_start','tool_id':identifier,'name':name,'args':repr(args)[:700],'kwargs':repr(kwargs)[:700],
                    'dry_run':bool(kwargs.get('dry_run'))})
    try:result=dispatch(self,name,args,kwargs)
    except Exception as exc:
        self.rec.event({'kind':'tool_end','tool_id':identifier,'name':name,'step':self.step,'error':str(exc)})
        raise
    self.rec.event({'kind':'tool_end','tool_id':identifier,'name':name,'step':self.step,
                    'output':str(result)[:1600] if name in ('find','measure','state','goto','gripper') else ''})
    return result


session.ArmSession.dispatch=show_tool
cell=Episode._cell


def show_cell(self,code):
    self.rec.event({'kind':'cell_start','turn':self.turns,'cell':self.cells+1,'code':code})
    return cell(self,code)


Episode._cell=show_cell
from rua_harness.benches.run import main
sys.exit(main())
