"""Start the original control gateway with the simulation-page extension."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua.web_gateway import application

p=argparse.ArgumentParser()
p.add_argument('--console-source',required=True)
p.add_argument('--host',required=True)
p.add_argument('--port',type=int,default=8766)
p.add_argument('--upstream-port',type=int,default=8765)
p.add_argument('--allow-any-peer',action='store_true')
args=p.parse_args()
sys.path.insert(0,args.console_source)
from nexarm.lan_control import application as original,GatewayServer

password=os.environ['NEXARM_CONTROL_PASSWORD']
base=original(args.host,args.port,None,args.upstream_port,password)
database=Path(args.console_source)/'.data/observations/history.sqlite3'
with GatewayServer((args.host,args.port),application(base,args.host,args.port,history_database=database,
                                                   console_source=args.console_source,upstream_port=args.upstream_port)) as server:
    print(f'NexArm control + Fast-RUA simulation: http://{args.host}:{args.port}/fastrua/',flush=True)
    server.serve_forever()
