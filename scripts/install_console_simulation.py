"""Add the simulation navigation link and a gateway service override."""
import argparse
from pathlib import Path
import subprocess

p=argparse.ArgumentParser()
p.add_argument('--console-source',type=Path,default=Path('/home/ztl/nexarm-console'))
p.add_argument('--host',default='10.206.95.245')
args=p.parse_args()
root=Path(__file__).resolve().parents[1]
patch=root/'deploy/console-connection.patch'
apply=['git','-C',str(args.console_source),'apply']
if subprocess.run([*apply,'--reverse','--check',str(patch)],capture_output=True).returncode:
    subprocess.run([*apply,str(patch)],check=True)
main=args.console_source/'src/main.js'
source=main.read_text()
if 'href="/fastrua/"' not in source:
    marker='<a href="#actions">动作组与调试</a>'
    if marker not in source:raise ValueError('Console navigation location was not found')
    backup=args.console_source/'.data/fastrua-main-before-simulation.js'
    if not backup.exists():backup.write_text(source)
    main.write_text(source.replace(marker,marker+'<a href="/fastrua/">Fast-RUA 仿真</a>',1))
source=main.read_text()
if 'href="/fastrua/real/"' not in source:
    main.write_text(source.replace('<a href="/fastrua/">','<a href="/fastrua/real/">Fast-RUA 真机</a><a href="/fastrua/">',1))
dropin=Path.home()/'.config/systemd/user/nexarm-control.service.d/fastrua.conf'
dropin.parent.mkdir(parents=True,exist_ok=True)
dropin.write_text('[Service]\nExecStart=\nExecStart='+str(root/'.venv/bin/python')+' '+str(root/'scripts/run_web_gateway.py')+' --console-source '+str(args.console_source)+' --host '+args.host+' --allow-any-peer\n')
print('Added simulation link and gateway override; build the console and restart nexarm-control.service')
