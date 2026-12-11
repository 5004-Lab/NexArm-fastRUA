"""Install the shared workbench layout and gateway service override."""
import argparse
from pathlib import Path
import subprocess

from install_console_layout import install_layout

p=argparse.ArgumentParser()
p.add_argument('--console-source',type=Path,default=Path('/home/ztl/nexarm-console'))
p.add_argument('--host',default='10.206.95.245')
args=p.parse_args()
root=Path(__file__).resolve().parents[1]
patch=root/'deploy/console-connection.patch'
apply=['git','-C',str(args.console_source),'apply']
if subprocess.run([*apply,'--reverse','--check',str(patch)],capture_output=True).returncode:
    subprocess.run([*apply,str(patch)],check=True)
install_layout(args.console_source)
dropin=Path.home()/'.config/systemd/user/nexarm-control.service.d/fastrua.conf'
dropin.parent.mkdir(parents=True,exist_ok=True)
dropin.write_text('[Service]\nExecStart=\nExecStart='+str(root/'.venv/bin/python')+' '+str(root/'scripts/run_web_gateway.py')+' --console-source '+str(args.console_source)+' --host '+args.host+' --allow-any-peer\n')
print('Installed shared workbench layout and gateway override; build the console and restart nexarm-control.service')
