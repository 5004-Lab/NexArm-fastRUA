"""Render a real LIBERO reset using its installed MuJoCo runtime."""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image
from rua_harness.benches.libero.sim import LiberoSim
from rua_harness.benches.libero.profiles import resolve_profile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua.sim_stream import install

p=argparse.ArgumentParser()
p.add_argument('--task',required=True)
p.add_argument('--seed',type=int,default=0)
p.add_argument('--output',required=True)
args=p.parse_args()
output=Path(args.output)
install(output/'live')
sim=LiberoSim(args.task,**resolve_profile('libero',args.task,args.seed))
try:
    facts=sim.reset(args.seed)
    observation=sim.observe(robot_mask=False)
    for camera in ('agentview','wrist'):
        Image.fromarray(observation['images'][camera]).save(output/f'{camera}.jpg')
    result={'instruction':facts['instruction'],'task':args.task,'seed':args.seed,'robot':facts['robot'],
            'simulator':'LIBERO / MuJoCo','mode':'preview','success':None,'hardware_motion':False}
    (output/'preview.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
finally:sim.close()
