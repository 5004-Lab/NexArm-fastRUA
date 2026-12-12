"""Train mixed simulated seam tracking and publish history to the local studio."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua.weld_mix_service import MixedLab
from nexarm_fastrua.weld_mixed import TRAIN

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=2601)
    parser.add_argument('--repeat',type=int,default=5)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--train',nargs='+',default=list(TRAIN))
    lab=MixedLab()
    key=lab.start(vars(parser.parse_args()))['id']
    while lab.worker.is_alive():
        print(key,lab.status(key)['run']['phase'],flush=True)
        lab.worker.join(4)
    run=lab.status(key)['run']
    if run['state']!='completed':
        raise SystemExit(run.get('error',run['state']))
    print(lab.file(key,'zip'))
