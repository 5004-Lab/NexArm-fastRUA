"""Offline arc-region proxy for the attributed, fixed-camera MIG clip. No video network access."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

WEB=Path(__file__).resolve().parents[1]/'nexarm_fastrua/web'
SOURCE='https://commons.wikimedia.org/wiki/File:MIG_welding.webm'
SHA='3cfeb324e3aa4e4e212732d9729af2936c344adea1547f1f29586233ad507e93'


def extract(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Use the attributed MIG welding.webm file')
    v=cv2.VideoCapture(str(path))
    rows=[]
    last=None
    try:
        fps=v.get(cv2.CAP_PROP_FPS)
        # Stop before the first extended visibility gap following forward travel.
        for k in range(754):
            ok,im=v.read()
            if not ok:
                raise ValueError('Clip truncated')
            if k<110:
                continue
            b,g,r=cv2.split(cv2.resize(im,(640,418)))
            light=((g>225)&(b>75)&(r>75)).astype(np.uint8)
            n,_,boxes,centres=cv2.connectedComponentsWithStats(light)
            valid=[i for i in range(1,n) if boxes[i,4]>=25 and
                   (last is None or np.linalg.norm(centres[i]-last)<26)]
            if not valid:
                continue
            i=max(valid,key=lambda j:boxes[j,4])
            last=centres[i]
            rows.append([round(k/fps,5),*last.round(4).tolist(),int(boxes[i,4])])
    finally:
        v.release()
    if not rows or max(np.diff(np.array(rows)[:,0]))>.25:
        raise ValueError('Track is discontinuous')
    return dict(title='MIG welding.webm',author='Chris MacDonald',license='CC BY 3.0',
                source=SOURCE,sha256=SHA,width=640,height=418,fps=fps,points=rows,
                observation='arc_region_center_px',depth=None,torch_orientation=None)


if __name__=='__main__':
    data=extract(WEB/'mig.webm')
    (WEB/'mig-track.json').write_text(json.dumps(data,separators=(',',':'))+'\n',encoding='utf-8')
    print(len(data['points']),data['points'][0],data['points'][-1])
