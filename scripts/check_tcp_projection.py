"""Display the configured TCP in a real rectified D405 image; no robot motion."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from nexarm_fastrua import enable_upstream
from nexarm_fastrua.cli import load_config
from nexarm_fastrua.console import Console
from nexarm_fastrua.cameras import Cameras


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    enable_upstream()
    config=load_config(args.config);console=Console(config)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    try:
        cameras=Cameras(console,config);frame=cameras.capture('head',refresh=True)
        view=cameras.view();state=console.state();xyz=np.asarray(state['tcp'])/1000
        pixel=view.camera.pixel(xyz)
        preview=frame.rgb.copy()
        if pixel is not None:
            point=tuple(np.rint(pixel).astype(int))
            cv2.drawMarker(preview,point,(255,0,0),cv2.MARKER_CROSS,24,2)
            cv2.circle(preview,point,12,(255,0,0),2)
            cv2.putText(preview,'Configured TCP',(max(2,point[0]-100),max(18,point[1]-22)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,0,0),1,cv2.LINE_AA)
        Image.fromarray(frame.rgb).save(output/'source.jpg')
        Image.fromarray(preview).save(output/'overlay.jpg')
        cal,_=cameras.calibration();board=np.asarray(cal['T_base_board_reference']);normal=board[:3,2]
        if normal[2]<0:normal=-normal
        height=1000*float(np.dot(normal,xyz-board[:3,3]))
        result={'tcp_xyz_mm':state['tcp'],'configured_tcp_pixel':pixel,'height_above_calibration_board_plane_mm':height,
                'handeye_validation_max_mm':cal['validation_max_mm'],'motion_executed':False,
                'operator_check':'Verify that the marked point is the physical grasp center, and measure its height above the fixed board/table.'}
        (output/'report.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
    finally:console.close()


if __name__=='__main__':main()
