"""Run the installed console driver with a verified private calibration overlay."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from nexarm_fastrua.native_kinematics import NativeGeometry
from nexarm_fastrua.console_overlay import apply_calibration


def main():
    if len(sys.argv)<3 or sys.argv[1]!='--fastrua-config':
        raise ValueError("First arguments must be --fastrua-config /absolute/local/config.json")
    path=Path(sys.argv[2]).resolve()
    config=json.loads(path.read_text())
    for key in ('native_geometry','calibration'):
        if not config.get(key):raise ValueError('Verified '+key+' is required')
        file=Path(config[key]);config[key]=str(file if file.is_absolute() else path.parent/file)
    native=NativeGeometry(config['native_geometry'])
    sys.path.insert(0,config['console_source'])
    from nexarm import kinematics
    metadata,signature=apply_calibration(kinematics,native,config['table_z_m'])
    from nexarm import server
    server.JOINTS=kinematics.JOINTS
    original=server.Controller.snapshot
    def snapshot(self,client):
        result=original(self,client)
        result['fastrua_control_model_signature']=signature
        result['fastrua_native_geometry_signature']=native.signature
        result['fastrua_calibrated_model']=metadata
        return result
    server.Controller.snapshot=snapshot
    sys.argv=[sys.argv[0]]+sys.argv[3:]
    print(json.dumps({'controller_overlay':metadata,'signature':signature}),flush=True)
    server.main()


if __name__=='__main__':main()
