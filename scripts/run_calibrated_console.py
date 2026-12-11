"""Run the installed console driver with a verified private calibration overlay."""
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from nexarm_fastrua.native_kinematics import NativeGeometry
from nexarm_fastrua.console_overlay import apply_calibration
from nexarm_fastrua.bridge_motion import install_bridge_motion
from nexarm_fastrua.console_history import session_index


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
    server.History.sessions=lambda self:session_index(self.database, self.status())
    install_bridge_motion(server)
    transmit=server.Controller.transmit
    def synchronized_transmit(self,link,frame):
        # A previous process may have exited with the follower still in bridge
        # mode. Synchronize the mode through the driver's sole serial owner.
        if frame[4]==server.JOINT_FEEDBACK and self.feedback is None and not getattr(self,'fastrua_mode_synced',False):
            self.fastrua_mode_synced=True
            transmit(self,link,server.packet(server.BRIDGE_MODE,b'\x00'))
        return transmit(self,link,frame)
    server.Controller.transmit=synchronized_transmit
    original=server.Controller.snapshot
    def snapshot(self,client):
        result=original(self,client)
        result['fastrua_control_model_signature']=signature
        result['fastrua_native_geometry_signature']=native.signature
        result['fastrua_calibrated_model']=metadata
        result['fastrua_bridge_completion']='encoder_arrival'
        result['fastrua_pose_settling']=True
        result['fastrua_motion_outcome']=getattr(self,'fastrua_arrival',None)
        result['fastrua_drive_status']={
            'source':'NexArm USB CommProtocol',
            'board_voltage_v':result['voltage'],
            'board_voltage_age_s':round(time.monotonic()-self.last_voltage,1) if result['voltage'] is not None else None,
            'torque_enable_commands':result['torque'],
            'axis_current_ma':None,
        }
        return result
    server.Controller.snapshot=snapshot
    sys.argv=[sys.argv[0]]+sys.argv[3:]
    print(json.dumps({'controller_overlay':metadata,'signature':signature}),flush=True)
    server.main()


if __name__=='__main__':main()
