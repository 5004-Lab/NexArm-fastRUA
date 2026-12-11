"""NexArm's installed firmware geometry and measured pulse/angle mapping.

Nine parameters come from documented read-only command 64. The FK convention is
checked against no-motion firmware command 6 for every calibration posture.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _translation(q,p):
    """Native TCP translation for one pose or a complete interpolation."""
    yaw,a,elbow,wrist=q[...,0],q[...,1],q[...,2],q[...,3]
    b,c=a+elbow,a+elbow+wrist
    radial=p[1]*np.cos(a)+p[2]*np.sin(a)+p[3]*np.cos(b)+p[4]*np.sin(b)+p[5]*np.cos(c)+p[6]*np.sin(c)
    z=p[0]+p[1]*np.sin(a)-p[2]*np.cos(a)+p[3]*np.sin(b)-p[4]*np.cos(b)+p[5]*np.sin(c)-p[6]*np.cos(c)
    return np.stack((radial*np.cos(-yaw),radial*np.sin(-yaw),z),axis=-1)/1000


def forward_positions(angles_deg,parameters):
    q=np.radians(np.asarray(angles_deg,float))
    p=np.asarray(parameters,float)
    if q.ndim!=2 or q.shape[1]!=6 or p.shape!=(9,) or not np.isfinite(q).all() or not np.isfinite(p).all():
        raise ValueError("Expected a path of six native angles and nine firmware geometry values")
    return _translation(q,p)


def forward(angles_deg, parameters):
    q=np.radians(np.asarray(angles_deg,float))
    p=np.asarray(parameters,float)
    if q.shape!=(6,) or p.shape!=(9,) or not np.isfinite(q).all() or not np.isfinite(p).all():
        raise ValueError("Expected six native angles and nine firmware geometry values")
    c=q[1]+q[2]+q[3]
    yaw=-q[0]
    cy,sy=np.cos(yaw),np.sin(yaw);cp,sp=np.cos(-c),np.sin(-c);cr,sr=np.cos(-q[4]),np.sin(-q[4])
    rz=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    ry=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    rx=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    t=np.eye(4);t[:3,:3]=rz@ry@rx;t[:3,3]=_translation(q,p)
    return t


def inverse(xyz_m, current_angles_deg, parameters):
    point=np.asarray(xyz_m,float)*1000
    current=np.asarray(current_angles_deg,float)
    p=np.asarray(parameters,float)
    if point.shape!=(3,) or not np.isfinite(point).all():
        raise ValueError("Finite native TCP xyz is required")
    yaw=np.arctan2(point[1],point[0])
    pitch=np.radians(current[1:4].sum())
    lengths=np.hypot(p[[1,3,5]],p[[2,4,6]])
    offsets=np.arctan2(-p[[2,4,6]],p[[1,3,5]])
    radial=np.hypot(*point[:2])-lengths[2]*np.cos(pitch+offsets[2])
    height=point[2]-p[0]-lengths[2]*np.sin(pitch+offsets[2])
    cosine=(radial**2+height**2-lengths[0]**2-lengths[1]**2)/(2*lengths[0]*lengths[1])
    if not -1-1e-9<=cosine<=1+1e-9:
        raise ValueError("Target is outside native firmware arm reach at the current pitch")
    candidates=[]
    for elbow in (np.arccos(np.clip(cosine,-1,1)),-np.arccos(np.clip(cosine,-1,1))):
        shoulder=np.arctan2(height,radial)-np.arctan2(lengths[1]*np.sin(elbow),lengths[0]+lengths[1]*np.cos(elbow))-offsets[0]
        middle=elbow-offsets[1]+offsets[0]
        wrist=pitch-shoulder-middle
        angles=current.copy();angles[:4]=np.degrees([-yaw,shoulder,middle,wrist])
        # Equivalent full turns must stay close to the measured posture.
        angles[:4]+=360*np.rint((current[:4]-angles[:4])/360)
        if np.linalg.norm(forward(angles,p)[:3,3]-point/1000)>1e-6:
            continue
        candidates.append(angles)
    return sorted(candidates,key=lambda a:float(np.linalg.norm(a[:5]-current[:5])))


class NativeGeometry:
    def __init__(self,path):
        path=Path(path)
        self.profile=json.loads(path.read_text(encoding="utf-8"))
        self.parameters=np.asarray(self.profile["kinematics_params_mm"],float)
        self.slope=np.asarray(self.profile["native_angle_deci_deg_per_pulse"],float)
        self.intercept=np.asarray(self.profile["native_angle_deci_deg_intercept"],float)
        if self.profile.get("verified") is not True or self.profile.get("fk_validation_poses",0)<12 or self.profile.get("fk_validation_max_coordinate_mm",float("inf"))>.55:
            raise ValueError("Native geometry needs >=12 documented no-motion firmware FK checks within 0.55 mm per coordinate")
        if self.parameters.shape!=(9,) or self.slope.shape!=(6,) or self.intercept.shape!=(6,) or not np.isfinite(self.parameters).all() or not np.isfinite(self.slope).all() or not np.isfinite(self.intercept).all():
            raise ValueError("Invalid native geometry profile")
        if np.any(np.abs(self.slope)<.1) or self.profile.get("angle_mapping_max_error_deci_deg",float("inf"))>2:
            raise ValueError("Native pulse-to-angle mapping is unverified")
        self.signature=hashlib.sha256(path.read_bytes()+Path(__file__).read_bytes()).hexdigest()

    def angles(self,state):
        feedback=np.asarray(state.get("feedback"),float)
        if feedback.shape!=(6,2) or not np.isfinite(feedback).all():
            raise ValueError("Native angle and encoder feedback are required")
        expected=feedback[:,0]*self.slope+self.intercept
        if np.max(np.abs(expected-feedback[:,1]))>2:
            raise ValueError("Firmware angle mapping changed; re-export geometry before control")
        return feedback[:,1]/10

    def pose(self,state):
        return forward(self.angles(state),self.parameters)

    def pulses(self,angles):
        return np.rint((np.asarray(angles)*10-self.intercept)/self.slope).astype(int)

    def observed_posture(self,state):
        self.angles(state)
        pulses=np.asarray(state['feedback'],float)[:5,0]
        envelope=np.asarray(self.profile['observed_pulse_envelope'],float)[:,:5]
        # One encoder count accommodates stationary quantization, not new poses.
        return bool(np.all(pulses>=envelope[0]-1) and np.all(pulses<=envelope[1]+1))

    def plan(self,state,xyz,model,config):
        if not self.observed_posture(state):
            raise ValueError("Current posture leaves the physically observed calibration joint envelope")
        start=np.asarray(state["feedback"],float)[:,0]
        current=self.angles(state)
        bounds=model.joint_limits(start)
        envelope=np.asarray(self.profile["observed_pulse_envelope"],float)
        failures=[]
        for angles in inverse(xyz,current,self.parameters):
            target=self.pulses(angles)
            # Angle feedback is quantized independently of encoder feedback.
            # Cartesian translation must not re-quantize roll or gripper commands.
            target[4:]=start[4:].astype(int)
            try:
                if np.any(target[:5]<envelope[0,:5]) or np.any(target[:5]>envelope[1,:5]):
                    raise ValueError("Target leaves the physically observed calibration joint envelope")
                if np.max(np.abs(angles[:5]-current[:5]))>12:
                    raise ValueError("Native joint change exceeds 12 degrees in one observed step")
                model.check_path(start,target,bounds)
                # Check true native TCP height throughout the same pulse interpolation.
                floor=config.get("table_z_m")
                if floor is not None:
                    count=max(2,int(np.ceil(np.max(np.abs(target-start))/8)))
                    for fraction in np.linspace(0,1,count+1):
                        q=((start+fraction*(target-start))*self.slope+self.intercept)/10
                        if forward(q,self.parameters)[2,3]<floor+config.get("minimum_tcp_clearance_m",.01):
                            raise ValueError("Native TCP path violates the measured table clearance")
                return {"positions":target.tolist(),"angles_for_console_deg":[model.angle(i,int(p)) for i,p in enumerate(target)],
                        "native_angles_deg":angles.tolist(),"native_xyz_m":list(xyz),
                        "native_pitch_deg":float(current[1:4].sum()),"model":"verified firmware geometry",
                        "vendor_joint_path_checked":True,"calibration_joint_envelope_checked":True}
            except ValueError as exc:
                failures.append(str(exc))
        raise ValueError("No checked native IK path: "+"; ".join(failures))
