"""Documented FK/geometry queries through the running console's serial owner.

No motion, mode, torque or parameter-write opcode is accepted. This diagnostic
is never registered as an agent tool. The console remains the only serial reader.
"""
import os
from pathlib import Path
import struct
import time

import httpx


class FirmwareReader:
    def __init__(self,url="http://127.0.0.1:8765"):
        from urllib.parse import urlsplit
        if urlsplit(url).hostname not in ("127.0.0.1","localhost"):
            raise ValueError("Firmware audit must run on the robot's local loopback console")
        self.http=httpx.Client(base_url=url,timeout=5,trust_env=False)

    def get(self,path):
        r=self.http.get(path);r.raise_for_status();return r.json()

    def query(self,command,payload=b''):
        servo_setting=command in (60,71,75) and len(payload)==1 and 1<=payload[0]<=6
        if not ((command==6 and len(payload)==12) or (command in (64,66) and not payload) or servo_setting):
            raise ValueError("Only documented no-motion FK, geometry and servo setting reads are permitted")
        raw=self._exchange(255,command,payload,lambda f:f[2] in (255,90) and f[4]==command
                          and (not servo_setting or f[5:6]==payload))
        return raw[5:-1]

    def _exchange(self,device,command,payload,matches,*,allow_bridge=False,timeout=2):
        state=self.get('/api/state')
        if (not state.get('connected') or state.get('moving') or state.get('settling')
                or (state.get('bridge') and not allow_bridge) or state.get('operator_busy')):
            raise RuntimeError("Wait for an idle native-mode console with no active operator")
        cursor=self.get('/api/logs')['cursor']
        paths=[]
        serial_path=os.path.realpath(state['port'])
        for pid in Path('/proc').iterdir():
            if not pid.name.isdigit():continue
            try:
                commandline=(pid/'cmdline').read_bytes()
                if b'-m\x00nexarm.server\x00' not in commandline and b'run_calibrated_console.py' not in commandline:continue
                for fd in (pid/'fd').iterdir():
                    try:
                        if os.readlink(fd)==serial_path:paths.append(fd)
                    except OSError:pass
            except (OSError,PermissionError):pass
        if len(paths)!=1:raise RuntimeError("Could not identify one existing console serial owner")
        body=bytes([device,len(payload)+2,command])+payload
        packet=b'\xff\xff'+body+bytes([(~sum(body))&255])
        descriptor=os.open(str(paths[0]),os.O_WRONLY|os.O_NOCTTY)
        try:
            if os.write(descriptor,packet)!=len(packet):raise RuntimeError("Incomplete no-motion query write")
        finally:os.close(descriptor)
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            time.sleep(.08)
            logs=self.get('/api/logs?after='+str(cursor));cursor=logs['cursor']
            for entry in logs['entries']:
                text=entry[-1]
                if not text.startswith('[RX] '):continue
                raw=bytes.fromhex(text[5:])
                if len(raw)>=6 and sum(raw[2:])&255==255 and matches(raw):
                    return raw
        raise TimeoutError(f"No response to no-motion firmware query {command}")

    def servo_settings(self,axis):
        fields=((60,'pid','<BBBBH'),(71,'overload','<BBB'),(75,'max_torque','<BH'))
        result={}
        for command,name,layout in fields:
            try:
                reply=self.query(command,bytes([axis]))
            except TimeoutError:
                result[name]=None
                continue
            size=struct.calcsize(layout)
            result[name]=list(struct.unpack(layout,reply[:size]))[1:] if len(reply)>=size else None
            if name=='overload' and len(reply)>size:
                result[name].append(reply[size])
        return result

    def servo_status(self,axis):
        if not 1<=axis<=6:
            raise ValueError("Choose a NexArm servo ID from 1 to 6")
        # Use the manufacturer's read-only HX status block at registers 56–70.
        frame=self._exchange(axis,2,bytes([56,15]),lambda f:f[2]==axis and len(f)==21,
                            allow_bridge=True,timeout=.7)
        position,speed,load,voltage,temperature=struct.unpack_from('<HHHBB',frame,5)
        return {'id':axis,'status_byte':frame[4],'position':position,'speed_raw':speed,'load_raw':load,
                'voltage_v':voltage/10,'temperature_c':temperature,'current_raw':struct.unpack_from('<H',frame,18)[0]}

    def close(self):self.http.close()
