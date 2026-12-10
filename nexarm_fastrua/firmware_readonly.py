"""Documented FK/geometry queries through the running console's serial owner.

No motion, mode, torque or parameter-write opcode is accepted. This diagnostic
is never registered as an agent tool. The console remains the only serial reader.
"""
import os
from pathlib import Path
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
        if not ((command==6 and len(payload)==12) or (command in (64,66) and not payload)):
            raise ValueError("Only documented no-motion FK/geometry/real-TCP queries 6/64/66 are permitted")
        state=self.get('/api/state')
        if not state.get('connected') or state.get('moving') or state.get('settling') or state.get('bridge') or state.get('operator_busy'):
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
        body=bytes([255,len(payload)+2,command])+payload
        packet=b'\xff\xff'+body+bytes([(~sum(body))&255])
        descriptor=os.open(str(paths[0]),os.O_WRONLY|os.O_NOCTTY)
        try:
            if os.write(descriptor,packet)!=len(packet):raise RuntimeError("Incomplete no-motion query write")
        finally:os.close(descriptor)
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            time.sleep(.08)
            logs=self.get('/api/logs?after='+str(cursor));cursor=logs['cursor']
            for entry in logs['entries']:
                text=entry[-1]
                if not text.startswith('[RX] '):continue
                raw=bytes.fromhex(text[5:])
                if len(raw)>=6 and raw[4]==command and sum(raw[2:])&255==255:return raw[5:-1]
        raise TimeoutError(f"No response to no-motion firmware query {command}")

    def close(self):self.http.close()
