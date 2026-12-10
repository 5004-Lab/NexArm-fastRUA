"""Preserve actual installed parameters and no-motion FK responses for each sample."""
import argparse
import json
from pathlib import Path
import struct

from nexarm_fastrua.firmware_readonly import FirmwareReader
from nexarm_fastrua.native_kinematics import forward
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--samples",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    reader=FirmwareReader()
    try:
        raw=reader.query(64)
        if len(raw)!=36:raise ValueError("Unexpected firmware geometry reply")
        parameters=list(struct.unpack('<9f',raw))
        (output/'parameters-audit.json').write_text(json.dumps({"64":{"kinematics_params":parameters,"hex":raw.hex()}},indent=2))
        records=json.loads(Path(args.samples).read_text());audit=[]
        for i,r in enumerate(records):
            angles=[x[1] for x in r['feedback']]
            data=reader.query(6,struct.pack('<6h',*angles))
            if len(data)<12:raise ValueError("Unexpected firmware FK reply")
            actual=list(struct.unpack('<6h',data[:12]))
            predicted=forward(np.asarray(angles)/10,parameters)[:3,3]*1000
            audit.append({"sample":i,"native_angles_deci_deg":angles,"firmware_fk_raw":actual,
                          "predicted_xyz_mm":predicted.tolist(),"max_coordinate_error_mm":float(np.max(np.abs(predicted-actual[:3])))})
        (output/'fk-validation.json').write_text(json.dumps(audit,indent=2))
        print('No-motion FK checks:',len(audit),'max coordinate error mm:',max(x['max_coordinate_error_mm'] for x in audit))
    finally:reader.close()


if __name__=='__main__':main()
