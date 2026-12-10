"""Official LIBERO server with frame capture inside its physics process."""
from pathlib import Path
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua.sim_stream import install
install(os.environ['NEXARM_SIM_STREAM_DIR'])
from rua_harness.benches.libero.server import Server
from rua_harness.benches.armserver import main
main(sys.argv[1:],Server())
