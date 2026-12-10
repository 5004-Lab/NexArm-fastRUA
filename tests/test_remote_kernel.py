import base64
import pickle
import platform
import time

import numpy as np
import pytest

from nexarm_fastrua.remote_kernel import CellSession, decode, encode


def test_restricted_rpc_roundtrip_and_no_executable_pickle():
    original = {"image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3), "xyz": (.1, .2, .3)}
    value = decode(encode(original))
    assert np.array_equal(value["image"], original["image"])
    assert value["xyz"] == original["xyz"]

    class Untrusted:
        def __reduce__(self):
            return eval, ("1+2",)

    with pytest.raises(pickle.UnpicklingError, match="may not send"):
        decode(base64.b64encode(pickle.dumps(Untrusted())).decode())


@pytest.mark.skipif(platform.system() != "Linux" or platform.machine() != "x86_64", reason="Requires x86 Linux OS isolation")
def test_gpu_cell_session_roundtrip_and_persistent_proxy_properties(tmp_path):
    session = CellSession(tmp_path)
    try:
        assert "landlock ABI" in session.kernel.sandbox_note
        session.start_run("x = 41\nprint(robot.task)\nprint(robot.state())")
        calls = []
        deadline = time.monotonic()+10
        while time.monotonic() < deadline:
            message = session.poll()
            if message["kind"] == "call":
                args, kwargs = decode(message["payload"])
                assert args == () and kwargs == {}
                calls.append(message["name"])
                session.reply({"call_id": message["call_id"], "payload": encode({"read_only": True})})
            elif message["kind"] == "done":
                assert message["result"]["error"] is None
                break
            elif message["kind"] == "error":
                pytest.fail(message["error"])
            time.sleep(.01)
        else:
            pytest.fail("Remote cell did not complete")
        assert calls == ["task", "state"]
        session.start_run("print(x+1)")
        while session.poll()["kind"] == "running":
            assert time.monotonic() < deadline
            time.sleep(.01)
        assert "42" in session.poll()["result"]["output"]
    finally:
        session.close()
