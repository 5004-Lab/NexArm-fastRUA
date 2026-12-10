import sys
import pytest

from nexarm_fastrua import enable_upstream


@pytest.mark.skipif(sys.platform != "linux", reason="Upstream sandbox uses Linux Landlock/seccomp")
def test_persistent_sandbox_routes_robot_calls_without_network(tmp_path):
    enable_upstream()
    from rua_harness.kernel.host import Kernel
    seen = []

    def dispatch(name, args, kwargs):
        seen.append(name)
        return {"power_ok": False, "motion_executed": False}

    kernel = Kernel(tmp_path/"workspace", dispatch, cpu_s=5, idle_s=10, total_s=20)
    try:
        first = kernel.run("x = 40\nprint(robot.state())")
        assert first.error is None
        assert seen == ["state"]
        assert "False" in first.output
        second = kernel.run("print(x+2)")
        assert second.error is None and "42" in second.output
        blocked = kernel.run("import socket\nsocket.socket()")
        assert blocked.error is not None
    finally:
        kernel.close()
