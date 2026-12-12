"""Cold, fixture-local geometric transfer. This module has no motion interface.

Spatial input is mandatory. A 2D arc proxy can never be turned into a 3D label.
The UR5 values below are the nominal UR5 (not UR5e) DH table in millimetres.
"""

from __future__ import annotations

import numpy as np

from ...native_kinematics import forward, inverse
from ...weld_geometry import Fixture, unit

NX_GEOMETRY = [110.45, 225.0, 36.97, 145.0, 0.0, 130.23, 0.0, 50.0, 70.5]
UR_A = np.array([0.0, -425.0, -392.25, 0.0, 0.0, 0.0])
UR_D = np.array([89.159, 0.0, 0.0, 109.15, 94.65, 82.3])
UR_ALPHA = np.pi / 2 * np.array([1, 0, 0, 1, -1, 0])
# Illustrative fixture origins, not hand-eye calibration or control parameters.
ORIGINS = {"NexArm": [224.0, 0.0, 150.0], "UR5": [-418.0, -152.0, 251.0]}


def frame(s, geometry, length):
    """Return root, tangent, lateral, normal and the discretized workpiece.

    Curved targets use a synthetic fixture of the specified arclength.
    Unlike a time-index lookup, s is the *predicted* arclength fraction.
    """
    if not np.isfinite(length) or length <= 0:
        raise ValueError("无效工件尺度")
    s = np.asarray(s, dtype=float)
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("无效弧长")
    name = {"straight": "butt", "arc": "butt", "s_curve": "butt"}.get(geometry, geometry)
    fixture = Fixture({"joint": name, "length": length, "speed": 1.0, "gap": 0.0})
    if geometry in ("arc", "s_curve"):
        # A planar curved marking on the flat workpiece. Arc length, not X,
        # determines progress. Endpoint overrun is extrapolated along the tangent.
        u = np.linspace(0.0, 1.0, 2001)
        y = 0.17 * np.sin(np.pi * u) if geometry == "arc" else 0.075 * np.sin(2 * np.pi * u)
        xy = np.column_stack((u - 0.5, y - 0.5 * (y.min() + y.max()), u * 0))
        arc = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
        root = xy * (length / arc[-1])
        tangent = unit(np.gradient(root, axis=0))
        normal = np.broadcast_to([0.0, 0.0, 1.0], root.shape)
        grid = arc / arc[-1]
    else:
        grid = fixture.s / length
        root, tangent, normal = fixture.root, fixture.tangent, fixture.normal

    def sample(x):
        return np.column_stack([np.interp(s, grid, v) for v in x.T])

    t = unit(sample(tangent))
    b = unit(np.cross(sample(normal), t))
    n = np.cross(t, b)
    p = sample(root) + length * (s - s.clip(0.0, 1.0))[:, None] * t
    return p, t, b, n, fixture


def retarget(q, geometry, length, mask):
    q = np.asarray(q, dtype=float)
    if (
        q.ndim != 2
        or q.shape[1] != 5
        or len(q) < 2
        or len(mask) != 5
        or not all(mask[:3])
        or not np.isfinite(q).all()
    ):
        raise ValueError("缺少可标定的三维轨迹")
    root, tangent, side, normal, fixture = frame(q[:, 0], geometry, length)
    tip = root + float(length) * (q[:, 1:2] * side + q[:, 2:3] * normal)
    axis, hits = None, None
    if all(mask[3:]):
        if np.max(np.abs(q[:, 3:])) >= np.pi / 2:
            raise ValueError("当前轴角超出局部正向图的定义域")
        axis = unit(normal + np.tan(q[:, 3:4]) * side + np.tan(q[:, 4:5]) * tangent)
        hits = np.flatnonzero(fixture.touches(tip, axis)).tolist()
    return {
        "xyz_mm": tip.round(6).tolist(),
        "root_mm": root.round(6).tolist(),
        "axis": None if axis is None else axis.round(7).tolist(),
        "probe_hits": hits,
    }


def ur_position(theta):
    """Nominal flange translation and geometric Jacobian (mm/rad)."""
    tr = np.eye(4)
    pivots = []
    axes = []
    for a, d, alpha, t in zip(UR_A, UR_D, UR_ALPHA, theta):
        pivots.append(tr[:3, 3])
        axes.append(tr[:3, 2])
        c, s, u, v = np.cos(t), np.sin(t), np.cos(alpha), np.sin(alpha)
        tr = tr @ np.array(
            [[c, -s * u, s * v, a * c], [s, c * u, -c * v, a * s], [0.0, v, u, d], [0.0, 0.0, 0.0, 1.0]]
        )
    xyz = tr[:3, 3]
    return xyz, np.cross(axes, xyz - pivots).T


def screening(points):
    """Position-only round trip. No joint commands, calibrated tools or collision verdicts."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 1 or not np.isfinite(p).all():
        raise ValueError("无效局部坐标")
    result = {}
    for name, offset in ORIGINS.items():
        residual = []
        nx = np.array([0.0, 80.0, -80.0, -60.0, 0.0, 0.0])
        u = np.array([0.0, -1.4, 1.65, -1.82, -1.57, 0.0])
        for target in p + offset:
            if name == "NexArm":
                try:
                    candidates = inverse(target / 1000.0, nx, NX_GEOMETRY)
                except ValueError:
                    candidates = []
                if not candidates:
                    residual.append(None)
                    continue
                nx = candidates[0]
                computed = forward(nx, NX_GEOMETRY)[:3, 3] * 1000
            else:
                for _ in range(32):
                    xyz, jac = ur_position(u)
                    delta = target - xyz
                    if np.linalg.norm(delta) < 1.0e-4:
                        break
                    u += (jac.T @ np.linalg.solve(jac @ jac.T + np.eye(3) * 0.05, delta)).clip(
                        -0.18, 0.18
                    )
                computed = ur_position(u)[0]
            residual.append(float(np.linalg.norm(target - computed)))
        solved = [d for d in residual if d is not None and d < 0.01]
        result[name] = {
            "origin_mm": offset,
            "solved": len(solved),
            "samples": len(p),
            "max_solved_error_mm": max(solved, default=None),
            "scope": "position_only_nominal_no_tool",
        }
    return result
