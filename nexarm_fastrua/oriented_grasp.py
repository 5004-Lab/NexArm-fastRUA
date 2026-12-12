"""Shape-based grasp frame in the NexArm base coordinate system."""
import numpy as np

from .native_kinematics import forward


def oriented_contact(points, grasp, table_z, clearance):
    """Find an interior cross-section with support on both sides of the long axis."""
    top = float(np.percentile(points[:, 2], 95))
    surface = points[points[:, 2] >= max(table_z + .002, top - .016)]
    if len(surface) < 30:
        return grasp
    origin = np.median(surface[:, :2], axis=0)
    xy = surface[:, :2] - origin
    # Refit without the outermost samples so stray depth pixels do not steer J5.
    keep = np.ones(len(xy), bool)
    for _ in range(2):
        values, basis = np.linalg.eigh(np.cov(xy[keep].T))
        if values[-1] < 4 * values[0] or values[-1] < 1.e-5:
            return grasp
        axis = basis[:, -1]
        normal = np.array([-axis[1], axis[0]])
        along, across = xy @ axis, xy @ normal
        lo, hi = np.percentile(along, (2, 98))
        left, right = np.percentile(across, (3, 97))
        keep = (along >= lo) & (along <= hi) & (across >= left) & (across <= right)
        if keep.sum() < 24:
            return grasp
    length = hi - lo
    if length < 2 * (right - left) or top - table_z > length:
        return grasp
    # Respect a previously measured contact patch, even on a nonuniform part.
    center = (lo + hi) / 2
    if grasp is not None:
        center = float(np.clip((np.asarray(grasp['grasp_xyz'][:2]) - origin) @ axis, lo, hi))
    best = None
    for shift in (0, -.09, .09, -.18, .18):
        s = center + shift * length
        half = min(.009, .12 * length)
        section = (abs(along - s) <= half) & keep
        if section.sum() < 12 or np.ptp(along[section]) < half:
            continue
        a, b = np.percentile(across[section], (5, 95))
        width = b - a
        middle = (a + b) / 2
        if width < .001 or np.min(abs(across[section] - middle)) > width * .25:
            continue
        contact_top = float(np.percentile(surface[section, 2], 85))
        floor = table_z + clearance
        if grasp is not None:
            floor = max(floor, grasp['grasp_z_window_m'][0])
        ceiling = contact_top - .002
        if ceiling - floor < .0005:
            continue
        score = min(width, .025) - abs(shift) * .024
        if best is None or score > best[0]:
            best = (score, origin + s*axis + middle*normal, width, contact_top, floor, ceiling, int(section.sum()))
    if best is None:
        return grasp
    _, contact, width, z_top, floor, ceiling, count = best
    # A shallow object needs the fingers below its crown, within the measured clearance.
    margin = min(.002, .5*(ceiling-floor))
    z = float(np.clip(table_z + .52 * (z_top - table_z), floor + margin, ceiling))
    if grasp is not None and z_top - table_z > .035:
        z = float(np.clip(grasp['grasp_xyz'][2], floor + .0005, ceiling))
    return dict(grasp or {}, grasp_xyz=[*contact.tolist(), z], top_z=z_top,
                grasp_z_window_m=[floor, ceiling], grasp_samples=count,
                tilt_deg=(grasp or {}).get('tilt_deg'), axis_xy=axis.tolist(),
                length_m=float(length), width_m=float(width))


def roll_options(native, state, point, pitch, axis):
    """J5 rotates about local X. Local Y is the physical jaw closing direction."""
    current = native.angles(state)
    q = current.copy()
    q[0] = -np.degrees(np.arctan2(point[1], point[0]))
    q[3] = pitch - q[1] - q[2]
    q[4] = 0.
    y, z = forward(q, native.parameters)[:2, 1:3].T
    # Solve axis dot (y*cos(q5) - z*sin(q5)) = 0, modulo half a turn.
    roll = np.degrees(np.arctan2(np.dot(axis, y), np.dot(axis, z)))
    for candidate in sorted(roll + 180*np.arange(-2, 3), key=lambda x: abs(x-current[4])):
        q[4] = candidate
        pulse = int(native.pulses(q)[4])
        if 0 <= pulse <= 4095:
            yield pulse


def contact_errors(native, state, contact):
    axis = np.array(contact['axis_xy'])
    jaw = native.pose(state)[:2, 1]
    cosine = np.dot(axis, jaw) / max(np.linalg.norm(jaw), 1.e-8)
    angle = float(np.degrees(np.arcsin(min(1., abs(cosine)))))
    delta = np.asarray(state['tcp'])/1000 - contact['grasp_xyz']
    transverse = abs(float(delta[:2] @ np.array([-axis[1], axis[0]])))
    return angle, transverse, abs(float(delta[:2] @ axis))
