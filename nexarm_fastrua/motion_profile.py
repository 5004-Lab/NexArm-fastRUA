"""Shared position clock for six-axis, feedback-paced bridge moves."""
import math


def displacement(t, distance, speed):
    """Integrate a smoothstep velocity ramp, scaled down for short moves."""
    if distance <= 0:
        return 0., 'hold'
    ramp = min(.38, math.sqrt(distance * .38 / speed))
    peak = min(float(speed), distance / ramp)
    end = distance / peak + ramp

    def entry(seconds):
        u = seconds / ramp
        return peak * ramp * u**3 * (1. - .5*u)

    if t >= end:
        return float(distance), 'hold'
    if t < ramp:
        return entry(max(0., t)), 'rise'
    if t > end - ramp:
        return distance - entry(end - t), 'fall'
    return peak * (t - .5*ramp), 'cruise'


def advance(motion, now, span, speed, ceiling):
    """Pause virtual time behind a slow axis. Never repay a late packet with a jump."""
    elapsed = motion.get('profile_elapsed', 0.)
    last = motion.get('profile_at')
    dt = .055 if last is None else min(.09, max(0., now-last))
    limit = max(motion['cursor'], min(span, ceiling*span))
    candidate = elapsed + dt
    cursor, phase = displacement(candidate, span, speed)
    if cursor > limit:
        low, high = elapsed, candidate
        for _ in range(12):
            mid = (low + high) / 2
            if displacement(mid, span, speed)[0] <= limit:
                low = mid
            else:
                high = mid
        candidate, phase = low, 'limited'
        cursor = displacement(candidate, span, speed)[0]
    motion.update(profile_at=now, profile_elapsed=candidate, profile_phase=phase)
    return max(motion['cursor'], min(limit, cursor))
