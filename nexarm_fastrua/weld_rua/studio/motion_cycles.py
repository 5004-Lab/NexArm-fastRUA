"""Local oscillation evidence for weak drift, short windows and speed changes."""

import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, periodogram


def _extrema(t, y, prominence):
    step = np.median(np.diff(t))
    events = []
    for sign in (1, -1):
        for p in find_peaks(
            y * sign, prominence=prominence, distance=max(1, 0.30 / step)
        )[0]:
            events.append((int(p), sign))
    turns = []
    for i, sign in sorted(events):
        if turns and turns[-1][1] == sign:
            if sign * y[i] > sign * y[turns[-1][0]]:
                turns[-1] = (i, sign)
        elif not turns or t[i] - t[turns[-1][0]] >= 0.135:
            turns.append((i, sign))
    return np.array([i for i, _ in turns], int)


def _bouts(t, y, turns):
    # Intervals must alternate and repeat in both amplitude and time.
    # Split at rate changes rather than discarding an entire nonstationary shot.
    if len(turns) < 3:
        return
    dt = np.diff(t[turns])
    dy = np.abs(np.diff(y[turns]))
    period = dt[:-1] + dt[1:]
    shape = np.minimum(dt[:-1], dt[1:]) / period
    valid = (
        (period >= 0.44)
        & (shape > 0.16)
        & (np.minimum(dy[:-1], dy[1:]) > 0.32 * np.maximum(dy[:-1], dy[1:]))
    )
    for left in range(len(valid)):
        if not valid[left]:
            continue
        right = left + 1
        while right < len(valid) and valid[right]:
            p = period[left : right + 1]
            if p.max() > 1.85 * p.min() or np.std(p) > 0.26 * np.mean(p):
                break
            right += 1
        if right - left < 2:
            continue
        idx = turns[left : right + 2]
        span = t[idx[-1]] - t[idx[0]]
        p = period[left:right]
        if span < max(1.35, 0.25 * np.ptp(t)):
            continue
        # Correlation only across actually observed overlapping cycles.
        phase = []
        for a, b in itertools.pairwise(idx):
            phase.append(np.interp(np.linspace(t[a], t[b], 12), t, y))
        phase = np.array(phase)
        err = np.median(np.abs(phase[2:] - phase[:-2])) / np.median(
            dy[left : right + 1]
        )
        if err > 0.32:
            continue
        yield idx, span / np.ptp(t), float(err), float(np.std(p) / np.mean(p))


def fundamental(t, xy, noise):
    """Resolve slow excursions whose return stroke produces a second harmonic.

    A spectral peak proposes a period and direction only. Require extrema
    in the measured displacement, never synthesize a sinusoidal path.
    """
    step = np.median(np.diff(t))
    highpass = xy - gaussian_filter1d(xy, 1.55 / step, axis=0)
    freq, power = periodogram(
        highpass, fs=1 / step, axis=0, window="hann", nfft=max(len(t), 2048)
    )
    energy = power.sum(axis=1)
    peaks = find_peaks(energy)[0]
    peaks = peaks[(freq[peaks] * np.ptp(t) >= 2.8) & (freq[peaks] <= 2.2)]
    if not len(peaks) or not energy.sum():
        return
    # Favor repeated energy over one isolated, low-frequency camera sweep.
    top = max(peaks, key=lambda p: energy[p] * min(1, freq[p] * np.ptp(t) / 6))
    half = [
        p
        for p in peaks
        if abs(2 * freq[p] / freq[top] - 1) < 0.10 and energy[p] > 0.8 * energy[top]
    ]
    if half:
        top = max(half, key=lambda p: energy[p])
    period = 1 / freq[top]
    strength = (
        energy[abs(freq - freq[top]) < max(0.09 * freq[top], 1.1 / np.ptp(t))].sum()
        / energy.sum()
    )
    if strength < 0.22:
        return
    a = np.exp(2j * np.pi * freq[top] * t) @ (highpass * np.hanning(len(t))[:, None])
    v = np.linalg.svd(np.stack([a.real, a.imag]), full_matrices=False)[2][0]
    y = xy @ v
    detrended = gaussian_filter1d(y, 0.065 * period / step) - gaussian_filter1d(
        y, 0.32 * period / step
    )
    width = np.ptp(np.percentile(detrended, [5, 95]))
    if width < max(3, 4 * noise):
        return
    idx = _extrema(t, detrended, max(0.25 * width, 2 * noise))
    if len(idx) < 5:
        return
    periods = t[idx[2:]] - t[idx[:-2]]
    close = abs(periods - period) < 0.32 * period
    if close.mean() < 0.65:
        return
    axis = np.array([v[1], -v[0]])
    return axis, t[idx], {"spectral_period": period, "spectral_fraction": strength}


def estimate(t, xy, noise):
    """Separate slow camera drift from repeated transverse motion.

    Search only time scales, independent of language. Turning points select
    intervals; physical feature measurements use the original smoothed path.
    """
    step = np.median(np.diff(t))
    best = None
    for scale in (0.28, 0.60, 1.20):
        residual = xy - gaussian_filter1d(xy, scale / step, axis=0, mode="nearest")
        axes = np.linalg.svd(residual, full_matrices=False)[2]
        for v in axes:
            y = residual @ v
            width = np.ptp(np.percentile(y, [5, 95]))
            if width < max(3, 4 * noise):
                continue
            turns = _extrema(t, y, max(0.24 * width, 2.4 * noise, 1.35))
            for idx, coverage, err, spread in _bouts(t, y, turns):
                amp = np.median(abs(np.diff(y[idx])))
                if amp < max(3.0, 4 * noise):
                    continue
                score = (
                    coverage
                    * (1 - err)
                    * (1 - spread)
                    * np.log1p(amp / max(0.7, noise))
                    * min(1, (len(idx) - 1) / 4)
                )
                if best is None or score > best[0]:
                    best = (score, v, idx, coverage, err, spread, scale)
    if not best:
        return
    score, v, idx, coverage, err, spread, scale = best
    axis = np.array([v[1], -v[0]])
    if (t - t.mean()) @ xy @ axis < 0:
        axis = -axis
    return (
        axis,
        idx.tolist(),
        {
            "repeat_error": err,
            "cycle_fraction": coverage,
            "period_cv": spread,
            "drift_scale": scale,
            "repeat_score": score,
        },
    )
