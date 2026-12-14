"""Synchronise retrieved transverse motion to the last observed phase."""

from dataclasses import dataclass

import numpy as np

from .teaching_memory import TeachingMemory


@dataclass(frozen=True)
class Wave:
    hz: float
    phase: float
    amplitude: float
    confidence: float


def fit_wave(times, lateral):
    """Fit trend + cosine on actual timestamps. Time zero is the join."""
    t = np.asarray(times, dtype=float)
    y = np.asarray(lateral, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 8
        or y.shape != t.shape
        or not np.isfinite(t).all()
        or not np.isfinite(y).all()
        or np.min(np.diff(t)) <= 0
    ):
        raise ValueError("Invalid phase observations")
    duration = t[-1] - t[0]
    u = t / duration
    trend = np.column_stack([np.ones_like(u), u])
    detrend = np.eye(len(t)) - trend @ np.linalg.pinv(trend)
    resid = detrend @ y
    energy = resid @ resid
    if energy < 1e-9:
        return Wave(0.0, 0.0, 0.0, 0.0)
    # Estimate frequency without forcing an integer number of cycles per window.
    cycles = np.arange(0.875, 5.01, 1 / 16)
    angle = 2 * np.pi * cycles[:, None] * u
    basis = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    design = detrend @ basis
    coeff = np.linalg.pinv(design) @ resid
    error = design @ coeff[:, :, None] - resid[None, :, None]
    fit = 1 - (error[:, :, 0] ** 2).sum(axis=1) / energy
    i = int(fit.argmax())
    a, b = coeff[i]
    amp = np.hypot(a, b)
    confidence = np.clip((fit[i] - 0.26) / 0.52, 0.0, 1.0) * np.clip(
        (amp - 0.045) / 0.16, 0.0, 1.0
    )
    # A trend or a single unconfirmed sweep cannot determine the next turn.
    if i == 0 or i == len(cycles) - 1:
        confidence = 0.0
    return Wave(
        float(cycles[i] / duration),
        float(np.arctan2(-b, a)),
        float(amp),
        float(confidence),
    )


def align(query, donor, seconds, enabled=True):
    """Compare phase rotation at matched cadence, support and donor amplitude."""
    t = np.asarray(seconds)
    shift = float(np.angle(np.exp(1j * (query.phase - donor.phase))))
    conf = np.sqrt(query.confidence * donor.confidence)
    if conf == 0:
        return np.zeros_like(t, dtype=float), shift, 0.0
    ratio = np.log(donor.hz / query.hz)
    confidence = conf * np.exp(-0.5 * (ratio / 0.62) ** 2)
    # Match cycle duration to the observed cadence; amplitude is supplied by
    # the training demonstration and clipped relative to the observed motion.
    amplitude = np.clip(donor.amplitude, 0.45 * query.amplitude, 1.65 * query.amplitude)
    phase = donor.phase + (shift if enabled else 0.0)
    path = amplitude * (np.cos(2 * np.pi * query.hz * t + phase) - np.cos(phase))
    return path * confidence, shift, float(confidence)


class PhaseMemory(TeachingMemory):
    def __init__(self, rows, prior, hmm, *, aligned=True):
        super().__init__(rows, prior, hmm)
        self.aligned = aligned
        self.pool = {}
        for j, r in enumerate(rows):
            t = np.r_[0.0, np.cumsum(np.diff(r["times"][31:]))]
            self.pool[r["code"]] = fit_wave(t, np.r_[0.0, self.templates[j, :, 1]])

    def query(self, obs, arm, seed):
        q = super().query(obs, arm, seed)
        if arm == "none":
            return q
        f = q["frame"]
        t = np.r_[0.0, np.cumsum(f["dt"])]
        query = fit_wave(t - t[-1], f["local"][:, 1] / f["scale"])
        # Only the sampling interval of the measured prefix is available.
        horizon = np.arange(1, 33) * np.median(f["dt"])
        guide = q["guide"]
        guide[:, 1] = 0.0
        guide[:, 0] *= 0.20
        for item in q["trace"]:
            donor = self.pool[item["path"]]
            y, shift, confidence = align(query, donor, horizon, self.aligned)
            guide[:, 1] += item["weight"] * y
            item["phase"] = {
                "queryHz": query.hz,
                "donorHz": donor.hz,
                "queryRad": query.phase,
                "donorRad": donor.phase,
                "shiftRad": shift if self.aligned else 0.0,
                "gain": confidence,
            }
        return q
