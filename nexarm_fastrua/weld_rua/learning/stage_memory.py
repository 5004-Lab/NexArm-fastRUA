"""Transfer primitive occupancy and transitions from training paths, using a causal query."""

import numpy as np

from ..experience.kinematics import infer, measure
from .phase_memory import PhaseMemory
from .state_retrieval import coordinate_frame, prefix

# Guide layout: xy, eight prefix-only channels, twelve graph-only channels.
CONTEXT_END = 10


def stages(delta, limit, last):
    """0 transport, 1 sharp turn, 2 low speed. A stationary interval takes precedence."""
    speed = np.linalg.norm(delta, axis=-1)
    before = np.vstack([last, delta[:-1]])
    denom = speed * np.linalg.norm(before, axis=-1)
    turns = (denom > 1e-10) & ((before * delta).sum(1) < 0.5 * denom)
    return np.where(speed <= limit, 2, turns.astype(int))


def trace(row, future):
    f = coordinate_frame(prefix(row))
    dt = np.diff(row["times"][31:])
    y = (np.asarray(future) - f["last"]) * f["wh"] @ f["rotation"]
    delta = np.diff(np.vstack([np.zeros(2), y]), axis=0)
    labels = stages(delta, dt * f["dwell"], np.diff(f["local"], axis=0)[-1])
    return labels, np.linalg.norm(delta, axis=1) / dt


def prefix_state(obs, hmm, f):
    values, _ = measure(obs)
    z = (values - hmm["center"]) / hmm["scale"]
    gamma = infer(z, tuple(np.array(x) for x in hmm["parameters"]))[0]
    step = np.linalg.norm(np.diff(f["local"], axis=0), axis=1)
    dt = np.median(f["dt"])
    # One unit of step is the observed median speed times the predicted interval.
    unit = f["dwell"] * dt / (0.48 * f["scale"])
    ratio = step / f["dt"] * 0.48 / f["dwell"]
    x = np.c_[gamma, np.log1p(ratio), ratio <= 0.48, np.full(31, unit), np.full(31, dt)]
    return np.vstack([x[0], x])


class StageMemory(PhaseMemory):
    def __init__(self, rows, prior, hmm):
        super().__init__(rows, prior, hmm)
        flow = {}
        for e in prior["edges"]:
            if e["relation"] == "时序演化":
                m = flow.setdefault(e["code"], np.zeros((4, 4)))
                m[e["i"], e["j"]] = e["mass"]
        self.stages = {}
        for r in rows:
            k = r["code"]
            counts = flow[k]
            if not np.allclose(counts, r["motion"]["transitions"]):
                raise ValueError("Graph transition record mismatch")
            smooth = counts + np.asarray(hmm["parameters"][1])
            matrix = smooth / smooth.sum(1, keepdims=True)
            labels, speed = trace(r, r["xy"][32:])
            median = coordinate_frame(prefix(r))["dwell"] / 0.48
            attr = np.c_[
                np.asarray(r["motion"]["posterior"])[31:],
                np.eye(3)[labels],
                np.log1p(speed / median),
            ]
            if attr.shape != (32, 8) or not np.isfinite(attr).all():
                raise ValueError("Invalid training stages")
            self.stages[k] = (matrix, attr)
        self.no_state = False

    def query(self, obs, arm, seed):
        rec = super().query(obs, arm, seed)
        ctx = prefix_state(obs, self.hmm, rec["frame"])
        rec["guide"] = np.c_[
            rec["guide"], ctx, self.forecast(ctx[-1, :4], rec["trace"])
        ]
        return rec

    def forecast(self, posterior, paths):
        # Propagate the observed hidden state through each retrieved graph separately.
        result = np.zeros((32, 12))
        if self.no_state:
            return result
        for p in paths:
            transition, attr = self.stages[p["path"]]
            state = posterior
            chain = []
            for _ in range(32):
                state = state @ transition
                chain.append(state)
            result += p["weight"] * np.c_[chain, attr]
        return result
