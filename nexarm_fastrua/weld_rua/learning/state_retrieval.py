"""Causal query construction and train-only operation memory, in diagonal units."""

from collections import defaultdict

import numpy as np

from ..experience.kinematics import infer, measure

RELATIONS = ("手法归属", "处于", "体现", "意图假设", "节律特征", "涉及")
ARMS = ("real", "shuffled", "none")


def prefix(row):
    return {
        "code": row["code"],
        "sha256": row["sha256"],
        "xy": row["xy"][:32],
        "times": row["times"][:32],
        "width": row["width"],
        "height": row["height"],
    }


def coordinate_frame(observed):
    xy = np.asarray(observed["xy"], float)
    t = np.asarray(observed["times"], float)
    wh = np.array([observed["width"], observed["height"]], float)
    if (
        xy.shape != (32, 2)
        or t.shape != (32,)
        or not np.isfinite(xy).all()
        or not np.isfinite(t).all()
        or np.min(np.diff(t)) <= 0
        or min(wh) <= 0
    ):
        raise ValueError("Expected only 32 observed points and increasing times")
    wh /= np.linalg.norm(wh)
    p = (xy - xy[-1]) * wh
    axis = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][0]
    if (p[-4:].mean(0) - p[:4].mean(0)) @ axis < 0:
        axis = -axis
    rotation = np.stack([axis, [-axis[1], axis[0]]], axis=1)
    local = p @ rotation
    scale = max(np.sqrt(np.mean(np.sum((p - p.mean(0)) ** 2, axis=1))), 1e-4)
    dt = np.diff(t)
    speed = np.linalg.norm(np.diff(local, axis=0), axis=1) / dt
    return {
        "local": local,
        "wh": wh,
        "rotation": rotation,
        "last": xy[-1],
        "scale": scale,
        "dt": dt,
        "dwell": max(0.48 * np.median(speed), 1e-4),
        "noise": max(
            0.22
            * np.std(
                np.convolve(np.diff(local[:, 1]) / dt, [0.25, 0.5, 0.25], "valid")
            ),
            1e-5,
        ),
    }


def physical(row, future):
    """Score the 32 subsequent intervals including the prefix/future boundary."""
    f = coordinate_frame(prefix(row))
    delta = ((np.asarray(future) - f["last"]) * f["wh"]) @ f["rotation"]
    if delta.shape != (32, 2) or not np.isfinite(delta).all():
        raise ValueError("Invalid trajectory")
    t = np.asarray(row["times"][31:], float)
    dt = np.diff(t)
    if len(dt) != 32 or np.min(dt) <= 0 or not np.isfinite(dt).all():
        raise ValueError("Invalid evaluation timestamps")
    pos = np.vstack([np.zeros(2), delta])
    # Remove a linear drift before measuring transverse excursion.
    lateral = pos[:, 1] - np.polyval(np.polyfit(t - t[0], pos[:, 1], 1), t - t[0])
    velocity = np.convolve(np.diff(lateral) / dt, [0.25, 0.5, 0.25], "valid")
    sign = np.sign(velocity[np.abs(velocity) > f["noise"]])
    turns = np.sum(sign[1:] != sign[:-1])
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt
    slow = speed <= f["dwell"]
    return {
        "amplitude": float(100 * np.diff(np.percentile(lateral, [25, 75]))[0]),
        "frequency": float(turns / (2 * dt.sum())),
        "dwell": float(dt[slow].sum()),
        "travel": float(100 * (speed @ dt)),
        "signal": (lateral * 100).tolist(),
        "slow": slow.tolist(),
    }


def metrics(row, forecast):
    actual = np.asarray(row["xy"][32:])
    e = np.linalg.norm(actual - np.asarray(forecast), axis=1)
    target, pred = (physical(row, y) for y in (actual, forecast))
    dt = np.diff(np.asarray(row["times"][31:]))
    err = {
        k: abs(pred[k] - target[k])
        for k in ("amplitude", "frequency", "dwell", "travel")
    }
    return dict(
        ade=float(e.mean()),
        fde=float(e[-1]),
        **err,
        slowMismatch=float(
            dt[np.not_equal(target["slow"], pred["slow"])].sum() / dt.sum()
        ),
    )


def state(obs, hmm):
    frame = coordinate_frame(obs)
    vals, m = measure(obs)
    z = (vals - np.array(hmm["center"])) / np.array(hmm["scale"])
    gamma, xi, _ = infer(z, tuple(np.asarray(a) for a in hmm["parameters"]))
    sig = m["signatures"]
    stats = np.array(
        [
            np.log(frame["scale"]),
            np.log(max(np.mean(m["speed"]), 1e-6)),
            sig["linearity"],
            sig["dwell_ratio"],
            sig["osc_freq_hz"],
            sig["lateral_amp"] / frame["scale"],
            sig["speed_cv"],
            np.log(sum(frame["dt"])),
        ]
    )
    distribution = np.r_[gamma.mean(0), gamma[-4:].mean(0), xi.ravel() / xi.sum()]
    return frame, stats, np.sqrt(distribution)


def permute(sources, seed):
    # Derange path destinations within source, keeping exclusions identical.
    rng = np.random.default_rng(seed)
    result = np.arange(len(sources))
    for src in sorted(set(sources)):
        ids = rng.permutation(np.flatnonzero(np.asarray(sources) == src))
        if len(ids) < 2:
            raise ValueError(
                "A within-source derangement needs at least two clips per source"
            )
        result[ids] = np.roll(ids, 1)
    return result


def spectrum(track, seconds):
    # Estimate rhythm after removing a linear trend. Sample 32 uniform times
    # and store the complex spectrum so phase can be supplied by a new query.
    u = np.linspace(0, 1, 32)
    wave = np.interp(u, (seconds - seconds[0]) / (seconds[-1] - seconds[0]), track)
    wave -= np.polyval(np.polyfit(u, wave, 1), u)
    return np.fft.rfft(wave, axis=0)


def rhythm_vector(f, points, dt):
    # The threshold is fixed at the observed median speed for both halves.
    seconds = np.r_[0, np.cumsum(dt)]
    waves = np.stack([spectrum(points[:, i], seconds) for i in range(2)], axis=1)
    lat = np.fft.irfft(waves[:, 1])
    velocity = np.convolve(np.diff(points[:, 1]) / dt, [0.25, 0.5, 0.25], "valid")
    signed = np.sign(velocity[np.abs(velocity) > f["noise"]])
    count = np.count_nonzero(signed[1:] != signed[:-1])
    speed = np.linalg.norm(np.diff(points, axis=0), axis=1) / dt
    attr = np.array(
        [
            np.log(max(np.ptp(np.percentile(lat, [25, 75])), 1e-5)),
            count / (2 * seconds[-1]),
            dt[speed <= f["dwell"]].sum() / seconds[-1],
            np.log(max(speed.mean(), 1e-5)),
        ]
    )
    return attr, waves, seconds[-1]


class Memory:
    def __init__(self, rows, prior, hmm, rhythm=False):
        if not rows or any(r["split"] != "train" for r in rows):
            raise ValueError("Only train rows are allowed")
        self.codes = [r["code"] for r in rows]
        self.sources = [r["sha256"] for r in rows]
        if (
            len(set(self.codes)) != len(rows)
            or set(self.codes) != set(hmm["training"])
            or not all(self.sources)
            or len(set(self.sources)) < 2
        ):
            raise ValueError("Training source mismatch")
        self.hmm = hmm
        names = {n["id"]: n["name"] for n in prior["nodes"]}
        paths = defaultdict(dict)
        topology = defaultdict(lambda: np.zeros((4, 6)))
        for edge in prior["edges"]:
            c, rel = edge["code"], edge["relation"]
            if edge["split"] != "train" or c not in self.codes:
                raise ValueError("Unexpected graph partition")
            if rel in RELATIONS:
                paths[c][rel] = names[edge["target"]]
            if rel == "运动组成":
                topology[c][edge["state"], :2] = [edge["dwell"], edge["travel"]]
            if rel == "时序演化":
                topology[c][edge["i"], 2 + edge["j"]] = edge["mass"]
        self.paths = [paths[c] for c in self.codes]
        if any(not set(RELATIONS).issubset(p) for p in self.paths):
            raise ValueError("Incomplete operation path")
        labels = sorted({(k, v) for p in self.paths for k, v in p.items()})
        sem = np.array([[p[k] == v for k, v in labels] for p in self.paths], float)
        self.semantic = sem @ sem.T / len(RELATIONS)
        topo = np.stack([topology[c] for c in self.codes])
        for sl in (slice(0, 1), slice(1, 2), slice(2, 6)):
            a = topo[:, :, sl]
            a /= np.maximum(a.sum((1, 2), keepdims=True), 1e-10)
        self.flow = np.sqrt(topo[:, :, 2:].reshape(len(rows), -1))
        self.features = np.c_[sem, topo.reshape(len(rows), -1)]
        states = [state(prefix(r), hmm) for r in rows]
        self.keys = np.stack([s[1] for s in states])
        self.spread = np.maximum(self.keys.std(0), 1e-4)
        self.kin = np.stack([s[2] for s in states])
        self.templates = np.stack(
            [
                ((np.asarray(r["xy"][32:]) - f["last"]) * f["wh"])
                @ f["rotation"]
                / f["scale"]
                for r, (f, _, _) in zip(rows, states, strict=True)
            ]
        )
        self.templates = np.clip(self.templates, -4, 4)

        self.rhythm = rhythm
        if rhythm:
            bank = []
            for r, (frame, _, _) in zip(rows, states, strict=True):
                y = ((np.asarray(r["xy"][32:]) - frame["last"]) * frame["wh"]) @ frame[
                    "rotation"
                ]
                bank.append(
                    rhythm_vector(
                        frame, np.vstack([np.zeros(2), y]), np.diff(r["times"][31:])
                    )
                )
            self.attrs = np.stack([a for a, _, _ in bank])
            self.waves = np.stack([np.abs(v) for _, v, _ in bank])
            self.durations = np.array([v for _, _, v in bank])
            self.center = self.attrs.mean(0)
            self.std = np.maximum(self.attrs.std(0), 1e-5)
            self.features = np.c_[self.features, (self.attrs - self.center) / self.std]

    def query(self, obs, arm, seed):
        if arm not in ARMS:
            raise ValueError("Unknown condition")
        frame, stat, kin = state(obs, self.hmm)
        out = {
            "frame": frame,
            "stat": stat,
            "trace": [],
            "graph": np.zeros((3, self.features.shape[1] + 1)),
            "guide": np.zeros((32, 2)),
        }
        if arm == "none":
            return out
        keys = np.flatnonzero(np.asarray(self.sources) != obs["sha256"])
        if len(keys) < 3:
            raise ValueError("Insufficient other-source memory")
        links = permute(self.sources, seed)[keys] if arm == "shuffled" else keys
        # A source-specific observation key points to an entire path bundle.
        # Graph diffusion and value lookup both respect that assignment.
        dist = np.mean(((self.keys[keys] - stat) / self.spread) ** 2, axis=1)
        kin_match = np.sum((self.kin[keys] - kin) ** 2, axis=1) / 3
        logit = -dist - kin_match + self.flow[links] @ kin[8:]
        if self.rhythm:
            attr, waves, seconds = rhythm_vector(frame, frame["local"], frame["dt"])
            # Keys are unchanged in the shuffled arm. The state-to-path mapping
            # is permuted, so rhythm values and relation targets move together.
            logit -= np.mean(((self.attrs[links] - attr) / self.std) ** 2, axis=1)
        base = np.exp(logit - logit.max())
        affinity = self.semantic[np.ix_(links, links)] * (
            self.flow[links] @ self.flow[links].T
        )
        if self.rhythm:
            attrs = self.attrs[links]
            diff = (attrs[:, None, :] - attrs[None, :, :]) / self.std
            affinity *= np.exp(-0.5 * np.mean(diff**2, axis=2))
        vote = 0.7 * base + 0.3 * (affinity @ base) / np.maximum(affinity.sum(1), 1e-9)
        rank = np.argsort(-vote, kind="stable")[:3]
        weights = vote[rank] / vote[rank].sum()
        top = links[rank]
        out["graph"] = np.c_[self.features[top], weights]
        out["guide"] = np.einsum("n,ntc->tc", weights, self.templates[top])
        if self.rhythm:
            # Match time in seconds and borrow spectral power, not absolute
            # screen coordinates. The query supplies phase, including sign.
            bins = np.arange(17)
            energy = np.zeros_like(waves.real)
            for j, w in zip(top, weights, strict=True):
                for axis in range(2):
                    mag = np.interp(
                        bins * self.durations[j] / seconds,
                        bins,
                        self.waves[j, :, axis],
                        right=0.0,
                    )
                    energy[:, axis] += w * mag**2
            phase = waves / np.maximum(np.abs(waves), 1e-10)
            texture = np.fft.irfft(np.sqrt(energy) * phase, axis=0)
            texture -= texture[0] * np.exp(-np.arange(32)[:, None] / 3)
            out["guide"] = np.clip(texture / frame["scale"], -3, 3)
            out["rhythm"] = attr.tolist()
        for i, j, w in zip(keys[rank], top, weights, strict=True):
            out["trace"].append(
                {
                    "key": self.codes[i],
                    "path": self.codes[j],
                    "weight": float(w),
                    "labels": self.paths[j],
                    "rhythm": self.attrs[j].tolist() if self.rhythm else None,
                }
            )
        return out
