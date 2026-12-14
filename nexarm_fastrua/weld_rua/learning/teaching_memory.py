"""Train-only graph lookup with fixed, source-disjoint path permutation."""

import numpy as np

from .state_retrieval import ARMS, Memory, prefix, rhythm_vector, state


def scramble(sources, seed):
    """Fixed bijection of graph destinations that cannot preserve a source."""
    rng = np.random.default_rng(seed)
    ids = np.asarray(sources)
    order = [
        rng.permutation(np.flatnonzero(ids == s))
        for s in rng.permutation(sorted(set(sources)))
    ]
    offset = max(map(len, order))
    if 2 * offset > len(ids):
        raise ValueError("Too few independent training sources")
    index = np.concatenate(order)
    assignment = np.empty_like(index)
    assignment[index] = np.roll(index, rng.integers(offset, len(ids) - offset + 1))
    if np.any(ids == ids[assignment]):
        raise ValueError("A shuffled path retained its source")
    return assignment


class TeachingMemory(Memory):
    def __init__(self, rows, prior, hmm):
        super().__init__(rows, prior, hmm, True)
        self.pre = []
        self.keyspectrum = []
        for row in rows:
            f = state(prefix(row), hmm)[0]
            attr, waves, _ = rhythm_vector(f, f["local"], f["dt"])
            self.pre.append(attr)
            self.keyspectrum.append(waves)
        self.pre = np.stack(self.pre)
        self.std_pre = np.maximum(self.pre.std(0), 0.02)
        changes = (self.attrs - self.pre) / self.std_pre
        self.features = np.c_[self.features, np.clip(changes, -4, 4)]
        self.keyspectrum = np.abs(np.stack(self.keyspectrum))
        self.keyspectrum /= np.maximum(
            np.linalg.norm(self.keyspectrum, axis=1, keepdims=True), 1e-8
        )
        self.index = np.array(self.sources)
        self._maps = {}

    def permutation(self, seed):
        if seed not in self._maps:
            self._maps[seed] = scramble(self.sources, seed)
        return self._maps[seed]

    def query(self, obs, arm, seed):
        if arm not in ARMS:
            raise ValueError(arm)
        f, stat, kin = state(obs, self.hmm)
        attr, wave, _ = rhythm_vector(f, f["local"], f["dt"])
        result = {
            "frame": f,
            "stat": stat,
            "trace": [],
            "graph": np.zeros((3, self.features.shape[1] + 1)),
            "guide": np.zeros((32, 2)),
            "rhythm": attr.tolist(),
        }
        if arm == "none":
            return result
        perm = self.permutation(seed)
        # Exclude both potential destinations before scoring. The real and
        # shuffled runs get the same candidate keys even while fitting.
        ids = np.flatnonzero(
            (self.index != obs["sha256"]) & (self.index[perm] != obs["sha256"])
        )
        if len(ids) < 3:
            raise ValueError("Insufficient cross-video neighbours")

        def distance(keys, x, scale):
            return np.minimum(9, ((keys[ids] - x) / scale) ** 2).mean(axis=1)

        wave = np.abs(wave)
        wave /= np.maximum(np.linalg.norm(wave, axis=0, keepdims=True), 1e-8)
        score = -distance(self.keys, stat, self.spread) - distance(
            self.pre, attr, self.std_pre
        )
        score -= ((self.kin[ids] - kin) ** 2).sum(axis=1) / 3
        score += 0.45 * (self.keyspectrum[ids] * wave).sum(axis=(1, 2))
        shortlist = np.argsort(-score, kind="stable")[:18]
        keys = ids[shortlist]
        linked = perm[keys] if arm == "shuffled" else keys
        # Score by prefix *before* following a path. No matching to donor
        # futures to undo the shuffle. Graph edges only redistribute support.
        base = np.exp(2 * (score[shortlist] - score[shortlist[0]]))
        affinity = self.semantic[np.ix_(linked, linked)] * (
            self.flow[linked] @ self.flow[linked].T
        )
        np.fill_diagonal(affinity, 0)
        votes = 0.78 * base + 0.22 * (affinity @ base) / np.maximum(
            1e-8, affinity.sum(axis=1)
        )
        selected = []
        for j in np.argsort(-votes, kind="stable"):
            if self.index[linked[j]] in {self.index[linked[i]] for i in selected}:
                continue
            selected.append(j)
            if len(selected) == 3:
                break
        if len(selected) < 3:
            raise ValueError("Insufficient distinct neighbours")
        top = linked[selected]
        weights = votes[selected] / votes[selected].sum()
        result["graph"] = np.c_[self.features[top], weights]
        # Retrieve the change from prefix to suffix in local coordinates.
        # The learned gate receives the full reference, including endpoint
        # and low-speed transitions that are lost under phase-only transfer.
        templates = self.templates[top]
        result["guide"] = np.einsum("n,ntc->tc", weights, templates)
        for i, j, w in zip(keys[selected], top, weights, strict=True):
            result["trace"].append(
                {
                    "key": self.codes[i],
                    "path": self.codes[j],
                    "weight": float(w),
                    "labels": self.paths[j],
                    "rhythm": self.attrs[j].tolist(),
                }
            )
        return result
