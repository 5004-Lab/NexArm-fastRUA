"""One coherent retrieved residual per direct output instead of averaging different phases."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..files import save
from .context_memory import CUTS, norm
from .context_policy import permutation
from .retrieval_policy import SEEDS


def orient(v):
    d = v[-1] if norm(v[-1]) > 1e-9 else v.sum(0)
    a, b = d / norm(d) if norm(d) > 1e-9 else (1.0, 0.0)
    return np.array([[a, -b], [b, a]])


def texture(prefix, wh, donor, dim):
    """Keep the model's starting and ending points. Only filter the training exemplar."""
    if np.shape(prefix) != (32, 2) or np.shape(donor) != (48, 2):
        raise ValueError("Unexpected observation count")
    wh = wh / np.linalg.norm(wh)
    donor = donor * (dim / np.linalg.norm(dim))
    d = np.diff(prefix[-16:] * wh, axis=0)
    support = donor[15:]
    detail = support - gaussian_filter1d(support, 2.0, axis=0, mode="nearest")
    detail -= np.linspace(detail[0], detail[-1], len(detail))
    scale = norm(d).mean()
    energy = norm(np.diff(detail, axis=0)).mean()
    # Do not amplify a near-static episode into a moving example.
    amp = min(
        scale / max(energy, 1e-8),
        3 * scale / max(norm(np.diff(donor[:16], axis=0)).mean(), 1e-8),
    )
    return (amp * detail[1:]) @ orient(np.diff(donor[:16], axis=0)) @ orient(d).T / wh


def residual(rows, train, chosen):
    out = []
    for row, idx in zip(rows, chosen, strict=True):
        w, k = divmod(int(idx), len(CUTS))
        donor = train[w]
        if donor["sha256"] == row["sha256"]:
            raise ValueError("Same video")
        cut = CUTS[k]
        out.append(
            texture(
                np.asarray(row["xy"][:32]),
                np.array([row["width"], row["height"]]),
                np.asarray(donor["xy"][cut - 16 : cut + 32]),
                np.array([donor["width"], donor["height"]]),
            )
        )
    return np.array(out)


def calibrate(folder, train, val, out):
    """Minimize validation length-ratio error under a pre-specified position-error budget."""
    xy = np.asarray([v["xy"][31:] for v in val])
    length = norm(np.diff(xy, axis=1)).sum(1)
    variants = []
    for seed in SEEDS:
        with np.load(folder / "validation" / f"real-{seed}.npz") as arr:
            variants.append((arr["32"], residual(val, train, arr["donor"][:, 0])))
    grid = []
    for gain in np.linspace(0, 1.2, 13):
        preds = np.stack([p + gain * r for p, r in variants])
        full = np.concatenate(
            [np.broadcast_to(xy[:, :1], preds[:, :, :1].shape), preds], axis=2
        )
        ratio = norm(np.diff(full, axis=2)).sum(2) / np.maximum(length, 1e-10)
        grid.append(
            {
                "gain": float(gain),
                "ade": float(norm(preds - xy[:, 1:]).mean()),
                "shape": float(abs(ratio - 1).mean()),
            }
        )
    selected = min(
        (r for r in grid if r["ade"] <= 1.05 * grid[0]["ade"]), key=lambda r: r["shape"]
    )
    save(out / "calibration.json", {"grid": grid, "selected": selected})
    return selected["gain"]


def details(raw, train, rows, gain):
    output = {"detail": [], "scrambled": []}
    for s, arr in raw:
        keys = arr["donor"][:, 0]
        shifted = permutation(len(train) * len(CUTS), s, "cpu").numpy()[keys]
        for name, ids in [("detail", keys), ("scrambled", shifted)]:
            output[name].append((s, arr["32"] + gain * residual(rows, train, ids)))
    return output
