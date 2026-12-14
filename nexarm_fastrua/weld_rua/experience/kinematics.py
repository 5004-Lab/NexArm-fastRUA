"""Learn motion states on training demonstrations and expose posterior sufficient statistics."""

import numpy as np

K = 4


def profile(t, xy, noise):
    """Separate sustained dwell and periodic oscillation from irregular reversals."""
    from scipy.signal import find_peaks

    t = t - t[0]
    u = t - t.mean()
    vector = u @ xy
    norm = np.linalg.norm(vector)
    if norm < 1e-7:
        return None
    forward = vector / norm
    direction = np.array([-forward[1], forward[0]])
    y = (xy - xy.mean(0)) @ direction
    delta = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    dt = np.diff(t)
    speed = delta / dt
    direct = np.linalg.norm(xy[-1] - xy[0]) / max(delta.sum(), 1e-8)
    level = max(2.5 * noise, 1.1, 0.24 * np.ptp(y))
    extrema = sorted(
        np.r_[
            find_peaks(y, prominence=level, distance=2)[0],
            find_peaks(-y, prominence=level, distance=2)[0],
        ]
    )
    periods = np.diff(t[extrema], n=1)
    intervals = periods[:-1] + periods[1:]
    cf = float(np.std(intervals) / np.mean(intervals)) if len(intervals) else None
    spectrum = abs(np.fft.rfft(y * np.hanning(len(t)))) ** 2
    peak = int(np.argmax(spectrum[1:]) + 1)
    share = float(
        spectrum[max(1, peak - 1) : peak + 2].sum() / max(1e-8, spectrum[1:].sum())
    )
    freq = 1 / np.median(intervals) if len(intervals) else 0.0
    regular = bool(
        len(extrema) >= 4
        and cf <= 0.34
        and share >= 0.56
        and abs(peak / t[-1] - freq) < max(0.22, freq * 0.35)
    )
    slow = speed <= 0.48 * np.median(speed)
    runs = np.flatnonzero(np.diff(np.r_[0, slow, 0])).reshape(-1, 2)
    dwell = sum(dt[i:j].sum() for i, j in runs if dt[i:j].sum() >= 0.18) / t[-1]
    direct_mode = (
        direct >= 0.72
        and np.ptp(y) < 0.25 * np.linalg.norm(xy[-1] - xy[0])
        and not regular
    )
    if regular:
        rhythm = "低频往复" if freq < 0.65 else "高频往复"
    elif dwell >= 0.22:
        rhythm = "间歇停留"
    elif direct_mode:
        rhythm = "连续推进"
    else:
        rhythm = "非周期调节"
    return {
        "rhythm": rhythm,
        "directness": float(direct),
        "regular": regular,
        "turns": len(extrema),
        "cycleHz": float(freq) if regular else None,
        "periodCV": cf,
        "spectralShare": share,
        "dwell": float(dwell),
        "lateral": float(np.ptp(np.percentile(y, [25, 75]))),
    }


def measure(row):
    seconds = np.asarray(row["times"], dtype=float)
    xy = np.asarray(row["xy"], dtype=float)
    size = np.asarray([row["width"], row["height"]], dtype=float)
    p = xy * size / np.linalg.norm(size)
    dt = np.diff(seconds)
    if (dt <= 0).any() or not np.isfinite(p).all():
        raise ValueError("显示时间或图像位置无效，需重新采样")
    delta = np.diff(p, axis=0)
    distance = np.linalg.norm(delta, axis=1)
    speed = distance / dt
    unit = np.divide(
        delta, distance[:, None], out=np.zeros_like(delta), where=distance[:, None] != 0
    )
    a, b = unit[:-1], unit[1:]
    angle = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
    defined = (distance[1:] * distance[:-1]) != 0
    angle = np.where(defined, angle, 0)
    radius = (distance[1:] + distance[:-1]) / 2
    curvature = np.divide(angle, radius, out=np.zeros_like(angle), where=defined)
    features = np.column_stack([np.log1p(speed), unit, np.r_[0, np.abs(angle)]])
    # Principal-axis decomposition for Module 1 recognition & rhythm profiling
    centered = p - p.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e_par, e_perp = vt[0], vt[1]
    if np.dot(p[-1] - p[0], e_par) < 0:
        e_par = -e_par
    s_proj = centered @ e_par
    d_proj = centered @ e_perp
    total_path = float(distance.sum())
    total_dur = float(dt.sum())
    net_disp = float(np.linalg.norm(p[-1] - p[0]))
    linearity = float(net_disp / max(total_path, 1e-6))
    lat_iqr = float(np.percentile(d_proj, 75) - np.percentile(d_proj, 25))
    lat_vel = np.diff(d_proj) / dt
    # Smooth 3-tap lateral velocity to count genuine oscillation reversals
    if len(lat_vel) >= 3:
        smooth_lv = np.convolve(lat_vel, [0.25, 0.5, 0.25], mode="valid")
    else:
        smooth_lv = lat_vel
    deadband = max(float(np.std(smooth_lv)) * 0.22, 1e-5)
    signs = np.sign(np.where(np.abs(smooth_lv) > deadband, smooth_lv, 0.0))
    nz = signs[signs != 0]
    reversals = int(np.sum(nz[1:] * nz[:-1] < 0)) if len(nz) > 1 else 0
    osc_freq = float(reversals / max(2.0 * total_dur, 1e-6))
    med_v = float(np.median(speed)) if len(speed) else 0.0
    dwell_ratio = float(np.mean(speed <= max(med_v * 0.48, 1e-4)))
    speed_mean = float(np.mean(speed))
    speed_cv = float(np.std(speed) / max(speed_mean, 1e-6))

    # Require prominent, recurrent turns at a consistent period. Raw reversal
    # counts grow with duration even when the operation remains slow.
    pixels = xy * size
    jitter = np.linalg.norm(np.diff(pixels, n=2, axis=0), axis=1)
    noise = float(np.median(jitter) / np.sqrt(6)) if jitter.size else 0.0
    observed = profile(seconds, pixels, noise)
    rhythm = observed["rhythm"] if observed else "非周期调节"

    return features, {
        "dt": dt.tolist(),
        "distance": distance.tolist(),
        "speed": speed.tolist(),
        "curvature": [None]
        + [float(x) if valid else None for x, valid in zip(curvature, defined)],
        "path": total_path,
        "duration": total_dur,
        "s_proj": np.round(s_proj, 5).tolist(),
        "d_proj": np.round(d_proj, 5).tolist(),
        "signatures": {
            "linearity": round(linearity, 4),
            "lateral_amp": round(lat_iqr, 5),
            "reversals": reversals,
            "osc_freq_hz": round(osc_freq, 4),
            "dwell_ratio": round(dwell_ratio, 4),
            "speed_cv": round(speed_cv, 4),
            "rhythm": rhythm,
        },
    }


def infer(x, model):
    pi, A, mu, var = model
    loge = -0.5 * (np.log(2 * np.pi * var) + ((x[:, None, :] - mu) ** 2) / var).sum(2)
    peak = loge.max(axis=1)
    e = np.exp(loge - peak[:, None])
    alpha = np.empty_like(e)
    c = np.empty(len(x))
    for i in range(len(x)):
        w = (pi if i == 0 else alpha[i - 1] @ A) * e[i]
        c[i] = w.sum()
        alpha[i] = w / c[i]
    beta = np.ones_like(e)
    for i in range(len(x) - 2, -1, -1):
        beta[i] = A @ (e[i + 1] * beta[i + 1]) / c[i + 1]
    gamma = alpha * beta
    xi = A * (alpha[:-1].T @ (e[1:] * beta[1:] / c[1:, None]))
    return gamma, xi, float((peak + np.log(c)).sum())


def rowsum(x):
    return x / x.sum(axis=-1, keepdims=True)


def decompose(records, steps=32):
    feats = []
    for r in records:
        x, r["motion"] = measure(r)
        feats.append(x)
    tr = [i for i, r in enumerate(records) if r["split"] == "train"]
    raw = np.concatenate([feats[i] for i in tr])
    center = raw.mean(0)
    scale = raw.std(0)
    scale[scale == 0] = 1
    xs = [(f - center) / scale for f in feats]
    allx = np.concatenate([xs[i] for i in tr])
    mu = allx[np.random.default_rng(42).choice(len(allx), K, replace=False)]
    model = (np.full(K, 1 / K), np.full((K, K), 1 / K), mu, np.ones_like(mu))
    scores = []
    for _ in range(steps):
        suff = [infer(xs[i], model) for i in tr]
        scores.append(sum(s[2] for s in suff))
        weights = np.concatenate([s[0] for s in suff], 0)
        masses = weights.sum(0)[:, None]
        mean = weights.T @ allx / masses
        var = (weights[:, :, None] * (allx[:, None, :] - mean) ** 2).sum(0) / masses
        pi = rowsum(sum(s[0][0] for s in suff) + 1e-10)
        trans = rowsum(sum(s[1] for s in suff) + 1e-10)
        model = (pi, trans, mean, var + 1e-6)
    dwell_total = np.zeros(K)
    travel_total = np.zeros(K)
    for r, x in zip(records, xs, strict=True):
        gamma, xi, _ = infer(x, model)
        m = r["motion"]
        dwell = gamma.T @ np.array(m["dt"])
        path = gamma.T @ np.array(m["distance"])
        if r["split"] == "train":
            dwell_total += dwell
            travel_total += path
        m.update(
            posterior=gamma.tolist(),
            transitions=xi.tolist(),
            dwell=dwell.tolist(),
            travel=path.tolist(),
        )
    # Calibrate physical roles for each latent HMM state from unnormalized centroids
    raw_mean = model[2] * scale + center
    speeds = np.expm1(raw_mean[:, 0])
    angles = raw_mean[:, 3]
    dwell_share = dwell_total / max(float(dwell_total.sum()), 1e-9)
    travel_share = travel_total / max(float(travel_total.sum()), 1e-9)

    remaining = list(range(K))
    dwell_idx = min(remaining, key=lambda idx: speeds[idx])
    remaining.remove(dwell_idx)
    osc_idx = max(remaining, key=lambda idx: angles[idx])
    remaining.remove(osc_idx)
    trans_idx = max(remaining, key=lambda idx: speeds[idx])
    remaining.remove(trans_idx)
    mod_idx = remaining[0]

    role_map = {
        dwell_idx: (
            "低速稳态驻留基元",
            "低切向速率与高驻留占空比，主导关键相位热/力平衡维持。",
        ),
        osc_idx: ("高频往复摆动基元", "高转角曲率密度，主导周期性横向摆动与换向折返。"),
        trans_idx: (
            "稳态单向推进基元",
            "高平动速率与低转向角，主导沿主路径的连续稳定前移。",
        ),
        mod_idx: (
            "相位过渡调节基元",
            "中速变曲率过渡状态，衔接稳态推进与往复换向相位。",
        ),
    }
    primitives = [
        {
            "state": j,
            "code": f"S{j + 1}",
            "name": role_map[j][0],
            "definition": role_map[j][1],
            "speed_mean": round(float(speeds[j]), 4),
            "angle_mean": round(float(angles[j]), 4),
            "dwell_share": round(float(dwell_share[j]), 4),
            "travel_share": round(float(travel_share[j]), 4),
        }
        for j in range(K)
    ]
    return {
        "family": "diagonal-gaussian-hmm",
        "states": K,
        "scores": scores,
        "seed": 42,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "parameters": [p.tolist() for p in model],
        "primitives": primitives,
        "training": [records[i]["code"] for i in tr],
    }


def augment(graph, records, node):
    for r in records:
        m = r["motion"]

        def edge(a, b, rel, r=r, **kwargs):
            graph["edges"].append(
                dict(
                    source=a,
                    target=b,
                    relation=rel,
                    code=r["code"],
                    split=r["split"],
                    **kwargs,
                )
            )

        move = node("动作", r["concept"]["move"], r)
        cond = node("工艺边界", r["concept"].get("boundary", "路径曲率连续约束"), r)
        ctx = node("情境", r["concept"]["scene"], r)
        edge(ctx, cond, "涉及")
        edge(cond, move, "作用情境")
        # Fine-grained multi-dimensional context & quantitative rhythm nodes
        if r["concept"].get("posture_ctx"):
            edge(ctx, node("姿态情境", r["concept"]["posture_ctx"], r), "姿态维度")
        if r["concept"].get("geometry_ctx"):
            edge(ctx, node("几何情境", r["concept"]["geometry_ctx"], r), "几何维度")
        if r["concept"].get("phase_ctx"):
            edge(ctx, node("相位情境", r["concept"]["phase_ctx"], r), "相位维度")
        rhythm_name = m.get("signatures", {}).get("rhythm")
        if rhythm_name:
            rhy = node("节律簇", rhythm_name, r)
            edge(move, rhy, "节律特征")
        states = [node("运动基元", "S" + str(j + 1), r) for j in range(K)]
        for j, state in enumerate(states):
            edge(
                move,
                state,
                "运动组成",
                state=j,
                dwell=m["dwell"][j],
                travel=m["travel"][j],
            )
            for k, nxt in enumerate(states):
                edge(state, nxt, "时序演化", i=j, j=k, mass=m["transitions"][j][k])
    graph["schema"] = "skill-topology-v2"


def codebook(graph, omit=()):
    """One vector per named training path, in exactly the path order used by Fast-RUA."""
    rows = {}
    for e in graph["edges"]:
        if e["split"] != "train":
            raise ValueError("仅允许训练分区")
        if e["code"] in omit:
            continue
        z = rows.setdefault(e["code"], np.zeros((K, 6)))
        if e["relation"] == "运动组成":
            z[e["state"], :2] = [e["dwell"], e["travel"]]
        if e["relation"] == "时序演化":
            z[e["i"], 2 + e["j"]] = e["mass"]
    features = []
    for z in rows.values():
        z[:, 0] /= z[:, 0].sum()
        z[:, 2:] /= z[:, 2:].sum()
        features.append(z.ravel())
    return np.stack(features).astype("float32")
