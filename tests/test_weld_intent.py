"""Scientific checks on the forecast boundary, phase labels and donor selection."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nexarm_fastrua.weld_rua.learning.intent_feedback import segments
from nexarm_fastrua.weld_rua.learning.intent_memory import CUTS, attach, labels, pack
from nexarm_fastrua.weld_rua.learning.intent_policy import (
    IntentDecoder,
    build_inputs,
    permute,
)
from nexarm_fastrua.weld_rua.learning.intent_report import (
    adapt,
    events,
    local_course,
    realize,
)


def fixtures(n=2):
    rng = np.random.default_rng(13)
    xy = rng.normal(size=(n, 64, 2)).cumsum(1) * 0.01
    times = np.tile(np.arange(64) * 0.1, (n, 1))
    rows = [
        {
            "sha256": str(i // 2),
            "code": str(i),
            "width": 640,
            "height": 480,
            "times": times[i],
            "xy": xy[i],
        }
        for i in range(n)
    ]
    visual = {
        r["code"]: torch.tensor(rng.normal(size=6), dtype=torch.float32) for r in rows
    }
    hmm = {
        "parameters": [
            np.full(4, 0.25),
            np.full((4, 4), 0.25),
            rng.normal(size=(4, 4)),
            np.ones((4, 4)),
        ],
        "center": np.zeros(4),
        "scale": np.ones(4),
    }
    return rows, visual, hmm, xy, times


@pytest.mark.parametrize("h,cut", [(32, 32), (4, 32), (4, 48), (4, 60)])
def test_anticipation_does_not_see_next_block(h, cut):
    rows, v, hmm, x, t = fixtures()
    wh = np.tile([0.8, 0.6], (2, 1))
    prediction = np.zeros((2, 32, 2))
    phase = np.ones((2, 8), int)
    unit = np.zeros((2, 8, 2))

    def snapshot():
        q = (
            pack(rows, [cut], v, hmm, "cpu", supervise=False)
            if h == 32
            else segments(rows, [cut], v, hmm, "cpu")
        )
        assert "y" not in q and "event" not in q
        k = cut - 32 + h
        return [q[z].numpy().copy() for z in q if isinstance(q[z], torch.Tensor)] + [
            a[:, :k]
            for a in [
                *adapt(x, h),
                local_course(x, h),
                realize((x, t, wh), prediction, h, phase, unit, 1.0),
            ]
        ]

    expected = snapshot()
    x[:, cut:] += 1000
    for a, b in zip(expected, snapshot(), strict=True):
        np.testing.assert_allclose(a, b)


def test_self_exclusion_and_disabled_graph():
    rows, v, hmm, _, _ = fixtures(28)
    bank = pack(rows, CUTS, v, hmm, "cpu", supervise=True)
    attach(bank, bank, torch.eye(6))
    order = permute(bank, 17)
    assert torch.all(order != torch.arange(len(order)))
    for key in (bank["key"], order[bank["key"]]):
        assert np.all(bank["sources"][:, None] != bank["sources"][key.numpy()])
    model = IntentDecoder(bank["x"].size(1)).eval()
    inputs = build_inputs(bank, bank, order, "none")
    with torch.no_grad():
        expected = model(*inputs, arm="none")[0]
        changed = model(
            *inputs[:2], *[torch.randn_like(x) for x in inputs[2:]], arm="none"
        )[0]
    torch.testing.assert_close(expected, changed)


def test_turn_then_pause_and_reset():
    p = np.arange(32, dtype=float)
    tail = np.r_[np.arange(30, 26, -1), [27, 27, 26, 25], np.arange(24, 0, -1)]
    x = np.stack([np.r_[p, tail], np.zeros(64)], 1)[None]
    t = np.arange(64)[None]
    true, _ = labels(x[:, :32], x[:, 32:], np.ones((1, 31)), np.ones((1, 32)))
    assert true[0, :2].tolist() == [1, 2]
    data = (x, t, np.ones((1, 2)))
    np.testing.assert_array_equal(events(data, x[:, 32:], 4)[0], true)
    hold = x[:, 31:63:4].repeat(4, axis=1)
    assert (events(data, hold, 4)[0] == 2).all()
