import numpy as np
import pytest

from nexarm_fastrua.weld_rua.learning.directional import fit, predict


def test_fit_excludes_validation_and_is_equivariant():
    rng = np.random.default_rng(1)
    rows = [
        {
            "code": str(i),
            "sha256": str(i % 3),
            "split": "train",
            "xy": rng.normal(size=(64, 2)).cumsum(0),
        }
        for i in range(6)
    ]
    edges = [
        {"code": r["code"], "split": "train", "relation": "处于", "target": "A"}
        for r in rows
    ]
    h = fit(rows, edges)
    assert h["sources"] == 3
    assert len(h["grid"]) == 32
    assert h["plain"]["graph"] == 0 < h["linked"]["graph"]
    w = h["selected"]
    x, raw = rows[0]["xy"][:32], rows[1]["xy"][:32]
    r = np.array([[0, 1], [-1, 0]])
    y, g = predict(w, x, raw)
    z, k = predict(w, x @ r + 1, raw @ r + 1)
    np.testing.assert_allclose(z, y @ r + 1)
    assert 0 <= g <= 0.5 and k == pytest.approx(g)
    assert predict(w, np.zeros_like(x), raw)[1] == 0
    with pytest.raises(ValueError):
        predict(w, rows[0]["xy"])
    with pytest.raises(ValueError):
        fit(rows, [*edges, dict(edges[0], split="validation")])
    with pytest.raises(ValueError):
        fit([*rows, dict(rows[0], split="validation")], edges)
