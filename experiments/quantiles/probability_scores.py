"""Numerical integration for a finite, monotone piecewise-linear quantile function."""

import numpy as np

LEVEL = np.array([0.01] + [i / 20 for i in range(1, 20)] + [0.99], dtype=np.float64)


def crps(y, q):
    """Per-observation CRPS, in per-unit capacity, before aggregating samples."""
    assert q.shape == (len(y), 21)
    y = y.astype(np.float64, copy=False)
    z = np.zeros(len(y), dtype=np.float64)
    # rho_t(y-Q(t)) = t*(y-Q(t)) + (Q(t)-y)_+.
    # The first term is quadratic, the second term is an area with at most one kink.
    a = q[:, 0].astype(np.float64, copy=False)
    left = 0.0
    for i, right in enumerate([*LEVEL, 1.0]):
        b = q[:, min(i, 20)].astype(np.float64, copy=False)
        assert (b >= a).all()
        width = right - left
        linear_part = ((2 * left + right) * (y - a) + (left + 2 * right) * (y - b)) / 6.0
        positive_part = (np.maximum(a - y, 0.0) + np.maximum(b - y, 0.0)) * 0.5
        cross = (a < y) & (y < b)
        if cross.any():
            positive_part[cross] = 0.5 * (b[cross] - y[cross]) ** 2 / (b[cross] - a[cross])
        z += 2.0 * width * (linear_part + positive_part)
        left = right
        a = b
    assert np.isfinite(z).all() and (z >= -1e-12).all()
    return z


def score(y, q):
    y = np.asarray(y, dtype=np.float64)
    assert y.ndim == 1 and q.shape == (len(y), 21) and len(y) > 0
    assert np.isfinite(y).all() and np.isfinite(q).all()
    c = crps(y, q)
    out = dict(n=len(y), crps_pct=float(c.mean() * 100.0))
    for level, j in [(90, 1), (80, 2)]:
        lo = q[:, j].astype(np.float64)
        hi = q[:, -1 - j].astype(np.float64)
        hit = int(((lo <= y) & (y <= hi)).sum())
        out[f"covered_{level}"] = hit
        out[f"coverage_{level}_pct"] = float(hit * 100.0 / len(y))
        out[f"width_{level}_pct"] = float((hi - lo).mean() * 100.0)
        out[f"gap_{level}_pp"] = out[f"coverage_{level}_pct"] - level
    assert out["covered_90"] >= out["covered_80"] and out["width_90_pct"] >= out["width_80_pct"]
    return out


def check():
    v = np.linspace(-1.3, 1.3, 1001)
    q = np.tile(LEVEL, (len(v), 1))
    # Fixed distribution yields absolute error at every target.
    np.testing.assert_allclose(crps(v, np.full_like(q, 0.2)), np.abs(v - 0.2), atol=5e-13)
    # Closest-quantile tails: on [0.01,0.99], Q(t)=t with extended constant ends.
    rng = np.random.default_rng(43)
    r = np.sort(rng.normal(size=(40, 21)), axis=1)
    r[0, :] = 0.3
    r[1, :5] = r[1, 4]
    t = rng.normal(size=len(r))
    grid = (np.arange(50000) + 0.5) / 50000
    alt = []
    for a, b in zip(t, r):
        err = a - np.interp(grid, LEVEL, b)
        alt.append(2.0 * np.maximum(grid * err, (grid - 1.0) * err).mean())
    np.testing.assert_allclose(crps(t, r), alt, rtol=0.0, atol=2.0e-8)
    assert score(np.array([0.05, 0.95, 0.1, 0.9, 0.001]), q[:5])["covered_90"] == 4
    assert score(np.array([0.05, 0.95, 0.1, 0.9, 0.001]), q[:5])["covered_80"] == 2
    print(
        "Exact-point, interpolation, endpoints and interval coverage passed",
        np.max(np.abs(np.asarray(alt) - crps(t, r))),
    )


if __name__ == "__main__":
    check()
