#!/usr/bin/env python3
"""Recompute paired time-series inference from the R2 origin losses."""
from pathlib import Path
import csv
import math
import numpy as np
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "assets/r2_losses"
HORIZONS = {1: "15 min", 4: "1 h", 16: "4 h", 48: "12 h"}


def bh(p):
    p = np.asarray(p, dtype=float)
    assert np.all((p >= 0) & (p <= 1))
    order = np.argsort(p, kind="stable")
    ranked = (p[order] * len(p)) / np.arange(1, len(p) + 1)
    q = np.empty_like(p)
    q[order] = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    return q


def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def inference(v, horizon):
    n = len(v)
    assert n == 7604 and np.isfinite(v).all()
    lag = max(horizon - 1, int(4 * (n / 100) ** (2 / 9)))
    m = v.mean()
    u = v - m
    cov = np.array([np.dot(u[j:], u[: n - j]) / n for j in range(lag + 1)])
    var = cov[0] + 2 * np.dot(cov[1:], 1 - np.arange(1, lag + 1) / (lag + 1))
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = m * hln * np.sqrt(n / var)
    p = 2 * student.sf(abs(stat), df=n - 1)
    # Circular block bootstrap, truncating the final block to the original length.
    length, nrun = max(horizon, math.ceil(n ** (1 / 3))), 2000
    blocks, tail = divmod(n, length)
    starts = np.random.default_rng(13).integers(0, n, (nrun, blocks + int(tail > 0)))
    csum = np.r_[0.0, np.cumsum(np.r_[v, v[:length]])]
    inds = starts[:, :blocks]
    z = (csum[inds + length] - csum[inds]).sum(axis=1)
    if tail:
        z += csum[starts[:, -1] + tail] - csum[starts[:, -1]]
    lo, hi = np.quantile(z / n, [0.025, 0.975])
    return dict(
        mean_loss_difference=m,
        ci_low=lo,
        ci_high=hi,
        dm_stat=stat,
        p_value=p,
        hac_lag=lag,
        block_length=length,
        hln_factor=hln,
        long_run_variance=var,
        n_time=n,
        n_bootstrap=nrun,
        bootstrap_seed=13,
    )


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O to keep checks enabled")
    with (ROOT / "results/r2/statistics/dm_all_122.csv").open(encoding="utf8") as handle:
        expected = {
            (r["condition"], r["baseline"], int(r["steps"]), r["loss"]): r
            for r in csv.DictReader(handle)
        }
    computed = {}
    for h, horizon in HORIZONS.items():
        with np.load(DATA / f"losses_{h}.npz", allow_pickle=False) as z:
            counts = z["counts"]
            assert counts.shape == (7604,) and counts.sum() == 220401
            for key in sorted(z.files):
                if not key.startswith(("original_", "huber_")) or key == "original_PI-EEF":
                    continue
                condition, model = key.split("_", 1)
                original = condition == "original"
                # Seed order 13, 21, 42, 87, 3407. Huber uses 13, 42, 3407.
                ref = z["original_PI-EEF"][:, :2]
                if not original:
                    ref = ref[[0, 2, 4]]
                base = z[key][:, :2]
                assert ref.shape == base.shape == (5 if original else 3, 2, 7604)
                for i, loss in enumerate(["mse", "mae"]):
                    k = (condition, model, h, loss)
                    # Each origin is one observation for the test. Table errors instead
                    # weight origins by their number of valid targets.
                    per = ref[:, i] - base[:, i]
                    result = inference(per.mean(axis=0), h)
                    scores = np.average(np.stack((ref[:, i], base[:, i])), axis=2, weights=counts)
                    if not i:
                        scores = np.sqrt(scores)
                    result.update(
                        seeds_favour_pi=int((scores[0] < scores[1]).sum()),
                        pi_mean_pct=100 * scores[0].mean(),
                        baseline_mean_pct=100 * scores[1].mean(),
                    )
                    for name, value in result.items():
                        np.testing.assert_allclose(
                            value,
                            float(expected[k][name]),
                            rtol=2e-9,
                            atol=2e-13,
                            err_msg=str((k, name)),
                        )
                    computed[k] = dict(
                        condition=condition,
                        baseline=model,
                        steps=h,
                        horizon=horizon,
                        loss=loss,
                        **result,
                    )
    assert computed.keys() == expected.keys() and len(computed) == 122
    for condition, size in [("original", 56), ("huber", 5)]:
        for loss in ["mse", "mae"]:
            keys = [k for k in computed if k[0] == condition and k[3] == loss]
            assert len(keys) == size
            adjusted = bh([computed[k]["p_value"] for k in keys])
            wins = losses = 0
            for k, q in zip(keys, adjusted):
                np.testing.assert_allclose(q, float(expected[k]["q"]), atol=4e-15, rtol=5e-9)
                assert stars(q) == expected[k]["stars"]
                computed[k].update(q=q, family_size=size, stars=stars(q))
                if q < 0.05:
                    if computed[k]["mean_loss_difference"] < 0:
                        wins += 1
                    else:
                        losses += 1
            print(
                f"{condition} {loss}: {size} tests, PI-EEF significantly lower {wins}, higher {losses}"
            )
    out = ROOT / "artifacts/dm_recomputed.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(next(iter(computed.values()))))
        writer.writeheader()
        writer.writerows(computed.values())
    print("All 122 estimates, intervals, tests and adjusted decisions verified.")


if __name__ == "__main__":
    main()
