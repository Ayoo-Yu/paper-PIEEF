#!/usr/bin/env python3
"""Verify the per-seed benchmark, extension and fault results from stored forecasts."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
BASE = ASSETS / "r2_baselines"
RESULTS = ROOT / "results"
SOURCE = RESULTS / "paper/source"
NAMES = {"DLinear", "iTransformer", "TimesNet", "TimeMixer"}
MAIN = "wind_farm_A"
FIVE = (13, 21, 42, 87, 3407)
THREE = (13, 42, 3407)
H = {"15 min": 1, "1 h": 4, "4 h": 16, "12 h": 48}
COLUMNS = ("nmae", "nrmse")


def read(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def rows(f):
    with f.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def near(u, v, eps=1e-8):
    np.testing.assert_allclose(
        np.asarray(u, dtype=float), np.asarray(v, dtype=float), rtol=0, atol=eps
    )


def records():
    all_scores = {}
    groups = defaultdict(list)
    for panel in ["main", "extension"]:
        for r in rows(RESULTS / panel / "baseline_scores_per_seed.csv"):
            site, m, h, s = r["site"], r["model"], int(r["horizon"]), int(r["seed"])
            if m not in NAMES:
                continue
            k = site, m, h, s
            assert k not in all_scores
            values = np.array([100 * float(r[c]) for c in COLUMNS])
            all_scores[k] = values
            groups[k[:3]].append(values)
    expected = {(MAIN, m, h, s) for m in NAMES for h in H.values() for s in FIVE}
    expected |= {
        (site, "DLinear", h, s)
        for site in ("kelmarsh", "wind_farm_B")
        for h in (1, 4, 16)
        for s in THREE
    }
    assert set(all_scores) == expected and len(groups) == 22
    grid = {
        (r["model"], int(r["horizon_steps"]), r["metric"].lower()): r
        for r in rows(SOURCE / "fig08_benchmark.csv")
    }
    comparisons = rows(SOURCE / "T1_all_baselines.csv")
    ext = {(r["site"], r["baseline"], int(r["horizon"])): r for r in comparisons}
    for (site, m, h), entries in groups.items():
        for i, metric in enumerate(COLUMNS):
            data = np.array(entries)[:, i]
            if site == MAIN:
                g = grid[m, h, metric]
                mean, sd = g["mean"], g["sd"]
            else:
                row = ext[site, m, h]
                mean, sd = (
                    row[f"baseline_{metric}_mean_pct"],
                    row[f"baseline_{metric}_sd_pp"],
                )
            near([data.mean(), data.std(ddof=1)], [mean, sd])
    # For the TI comparisons the full-set reference is fixed separately by metric.
    best = {}
    for h in (1, 4, 16):
        for met in COLUMNS:
            candidates = {
                m: float(r[f"baseline_{met}_mean_pct"])
                for (s, m, i), r in ext.items()
                if s == "kelmarsh" and h == i and m != "Persistence"
            }
            best[h, met] = min(candidates, key=candidates.get)
    strata = {
        (r["model"], int(r["horizon"]), r["stratum"], int(r["seed"])): r
        for r in rows(SOURCE / "k1_ti_strata_errors.csv")
        if r["row_type"] == "seed"
    }
    figure = rows(SOURCE / "figS_ti_errors_data.csv")
    assert len(figure) == 72 and len(strata) == 270
    for r in figure:
        h = H[r["horizon"]]
        metric = r["metric"].lower()
        stratum = r["stratum"].lower().replace(" ", "_")
        model = "VF" if r["model"] == "PI-EEF" else r["model"]
        assert model in ("VF", "Persistence", best[h, metric])
        values = np.array(
            [float(strata[model, h, stratum, s][metric + "_pct"]) for s in THREE]
        )
        near(values, r["seed_values"].split(";"))
        near([values.mean(), values.std(ddof=1)], [r["value"], r["sd"]])
    print(
        "98 seed scores, 22 model and horizon summaries and 72 turbulence plot values agree."
    )
    return all_scores


def errors(pred, target, valid):
    diff = pred[valid].astype(np.float64) - target[valid].astype(np.float64)
    return 100 * np.array([np.abs(diff).mean(), np.sqrt((diff**2).mean())])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archives(scores):
    fault_rows = {
        (r["model"], int(r["seed"]), r["scenario"]): r
        for r in rows(RESULTS / "r2/benchmark/scores_4h.csv")
    }
    events = {
        (r["model"], int(r["seed"]), r["event_code"]): r
        for r in rows(SOURCE / "fig_events_bars_recomputed_per_seed.csv")
    }
    cases = [r["name"] for r in read(ROOT / "configs/r2/matched/scenarios.json")]
    assert len(cases) == 40 and cases[0] == "normal"
    grid = {}
    for h in H.values():
        with np.load(ASSETS / "r2_losses" / f"losses_{h}.npz") as loss:
            grid[h] = {
                key: loss[key]
                for key in ["counts", "timestamp", "origin_timestamp"]
                + ["original_" + m for m in NAMES]
            }
    checked = set()
    n_fault = 0
    for run in read(BASE / "runs.json"):
        folder = BASE / run["directory"]
        file = ROOT / run["config"]
        cfg = read(file)
        assert sha(file) == run["config_sha256"] and cfg == read(folder / "config.json")
        e = cfg["experiment"]
        site, m, h, s = e["site"], e["model"], e["horizon"], e["seeds"][0]
        key = site, m, h, s
        assert key in scores and key not in checked
        info = read(folder / "validation.json")
        log = rows(folder / "epochs.csv")
        best = min(log, key=lambda x: float(x["val_mse"]))
        assert (
            int(best["epoch"]) == info["best_epoch"] and len(log) == info["epochs_run"]
        )
        assert len(log) == min(
            cfg["train"]["epochs"], info["best_epoch"] + cfg["train"]["patience"]
        )
        near(best["val_mse"], info["val_loss"], 1e-13)
        for filename, field in [
            ("weights_best.pt", "weights_sha256"),
            ("predictions.npz", "predictions_sha256"),
        ]:
            assert sha(folder / filename) == info[field]
        with np.load(folder / "predictions.npz") as ds:
            ids = ds["ids"]
            cap = ds["capacity"]
            pred = ds["pred"]
        with np.load(
            ASSETS / f"pieef_{site}" / f"h{h:03d}" / f"seed_{s}" / "predictions.npz"
        ) as z:
            v = z["target_valid"]
            y = z["y_true_mw"] / cap
            labels = z["events"]
            assert y.shape == pred.shape == v.shape and np.isfinite(pred).all()
            assert np.array_equal(np.isfinite(y), v) and v.sum() == info["metrics"]["n"]
            if site == MAIN:
                for field in ("timestamp", "origin_timestamp"):
                    assert np.array_equal(z[field], grid[h][field])
        measured = errors(pred, y, v)
        near(measured, scores[key], 2e-6)
        near([info["metrics"][k + "_pct"] for k in COLUMNS], scores[key])
        if site == MAIN:
            counts = v.sum(1)
            assert np.array_equal(counts, grid[h]["counts"])
            diff = np.where(v, pred.astype("f8") - y.astype("f8"), 0.0)
            losses = np.array([(diff**2).sum(1), np.abs(diff).sum(1)]) / counts
            near(losses, grid[h]["original_" + m][FIVE.index(s), :2], 1e-13)
            if h == 16:
                for event in (
                    "all_valid",
                    "normal",
                    "low_power_candidate",
                    "frozen_wind_candidate",
                    "power_outlier",
                ):
                    row = events[m, s, event]
                    mask = v if event == "all_valid" else v & (labels == event)
                    assert mask.sum() == int(row["n_targets"])
                    near(errors(pred, y, mask), [row[c + "_pct"] for c in COLUMNS])
                f = folder / "fault_forecasts.npz"
                assert sha(f) == info["fault_forecasts_sha256"]
                with np.load(f) as archive:
                    assert archive["scenario"].tolist() == cases and np.array_equal(
                        archive["targets"], ids
                    )
                    cube = archive["pred"]
                assert cube.shape == (len(cases), *y.shape) and np.isfinite(cube).all()
                for name, p in zip(cases, cube):
                    row = fault_rows[m, s, name]
                    near(errors(p, y, v), [row[c + "_pct"] for c in COLUMNS])
                    n_fault += 1
        checked.add(key)
    assert checked == set(scores) and n_fault == 800
    print(
        "98 validation histories and test forecasts, 80 per-origin loss pairs, 100 event records and 800 control or fault evaluations verified."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        action="store_true",
        help="Check all direct forecasts against the three PI-EEF archives and per-origin losses",
    )
    args = parser.parse_args()
    scores = records()
    if args.assets:
        archives(scores)
