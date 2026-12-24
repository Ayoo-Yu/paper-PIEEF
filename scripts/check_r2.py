#!/usr/bin/env python3
"""Cross-check the R2 paper tables against the released configurations and outputs.

Run with no options for the repository-only checks. With --assets also verify
the extracted models, the identity of the frozen backbones and the 360 matched
scenario scores directly from 29-turbine predictions.
"""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, median
from itertools import product
import argparse
import csv
import hashlib
import json
import re
import numpy as np
import yaml
from reproduce import ITEMS, workbook_rows
from recompute_dm import bh, stars, HORIZONS

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/r2"
C = ROOT / "configs/r2"
A = ROOT / "assets/r2_4h"
THREE = (13, 42, 3407)
FIVE = (13, 21, 42, 87, 3407)
PI, AC, GB = "PI-EEF", "ACFormer", "LightGBM"
MODELS = (PI, AC, GB)
MEASURES = ("nrmse_pct", "nmae_pct")
PROB = ("crps_pct", "coverage_90_pct", "width_90_pct", "coverage_80_pct", "width_80_pct")
SPECS = json.loads((C / "matched/scenarios.json").read_text(encoding="utf8"))
CASES = [s["name"] for s in SPECS]
FAULTS = CASES[1:]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cells(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def table(key):
    return cells(ROOT / f"results/tables/table_{key}.csv")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near(x, y, atol=2e-9, rtol=1e-10):
    np.testing.assert_allclose(np.asarray(x, float), np.asarray(y, float), atol=atol, rtol=rtol)


def index(records, *keys):
    result = {tuple(r[k] for k in keys): r for r in records}
    assert len(result) == len(records), f"Duplicate key {keys}"
    return result


def pair(values):
    return " / ".join(f"{x:.2f}" for x in values)


def workbook():
    tables = read(ROOT / "results/paper/table_cells.json")
    expected = [f"table_{i}" for i in range(1, 10)] + [f"table_s{i}" for i in range(1, 29)]
    assert list(tables) == expected and len(ITEMS) == 68
    assert [item["id"] for item in ITEMS[:len(expected)]] == expected
    catalogue = read(ROOT / "configs/paper_items.json")
    assert catalogue["item_count"] == len(ITEMS) and catalogue["items"] == ITEMS
    for name, doc in tables.items():
        assert doc["caption"].startswith("Table " + name[6:].upper() + "."), name
        assert table(name[6:]) == doc["rows"], name
    sheets = list((ROOT / "results/supplementary_data").glob("*.csv"))
    assert len(sheets) == 9
    for item in sheets:
        assert cells(item) == workbook_rows(item.stem), item.name
    for info in ITEMS:
        for name in info["inputs"] + info["paper_outputs"]:
            assert (ROOT / name).is_file(), name
    print("37 tables, nine S1 sheets and paper item paths agree.")


def configs():
    def key(file):
        meta = (
            yaml.safe_load(file.read_text(encoding="utf-8-sig"))
            if file.suffix == ".yaml"
            else read(file)
        )
        e = meta.get("experiment", meta)
        seed = e["seeds"][0] if "seeds" in e else e["seed"]
        if "seeds" in e:
            assert len(e["seeds"]) == 1
        return e.get("site", "wind_farm_A"), e["model"], int(e["horizon"]), int(seed)

    for name, size in [("main", 280), ("extension", 90)]:
        files = list((ROOT / f"configs/{name}_baselines").rglob("*.json"))
        data = rows(ROOT / f"results/{name}/baseline_scores_per_seed.csv")
        scored = {(r["site"], r["model"], int(r["horizon"]), int(r["seed"])) for r in data}
        assert len(files) == len(data) == len(scored) == size
        assert {key(f) for f in files} == scored
        if name == "main":
            assert {r[2] for r in scored} == set(HORIZONS)
            assert {r[3] for r in scored} == set(FIVE)
    runs = {key(f) for f in (ROOT / "configs/paper").glob("*_main_PI-EEF_*.yaml")}
    assert runs == {("wind_farm_A", PI, h, s) for h, s in product(HORIZONS, FIVE)}
    hcfg = {key(f) for f in (ROOT / "configs/huber_retrained").glob("*") if f.is_file()}
    expected = {("wind_farm_A", AC, h, s) for h, s in product(HORIZONS, THREE)}
    assert hcfg == expected | {("wind_farm_A", GB, 48, s) for s in THREE}
    assert len(CASES) == len(set(CASES)) == 40 and CASES[0] == "normal"
    assert Counter(s["kind"] for s in SPECS[1:]) == {"missing": 32, "frozen": 4, "drift": 3}
    assert sum(s.get("duration_hours") == 24 for s in SPECS) == 8
    assert all(
        sha(C / "matched" / f) == sig
        for f, sig in read(C / "matched/protocol.json")["shared_inputs"].items()
    )
    print(
        "20 Wind Farm A main runs, 280 main baselines, 90 extension baselines and 15 Huber configurations verified."
    )


def statistics():
    dm = rows(R / "statistics/dm_all_122.csv")
    source = ROOT / "results/paper/source"
    assert [r for r in dm if r["condition"] == "original"] == rows(source / "table_dm.csv")
    assert [r for r in dm if r["condition"] == "huber"] == rows(source / "G2_tests.csv")
    grid = index(rows(source / "fig08_benchmark.csv"), "metric", "model", "horizon")
    s1 = index(rows(ROOT / "results/supplementary_data/DM_full.csv"), "Loss", "Baseline", "Horizon")
    assert len(dm) == 122 and len(grid) == 120 and len(s1) == 112
    assert {r["horizon"] for r in dm} == set(HORIZONS.values())
    for condition, size in [("original", 56), ("huber", 5)]:
        for loss in ["mse", "mae"]:
            tests = [r for r in dm if (r["condition"], r["loss"]) == (condition, loss)]
            assert len(tests) == size
            q = bh([float(r["source_p"]) for r in tests])
            for r, adj in zip(tests, q):
                assert int(r["family_size"]) == size and int(r["n_time"]) == 7604
                assert stars(adj) == r["stars"]
                near(r["q"], adj, 1e-150, 1e-10)
                if condition != "original":
                    continue
                model, horizon = r["baseline"], r["horizon"]
                metric = "NRMSE" if loss == "mse" else "NMAE"
                g = grid[metric, model, horizon]
                near(g["mean"], r["baseline_mean_pct"])
                near(grid[metric, "PI-EEF (ours)", horizon]["mean"], r["pi_mean_pct"])
                near(g["q_value"], adj, 1e-150, 1e-10)
                assert g["significance_stars"] == stars(adj)
                s = s1["Squared" if loss == "mse" else "Absolute", model, horizon]
                for k, label in [
                    ("mean_loss_difference", "Mean difference"),
                    ("ci_low", "CI lower"),
                    ("ci_high", "CI upper"),
                    ("dm_stat", "DM statistic"),
                ]:
                    near(r[k], s[label + " (full precision)"], 5e-12, 1e-9)
                near(s["BH q-value (full precision)"], adj, 1e-150, 1e-10)
                assert int(s["Seeds favouring PI-EEF"]) == int(r["seeds_favour_pi"])
    for num, data in [(3, grid), (4, s1)]:
        for line in table(f"s{num}"):
            if not line:
                continue
            if len(line) == 1:
                first = line[0] == "Panel a"
                continue
            if line[0] in ["Model", "Baseline"]:
                assert line[1:] == list(HORIZONS.values())
                continue
            assert len(line) == 5
            for horizon, value in zip(HORIZONS.values(), line[1:]):
                if num == 3:
                    g = data["NRMSE" if first else "NMAE", line[0], horizon]
                    assert value.split()[0] == f"{float(g['mean']):.2f}"
                    if len(value.split()) > 1:
                        assert value.split()[1] == f"({float(g['sd']):.2f})"
                else:
                    s = data["Squared" if first else "Absolute", line[0], horizon]
                    assert value.replace("−", "-") == f"{float(s['Mean difference ×10³']):.3f}" + stars(
                        float(s["BH q-value (full precision)"])
                    )
    for horizon, model, base, pi, d1, d2, seeds in table("s5")[1:]:
        tests = {
            r["loss"]: r
            for r in dm
            if r["condition"] == "huber" and r["baseline"] == model and r["horizon"] == horizon
        }
        assert set(tests) == {"mae", "mse"}
        for text, key in [(pi, "pi_mean_pct"), (base, "baseline_mean_pct")]:
            assert pair([float(tests[k][key]) for k in ("mse", "mae")]) == text
        for loss, value in zip(("mse", "mae"), (d1, d2)):
            near(value.replace("−", "-").rstrip("%"), tests[loss]["pi_relative_change_pct"], 0.05000001)
        assert seeds == ", ".join(f"{tests[k]['seeds_favour_pi']}/3" for k in ("mse", "mae"))
    print("Figure 8, S3–S5 and S1 agree. BH families are 56 + 56 and 5 + 5.")


def paired(assets=False):
    original = index(rows(R / "benchmark/scores_4h.csv"), "model", "seed", "scenario")
    huber = index(rows(R / "benchmark/huber_4h.csv"), "model", "seed", "scenario")
    matched = index(rows(R / "matched/by_seed.csv"), "model", "seed", "scenario")
    assert (len(original), len(huber), len(matched)) == (3000, 120, 360)
    shared = index(rows(R / "matched/identical_inputs.csv"), "seed", "split", "scenario")
    assert len(shared) == 123
    for sd, model in product(THREE, MODELS):
        key = f"{model}_{sd}"
        cfg = read(C / "matched/runs" / key / "config.json")
        trained = read(C / "matched/runs" / key / "trained.json")
        assert cfg["seed"] == trained["seed"] == sd
        assert cfg["model"] == trained["model"] == model and cfg["horizon_steps"] == 16
        assert cfg["history_features"][-2:] == ["removed_power", "removed_wind"]
        for name, digest in cfg["shared_inputs"].items():
            assert sha(C / "matched" / name) == digest
        folder = R / "matched" / key
        checks = read(folder / "test_inputs.json")
        checks["paired"] = read(folder / "train_inputs.json")
        assert list(checks) == CASES + ["paired"]
        for scenario, report in checks.items():
            split = "supervised" if scenario == "paired" else "test"
            rec = shared[str(sd), split, scenario]
            for a, b in [
                ("all_features", "inputs"),
                ("labels", "labels"),
                ("valid", "valid"),
                ("window_ids", "order"),
            ]:
                assert report["sha256"][a] == rec[b + "_sha256"]
            for a, b in [
                ("pm", "removed_power"),
                ("wm", "removed_wind"),
                ("windows", "windows"),
                ("valid", "valid"),
            ]:
                assert report[a] == int(rec[b])
            assert int(rec["models_identical"]) == 3
        metrics = read(folder / "metrics.json")
        assert [r["scenario"] for r in metrics] == CASES
        for r in metrics:
            assert r["seed"] == sd and r["model"] == model and r["n"] == 220401
            for metric in MEASURES:
                near(r[metric], matched[model, str(sd), r["scenario"]][metric])
        if assets:
            run = A / "matched" / key
            for name, digest in read(run / "complete.json")["hashes"].items():
                assert sha(run / name) == digest
            assert read(run / "config.json") == cfg and read(run / "trained.json") == trained
            assert read(run / "metrics.json") == metrics
            assert sha(run / trained["weights"]) == trained["weights_sha256"]
            with np.load(run / "predictions.npz", allow_pickle=False) as z:
                assert z["scenarios"].tolist() == CASES and int(z["horizon"]) == 16
                y, v, p = z["target_pu"], z["target_valid"], z["pred_pu"]
                assert p.shape == (40, 7604, 29) and np.isfinite(p).all()
                assert (v == np.isfinite(y)).all() and v.sum() == 220401
                with np.load(A / "original/truth.npz", allow_pickle=False) as truth:
                    for k in ["origin_timestamp", "timestamp", "target_valid"]:
                        np.testing.assert_array_equal(z[k], truth["test_" + k])
                    for k in ["target_pu", "turbine_ids"]:
                        np.testing.assert_array_equal(z[k], truth[k])
                for predicted, r in zip(p, metrics):
                    delta = predicted[v].astype(float) - y[v].astype(float)
                    near(
                        [r[m] for m in MEASURES],
                        [np.sqrt(np.mean(delta**2)) * 100, np.abs(delta).mean() * 100],
                    )

    def scenario_means(data, name, seeds):
        return np.array(
            [
                [mean(float(data[name, str(seed), case][m]) for seed in seeds) for m in MEASURES]
                for case in CASES
            ]
        )

    fault_cells(original)
    for label, data, seeds, expected in [
        ("Original", original, FIVE, 35),
        ("Matched", matched, THREE, 33),
    ]:
        matrix = {name: scenario_means(data, name, seeds) for name in {r[0] for r in data}}
        best_other = np.min([arr[1:] for name, arr in matrix.items() if name != PI], axis=0)
        victories = (matrix[PI][1:] < best_other).sum(axis=0)
        assert victories[1] == expected
        if label == "Matched":
            assert victories[0] == 31
            other = [case for case, win in zip(FAULTS, matrix[PI][1:, 1] < best_other[:, 1]) if not win]
            assert set(other) == {
                f"missing_{c}_{n}t_24h" for c, n in product(("power", "both"), (3, 6, 10))
            }
        else:
            for row in table("s13")[1:]:
                x = matrix[row[0]]
                assert row[1:3] == [pair(x[0]), pair(x[1:].mean(axis=0))]
                if row[0] != PI:
                    wins = (matrix[PI][1:] < x[1:]).sum(axis=0)
                    assert row[-2:] == [f"{n}/39" for n in wins]
        print(f"{label}, {len(matrix)} models: PI-EEF lowest NMAE in {victories[1]}/39 faults.")
    by_seed = index(rows(R / "matched/paired_600.csv"), "condition", "baseline", "seed", "scenario")
    summary = index(rows(R / "matched/table_S14_with_control.csv"), "condition", "baseline")
    assert len(by_seed) == 600 and len(summary) == len(table("s14")) - 1 == 5
    for condition, name, a, b, w1, w2 in table("s14")[1:]:
        data = {"Original loss": original, "Huber loss": huber, "Matched": matched}[condition]
        reference = matched if condition == "Matched" else original
        for case, sd in product(CASES, THREE):
            pair_record = by_seed[condition, name, str(sd), case]
            for metric in MEASURES:
                near(pair_record["pi_" + metric], reference[PI, str(sd), case][metric])
                near(pair_record["baseline_" + metric], data[name, str(sd), case][metric])
        ref = scenario_means(reference, PI, THREE)
        alt = scenario_means(data, name, THREE)
        values = summary[condition, name]
        for arr, key in [(ref, "pi_"), (alt, "baseline_")]:
            near(arr[0], [values["normal_" + key + k] for k in MEASURES])
            near(arr[1:].mean(axis=0), [values[key + k] for k in MEASURES])
        assert pair(ref[1:].mean(axis=0)) == a and pair(alt[1:].mean(axis=0)) == b
        assert [w1, w2] == [f"{n}/39" for n in (ref[1:] < alt[1:]).sum(axis=0)]
    print("S13 and all five S14 comparisons agree. Shared training and test inputs verified.")


def probability(assets=False):
    protocol = read(C / "quantiles/protocol.json")
    assert len(protocol["quantiles"]) == 21 and protocol["seeds"] == list(THREE)
    scores = index(rows(R / "quantiles/per_seed_132.csv"), "kind", "scenario", "seed")
    means = index(rows(R / "quantiles/means_44.csv"), "kind", "scenario")
    sides = index(rows(R / "quantiles/intervals_per_seed.csv"), "kind", "scenario", "seed")
    assert len(scores) == len(sides) == 132 and len(means) == 44
    for seed in THREE:
        config = C / "quantiles" / str(seed)
        train = read(config / "trained.json")
        assert train["seed"] == seed and train["backbone_unchanged"]
        assert (
            train["source_sha256"]
            != read(C / "matched/runs" / f"{PI}_{seed}/trained.json")["weights_sha256"]
        )
        assert train["protocol_sha256"] == sha(C / "quantiles/protocol.json")
        assert train["inputs_sha256"] == sha(C / "matched/inputs.npz")
        if assets:
            assert sha(A / f"heads/{seed}/weights_head.pt") == train["weights_sha256"]
            assert sha(A / f"original/{seed}/weights_best.pt") == train["source_sha256"]
            assert (
                sha(ROOT / f"assets/pieef_wind_farm_A/h016/seed_{seed}/weights_best.pt")
                == train["source_sha256"]
            )
        for r in rows(R / f"quantiles/scores_{seed}.csv"):
            key = r["kind"], r["scenario"], str(seed)
            for field in PROB:
                near(scores[key][field], r[field])
            for level in (80, 90):
                coverage = float(r[f"coverage_{level}_pct"])
                near(coverage, int(r[f"covered_{level}"]) * 100 / int(r["n"]))
                near(
                    coverage + sum(float(sides[key][f"{s}_{level}_pct"]) for s in ("below", "above")),
                    100,
                )
    s1 = workbook_rows("Faults_39")
    mapping = rows(R / "quantiles/S1_rows.csv")
    assert len(mapping) == 44 and len(s1) == 45
    assert {(r["kind"], r["scenario"]) for r in mapping} == set(means)
    for r in mapping:
        key = r["kind"], r["scenario"]
        row = s1[int(r["S1_row"]) - 1]
        assert row[0] == r["label"] and row[1] == "4 h"
        targets = int(means[key]["n"])
        vals = [scores[key + (str(i),)] for i in THREE]
        assert all(int(v["n"]) == targets for v in vals)
        if r["kind"] != "observed":
            assert targets == 220401
        expected = [mean(float(v[k]) for v in vals) for k in PROB]
        near(expected, [means[key][k] for k in PROB])
        near(expected, row[6:11])
    assert sum(int(r["n"]) for r in means.values() if r["kind"] == "observed") == 220401
    print("All 132 seed-level results and 220 probability cells in S1 agree.")

    # Use the unrounded three-seed means. The two 24 h examples are part of the 32 outages.
    paper = table("6")
    assert len(paper) == 14
    assert paper[0] == ["Test condition", "CRPS (%)", "90% prediction interval", "",
                        "80% prediction interval", ""]
    assert paper[1] == ["", ""] + ["Coverage (%)", "Mean width (%)"] * 2
    assert paper[2][0] == "Full test set" and paper[9][0] == "Subsets of the original observations"
    by_kind = defaultdict(list)
    for (kind, scenario), values in means.items():
        by_kind[kind].append(values)

    def check_row(i, label, records, size=1):
        assert len(records) == size, label
        values = [mean(float(r[k]) for r in records) for k in PROB]
        assert paper[i] == [label] + [f"{x:.2f}" for x in values], label

    check_row(3, "No injected fault", by_kind["normal"])
    check_row(4, "Frozen sensors (4 scenarios)", by_kind["frozen"], 4)
    check_row(5, "Wind-speed drift (3 scenarios)", by_kind["drift"], 3)
    check_row(6, "Outages (32 scenarios)", by_kind["missing"], 32)
    check_row(7, "Power readings missing, 10 turbines, 24 h",
              [means["missing", "missing_power_10t_24h"]])
    check_row(8, "Power and wind speed missing, 10 turbines, 24 h",
              [means["missing", "missing_both_10t_24h"]])
    observed = [r for r in mapping if r["kind"] == "observed"]
    assert len(observed) == 4
    for i, rec in enumerate(observed, start=10):
        check_row(i, rec["label"], [means["observed", rec["scenario"]]])
    print("Table 6: all 50 CRPS, coverage and mean width values verified.")


def timing():
    d = R / "timing"
    cfg = read(C / "timing/protocol.json")
    hardware = read(d / "hardware.json")
    assert hardware["n_threads"] == hardware["interop_threads"] == cfg["num_threads"] == 1
    assert hardware["protocol_sha256"] == sha(C / "timing/protocol.json")
    expected = np.random.default_rng(2026).permutation(7604)[:3520].reshape(2, 110, 16)
    np.testing.assert_array_equal(np.load(d / "windows.npy", allow_pickle=False), expected)
    windows = rows(d / "windows.csv")
    assert len(windows) == 3520
    with np.load(C / "matched/inputs.npz", allow_pickle=False) as z:
        origins, targets, source = z["test_origin_timestamp"], z["test_timestamp"], z["test_indices"]
    for row, i in zip(windows, expected.flatten()):
        assert int(row["test_id"]) == i and int(row["source_row"]) == source[i]
        assert (row["origin"], row["target"]) == (origins[i], targets[i])
    raw = rows(d / "timings.csv")
    assert len(raw) == 6600 and sum(int(r["warmup"]) for r in raw) == 600
    groups = defaultdict(list)
    for r in raw:
        key = (r["device"], r["model"], int(r["seed"]), int(r["round"]), int(r["batch_windows"]))
        groups[key].append(r)
    traces = read(d / "validation.json")
    assert len(groups) == len(traces) == 60
    pooled = defaultdict(list)
    for t in traces:
        device, model, seed, j, batch = (t[k] for k in ("device", "model", "seed", "round", "batch"))
        assert (
            model in cfg["hardware_groups"][device]
            and seed in THREE
            and j in (1, 2)
            and batch in (1, 16)
        )
        expected_hash = read(C / "matched/runs" / f"{model}_{seed}/trained.json")["weights_sha256"]
        assert t["weights_sha256"] == expected_hash
        assert t["n_predictions"] == 110 * batch * 29
        assert t["thread_pools"] and all(v == 1 for _, v in t["thread_pools"])
        records = groups.pop((device, model, seed, j, batch))
        assert len(records) == 110
        assert max(float(r["max_abs_output_diff_pu"]) for r in records) == t["max_delta"]
        for i, r in enumerate(records):
            assert int(r["iteration"]) == i + 1 and int(r["warmup"]) == int(i < 10)
            assert int(r["turbine_rows"]) == batch * 29 and int(r["elapsed_ns"]) > 0
            assert r["parameters"] == {PI: "678131", AC: "48215", GB: ""}[model]
            if i >= 10:
                pooled[device, model, batch].append(int(r["elapsed_ns"]))
    assert not groups
    paper = table("8")[1:]
    summary = rows(d / "table_8.csv")
    assert len(paper) == len(summary) == 5
    for row, rec in zip(paper, summary):
        dev, model = rec["device"], rec["model"]
        one, sixteen = (pooled[dev, model, b] for b in (1, 16))
        assert len(one) == len(sixteen) == 600
        a, b = median(one) / 1e6, median(sixteen) / 1e6
        speed = (16 * len(sixteen)) / (sum(sixteen) / 1e9)
        near([a, b, speed], [rec[k] for k in ("latency_1_ms", "latency_16_ms", "windows_per_s_16")])
        assert row[:2] == [model, "GPU" if dev == "cuda" else "CPU"]
        if model == GB:
            assert not rec["parameters"]
            for seed in THREE:
                trained = read(C / "matched/runs" / f"{GB}_{seed}/trained.json")["summary"]
                assert trained["trees"] == trained["params"]["n_estimators"] == 300
                assert trained["params"]["num_leaves"] == 64
                assert row[2] == f"{trained['trees']} trees × {trained['params']['num_leaves']} leaves"
        else:
            assert rec["parameters"] == {PI: "678131", AC: "48215"}[model]
            assert row[2] == f"{int(rec['parameters']):,} parameters"
        assert row[3:] == [f"{a:.3f}", f"{b:.3f}", f"{speed:,.1f}"]
    print("Table 8: 6,000 timed calls in 60 groups, 600 warm-ups excluded, all five rows verified.")


def ablations():
    d = R / "ablation"
    data = rows(d / "tables_3_S6.csv")
    s6 = table("s6")[1:]
    assert len(data) == len(s6) == 16
    orig = rows(d / "by_seed.csv")
    t3 = [r for r in table("3")[2:] if r[1]]
    assert len(t3) == 14
    for i, (r, row) in enumerate(zip(data, s6)):
        assert int(r["row_s6"]) == i + 1
        name = r["variant"]
        for j, metric in enumerate(("nrmse", "nmae")):
            assert row[2 * j + 1] == r[metric + "_favours_variant"] + "/5"
            assert row[2 * j + 2] == f"{float(r[metric+'_q']):.2f}"
            value = float(r[metric + "_variant_pct"])
            sd = float(r[metric + "_variant_sd"])
            control = float(r[metric + "_full_pct"])
            near(100 * (value / control - 1), r[metric + "_change_pct"])
            if name != "Without spatial aggregation":
                by_seed = [float(x[metric + "_pct"]) for x in orig if x["variant"] == name]
                assert len(by_seed) == 5
                near([value, sd], [mean(by_seed), np.std(by_seed, ddof=1)], 2e-5)
            if i < len(t3):
                assert t3[i][2 * j + 1] == f"{value:.2f} ± {sd:.2f}"
                change = t3[i][2 * j + 2].replace("−", "-").rstrip("%")
                near(change, r[metric + "_change_pct"], 0.00501)
    cross = index(rows(d / "table_4_and_spatial.csv"), "variant", "condition")
    for row, name in zip(table("4")[1:], ["VF", "staged", "from-scratch"]):
        for value, (mode, metric) in zip(row[1:], product(["normal", "fault39"], ["nrmse", "nmae"])):
            ref = cross[name, mode]
            assert value.split()[0] == f"{float(ref[metric+'_variant_pct']):.2f}"
            if name != "VF":
                near(
                    value.split()[1].replace("−", "-").strip("()%"), ref[metric + "_change_pct"], 0.00501
                )
    regimes = rows(d / "physics_groups.csv")
    assert len(regimes) == 252 and sum(r["flag"] == "not_estimable" for r in regimes) == 14
    curve_rows = rows(d / "curve_details_580.csv")
    assert len(curve_rows) == 580
    assert sum(bool(r["first_rated_ms"]) for r in curve_rows) == 577
    ablation_tests(data)
    check_regimes_and_curves(regimes)
    print("Tables 3, 4 and S6, 252 regime rows and 580 power curves verified.")


def fault_cells(original):
    points = workbook_rows("Faults_39")
    unrounded = index(rows(R / "benchmark/table_S12_unrounded.csv"), "scenario")
    aliases = {r["scenario_label"]: r["scenario"] for r in rows(R / "benchmark/S1_point_rows.csv")}
    comparison = {}
    normal = np.array([[original[PI, str(seed), "normal"][k] for k in MEASURES] for seed in FIVE], float)
    for i, line in enumerate(points[1:41], 2):
        case = aliases[line[0]]
        values = np.array([[original[PI, str(seed), case][k] for k in MEASURES] for seed in FIVE], float)
        relative = (values / normal - 1) * 100
        near(line[2:6:2], values.mean(axis=0), 0.00501)
        near(line[3:6:2], relative.mean(axis=0), 0.00501)
        if case != "normal":
            detail = unrounded[case,]
            comparison[case] = relative.mean(axis=0)
            near([detail["mean_" + k + "_increase"] for k in ("nrmse", "nmae")], comparison[case])
    assert len(comparison) == 39
    for i, line in enumerate(table("s12")[1:], 1):
        if i == 9:
            assert line == ["Frozen or drift scenario", "4 h"]
            continue
        for col, value in enumerate(line[1:]):
            if i < 9:
                channels = "power" if i <= 4 else "both"
                count = int(line[0].split(" / ")[1])
                hours = (1, 4, 12, 24)[col]
                case = f"missing_{channels}_{count}t_{hours}h"
            else:
                case = aliases[line[0]]
            near(value.replace("−", "-").split(" / "), comparison[case], 0.00501)


def check_regimes_and_curves(groups):
    cells_by_group = defaultdict(list)
    for row in workbook_rows("Physics_regimes")[1:]:
        cells_by_group[row[0], row[2], row[3], row[5]].append(row)
    assert len(cells_by_group) == len(groups)
    for group in groups:
        items = cells_by_group[tuple(group[k] for k in ("variant", "regime", "bin", "metric"))]
        assert len(items) == 5 and {int(row[6]) for row in items} == set(FIVE)
        assert all(row[14] == group["flag"] and int(row[10]) == int(group["n"]) for row in items)
        if group["flag"] == "not_estimable":
            assert all(not any(row[7:10] + row[20:]) for row in items)
            continue
        values = [group[k] for k in ("full_mean_pct", "variant_mean_pct", "mean_seed_change_pct")]
        near(np.mean(np.asarray([row[7:10] for row in items], float), axis=0), values)
        for row in items:
            near([row[20], row[21], row[17]], values)
            near(row[11:13], [group["seed_q"], group["time_q"]])
    details = index(rows(R / "ablation/curve_details_580.csv"), "steps", "seed", "turbine")
    for h, seed in product(HORIZONS, FIVE):
        file = ROOT / f"results/paper/source/curves_h{h}_s{seed}.csv"
        curves = defaultdict(list)
        for row in rows(file):
            assert int(row["seed"]) == seed and int(row["horizon"]) == h
            nums = [float(v) for k, v in row.items() if k != "turbine"]
            assert np.isfinite(nums).all()
            curves[row["turbine"]].append(
                [row["wind_ms"], row["base_pct"], row["stable_derivative_pct_per_ms"]]
            )
        assert set(curves) == {f"T{i:02}" for i in range(1, 30)}
        for turbine, records in curves.items():
            detail = details[str(h), str(seed), turbine]
            wind, power, derivative = np.array(records, float).T
            assert len(wind) == 301 and np.all(np.diff(wind) > 0)
            near([power[-1], derivative.min()], [detail["at_30ms_pct"], detail["min_stable_derivative"]])
            hit = wind[power >= 100]
            if len(hit):
                near(hit[0], detail["first_rated_ms"])
            else:
                assert not detail["first_rated_ms"]


def ablation_tests(data):
    from scipy.stats import ttest_1samp

    base = ROOT / "results/paper/source"
    lookup = {}
    results = rows(base / "G4_P3_BH30.csv")
    assert len(results) == 30
    for rec, adj in zip(results, bh([r["paired_t_p_raw"] for r in results])):
        name = rec["comparison"].split(":")[1]
        metric = "nrmse" if rec["family"] == "mse" else "nmae"
        diffs = np.array(json.loads(rec["differences"]), float)
        assert len(diffs) == 5
        near(ttest_1samp(diffs, 0).pvalue, rec["paired_t_p_raw"])
        near(adj, rec["t_q_BH30"])
        lookup[name, metric] = (adj, int((diffs < 0).sum()), 30)
    spatial = "Without spatial aggregation"
    pairs = rows(base / "endpoint_per_seed.csv")
    pvalues, counts = [], []
    for metric in ("NRMSE", "NMAE"):
        values = {
            (r["model"], int(r["seed"])): float(r["value_pct"])
            for r in pairs
            if r["metric"] == metric and r["family"] == "P1"
        }
        diffs = np.array([values[spatial, seed] - values["VF", seed] for seed in FIVE])
        pvalues.append(ttest_1samp(diffs, 0).pvalue)
        counts.append(int((diffs < 0).sum()))
    for k, q, n in zip(("nrmse", "nmae"), bh(pvalues), counts):
        lookup[spatial, k] = (q, n, 2)
    for r in data:
        for metric in ("nrmse", "nmae"):
            q, n, size = lookup[r["variant"], metric]
            near(r[metric + "_q"], q)
            assert int(r[metric + "_favours_variant"]) == n and int(r["bh_family_size"]) == size


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O to keep checks enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", action="store_true", help="Also check extracted A and R2 4 h models")
    parser.add_argument(
        "--section", choices=["all", "s14", "s1", "timing", "statistics", "ablations"], default="all"
    )
    args = parser.parse_args()
    if args.section == "all":
        workbook()
        configs()
        from check_time_series import records
        records()
    checks = {
        "s14": lambda: paired(args.assets),
        "s1": lambda: probability(args.assets),
        "timing": timing,
        "statistics": statistics,
        "ablations": ablations,
    }
    for name, fn in checks.items():
        if args.section in ("all", name):
            fn()


if __name__ == "__main__":
    main()
