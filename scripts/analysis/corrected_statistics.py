"""Strict saved-prediction reanalysis. Never imports a training entry point.

Time inference and training-seed inference have distinct, explicit estimands.
For the retained R2 families use scripts/check_r2.py and scripts/recompute_dm.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
import numpy as np
from scipy import stats
import revision_statistics_frozen as established

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[1]
PROJECT = Path(".")
SEEDS = (13, 21, 42, 87, 3407)
S3_SEEDS = (13, 42, 3407)
S3_CELLS = (("ACFormer", 1), ("ACFormer", 4), ("ACFormer", 16), ("ACFormer", 48),
            ("LightGBM", 48))


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def output_json(name, value):
    target = HERE / name
    require(target.resolve().is_relative_to(HERE), "Output outside repair directory")
    target.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def output_csv(name, rows):
    if not rows:
        return
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (HERE / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(clean(v), ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else clean(v) for k, v in row.items()})


@dataclass
class Run:
    directory: Path
    metadata: dict
    config: dict
    seed: int
    horizon: int
    model: str
    group: str
    variant: str


@dataclass
class Saved:
    run: Run
    timestamp: np.ndarray
    origin: np.ndarray
    turbines: np.ndarray
    truth: np.ndarray
    prediction: np.ndarray
    valid: np.ndarray
    capacity: np.ndarray
    mse_time: np.ndarray
    mae_time: np.ndarray
    metric: dict
    evidence: dict


def discover(root, mode, issues=None):
    """Metadata only; duplicates are errors, never filesystem-order selection."""
    result, conflicted = {}, set()
    for mp in sorted(Path(root).rglob("metrics.json")):
        m = load_json(mp)
        cfg = m.get("config", {})
        ex = cfg.get("experiment", {})
        if m.get("status") != "completed" or not (mp.parent / "predictions.npz").is_file():
            continue
        cid = cfg.get("tracking", {}).get("config_id", "")
        group, variant = ex.get("group", ""), ex.get("variant", "")
        model, horizon, seed = m.get("model", ex.get("model")), int(m["horizon"]), int(m["seed"])
        if mode == "VF" and ("_main_" not in cid or group != "main"):
            continue
        if mode == "variants" and (horizon != 16 or group not in ("ablation", "physics", "masking", "training")):
            continue
        if mode == "original" and (group != "main" or model == "PI-EEF"):
            continue
        key = (group, variant, seed) if mode == "variants" else (model, horizon, seed)
        if key in result or key in conflicted:
            if mode == "S3" and issues is not None:
                previous = result.pop(key, None)
                issues.append(dict(status="duplicate_source_identity_quarantined", identity=list(key),
                                   paths=([str(previous.directory)] if previous else [])+[str(mp.parent)]))
                conflicted.add(key)
                continue
            raise ValueError(f"Duplicate completed identity {mode}: {key}")
        result[key] = Run(mp.parent, m, cfg, seed, horizon, model, group, variant)
    return result


def protocol(run):
    data = run.config.get("data", {})
    return dict(revision_protocol=data.get("revision_protocol"), seq_len=data.get("seq_len"),
                split=data.get("split"), capacity_mw=data.get("capacity_mw"))


def load_saved(run):
    p = run.directory / "predictions.npz"
    with np.load(p, allow_pickle=False) as z:
        required = {"timestamp", "origin_timestamp", "turbine_ids", "y_true_mw", "y_pred_mw", "target_valid", "seed", "horizon"}
        require(required <= set(z.files), f"Missing real prediction index: {p}: {required-set(z.files)}")
        a = {k: np.array(z[k], copy=True) for k in required}
    y, pred, valid = a["y_true_mw"].astype(float), a["y_pred_mw"].astype(float), a["target_valid"]
    require(y.ndim == 2 and pred.shape == valid.shape == y.shape and valid.dtype.kind == "b", "Invalid prediction axes/mask")
    ids = a["turbine_ids"].astype(str)
    require(ids.ndim == 1 and len(ids) == y.shape[1] and len(set(ids)) == len(ids), "Invalid/duplicate turbine IDs")
    ts, origin = a["timestamp"].astype("datetime64[ns]"), a["origin_timestamp"].astype("datetime64[ns]")
    require(ts.ndim == 1 and ts.shape == origin.shape == (len(y),), "Invalid temporal index axes")
    require(not np.isnat(ts).any() and not np.isnat(origin).any(), "NaT temporal index")
    step = np.timedelta64(15, "m")
    require(len(ts) > run.horizon and np.all(np.diff(ts) == step), "Non-contiguous/unsorted/duplicate 15-minute timeline")
    require(np.all(ts-origin == run.horizon*step), "Forecast origin/horizon mismatch")
    require(int(a["seed"].item()) == run.seed and int(a["horizon"].item()) == run.horizon, "Saved scalar identity mismatch")
    require(np.isfinite(y[valid]).all() and np.isfinite(pred[valid]).all(), "Nonfinite prediction/truth at valid target")
    counts = valid.sum(axis=1)
    require(np.all(counts > 0), "All-invalid timestamp: explicit separate scope needed, never silently remove time")
    capacity = np.asarray(run.config["data"]["capacity_mw"], dtype=float)
    require(capacity.ndim <= 1 and (capacity.ndim == 0 or capacity.shape == (len(ids),)) and np.isfinite(capacity).all() and (capacity > 0).all(), "Invalid capacity")
    preprocess = run.directory / "preprocessing.npz"
    if preprocess.is_file():
        with np.load(preprocess, allow_pickle=False) as z:
            if "capacity_mw" in z.files:
                require(np.array_equal(z["capacity_mw"], capacity), "Saved/config capacity mismatch")
            if "turbine_ids" in z.files:
                require(np.array_equal(z["turbine_ids"].astype(str), ids), "Preprocessing turbine order mismatch")
    require(protocol(run)["revision_protocol"] is not None, "Unverified legacy training/data protocol")
    dp = run.directory / "data_protocol.json"
    if dp.is_file():
        require(load_json(dp) == protocol(run)["revision_protocol"], "Config/actual protocol differs")
    err = np.where(valid, (pred-y)/capacity, 0.)
    mse, mae = (err**2).sum(axis=1)/counts, np.abs(err).sum(axis=1)/counts
    cell_error = (pred-y)[valid]
    metric = dict(nrmse=float(np.sqrt(np.mean((err[valid])**2))), nmae=float(np.mean(np.abs(err[valid]))),
                  r2=float(1-np.sum(cell_error**2)/np.sum((y[valid]-np.mean(y[valid]))**2)), n_valid_cells=int(valid.sum()))
    for key in ("nrmse", "nmae", "r2"):
        require(np.isclose(metric[key], run.metadata["metrics"][key], rtol=1e-5, atol=1e-7), f"Saved metric differs from actual prediction {key}: {p}")
    evidence = dict(directory=str(run.directory), config_id=run.config.get("tracking", {}).get("config_id"),
                    seed=run.seed, horizon=run.horizon, model=run.model, group=run.group, variant=run.variant,
                    protocol=protocol(run), metric=metric, n_time=len(ts), n_turbines=len(ids), files=[])
    for f in (run.directory/"metrics.json", p, preprocess, dp):
        if f.is_file():
            evidence["files"].append(dict(path=str(f), bytes=f.stat().st_size, sha256=sha(f)))
    return Saved(run, ts, origin, ids, y, pred, valid, capacity, mse, mae, metric, evidence)


def assert_paired(reference, actual):
    require(reference.run.horizon == actual.run.horizon and reference.run.seed == actual.run.seed, "Seed/horizon mismatch")
    for field in ("timestamp", "origin", "turbines", "valid", "capacity"):
        require(np.array_equal(getattr(reference, field), getattr(actual, field)), f"Paired mismatch: {field}")
    require(np.array_equal(reference.truth, actual.truth, equal_nan=True), "Paired mismatch: raw truth")
    require(protocol(reference.run) == protocol(actual.run), "Paired data protocol differs")


def inference(reference_loss, candidate_loss, horizon):
    """Difference = candidate minus reference; positive gain = candidate is better."""
    result = established.dm_hac_hln(candidate_loss, reference_loss, horizon)
    result.update(established.paired_block_bootstrap_ci(candidate_loss, reference_loss,
                  horizon=horizon, n_bootstrap=2000, confidence=.95, seed=13))
    result.update(relative_loss_gain_pct=float((1-np.mean(candidate_loss)/np.mean(reference_loss))*100),
                  inference_unit="timestamp_mean_loss_over_identical_valid_turbines", estimand="conditional_on_saved_trained_models",
                  bootstrap_seed=13, alternative="two_sided", loss_difference_direction="candidate_minus_reference")
    return result


def seed_supplement(differences):
    values = np.asarray(differences, dtype=float)
    n = len(values)
    sd = float(np.std(values, ddof=1)) if n > 1 else None
    if n > 1 and sd > 0:
        t = stats.ttest_1samp(values, 0.)
        half = float(stats.t.ppf(.975, n-1)*sd/np.sqrt(n))
        tp, tv, interval = float(t.pvalue), float(t.statistic), [float(values.mean()-half), float(values.mean()+half)]
    else:
        tp, tv, interval = None, None, None
    nz = values[values != 0]
    sp = float(stats.binomtest(int((nz > 0).sum()), len(nz), .5, alternative="two-sided").pvalue) if len(nz) else None
    return dict(n_seed=n, mean=float(values.mean()), sample_sd=sd, differences=values.tolist(), paired_t_statistic=tv,
                paired_t_p_raw=tp, across_seed_t_interval95=interval, exact_sign_p_two_sided_raw=sp,
                n_positive=int((values > 0).sum()), n_negative=int((values < 0).sum()), n_zero=int((values == 0).sum()),
                sign_nonzero_n=len(nz), multiplicity="supplementary_reanalysis_no_new_BH_family_no_significance_flag",
                uncertainty_scope="training_seed_difference_conditional_on_this_observed_test_period")


def apply_complete_family(rows, expected, label):
    require(len(rows) == expected and len({x["hypothesis_id"] for x in rows}) == expected, f"Incomplete/duplicate family {label}")
    values = established.bh_adjust([x["p_value"] if x["p_value"] is not None else np.nan for x in rows])
    for row, value in zip(rows, values):
        row.update(bh_p_value=float(value), declared_family=label, declared_family_size=expected,
                   bh_alpha=.05, bh_reject=bool(np.isfinite(value) and value <= .05))


def summarize_group(label, pairs):
    seeds = sorted(pairs)
    output = dict(comparison=label, seeds=seeds, n_seeds=len(seeds), supplementary_reanalysis=True)
    for side in ("full", "candidate"):
        rows = [pairs[s][0 if side == "full" else 1].metric for s in seeds]
        output[side] = {key: dict(mean=float(np.mean([x[key] for x in rows])), sample_sd=float(np.std([x[key] for x in rows], ddof=1)) if len(rows)>1 else None) for key in ("nrmse", "nmae", "r2")}
    output["relative_nrmse_gain_pct"] = 100*(1-output["candidate"]["nrmse"]["mean"]/output["full"]["nrmse"]["mean"])
    output["relative_nmae_gain_pct"] = 100*(1-output["candidate"]["nmae"]["mean"]/output["full"]["nmae"]["mean"])
    output["gain_direction"] = "positive_means_candidate_lower_error; for a removed component this is counter_full evidence"
    output["training_seed_tests"] = {}
    for family, attr in (("mse", "mse_time"), ("mae", "mae_time")):
        diff = [float(getattr(pairs[s][1], attr).mean()-getattr(pairs[s][0], attr).mean()) for s in seeds]
        output["training_seed_tests"][family] = seed_supplement(diff)
    return output
