#!/usr/bin/env python3
"""Refit or verify the direct time-series models in Tables 7, S3 and S13."""

from pathlib import Path
import argparse, csv, hashlib, json, math, os, random, sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pieef.data import build_data_bundle
from pieef.time_series import WindAdapter, CORES

ARCHIVE = ROOT / "assets/r2_baselines"
CASES = ROOT / "configs/r2/matched/scenarios.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def readj(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


class Bank:
    def __init__(self, cfg, device):
        exp = cfg["experiment"]
        d = cfg["data"]
        h = int(exp["horizon"])
        self.site, self.h, self.device = exp["site"], h, device
        # Use the same measured targets and chronological split as the other baselines.
        bundle = build_data_bundle(
            scada_path=ROOT / d["scada_path"],
            turbines_path=ROOT / d["turbines_path"],
            seq_len=int(d["seq_len"]),
            horizon=h,
            batch_size=16,
            train_ratio=d["split"][0],
            val_ratio=d["split"][1],
            capacity_mw=float(d.get("capacity_mw", 2.0)),
            revision_protocol=d["revision_protocol"],
        )
        ds = bundle.test_loader.dataset
        for key in ("power", "wind", "nwp", "future_nwp", "targets"):
            setattr(self, key, getattr(ds, key).contiguous().to(device))
        for section in ("train", "val", "test"):
            ids = getattr(bundle, section + "_loader").dataset.indices
            setattr(
                self, section, torch.as_tensor(ids, device=device, dtype=torch.long)
            )
        self.capacity = np.broadcast_to(
            np.asarray(bundle.capacity_mw, dtype=np.float32), (bundle.num_turbines,)
        ).copy()
        self.n = self.power.shape[1]
        self.dim = self.nwp.shape[1]
        self.starts = torch.arange(-95 - h, 1 - h, device=device)
        self.valid = self.targets.isfinite()
        self.y = self.targets.nan_to_num()
        self.hist = torch.cat(
            (
                self.power[:, :, None],
                self.wind[:, :, None],
                self.nwp[:, None, :].expand(-1, self.n, -1),
            ),
            2,
        ).contiguous()

    def inputs(self, ids):
        # A direct gather with one block per turbine history. Storage [time, turbine, channel].
        t = ids[:, None] + self.starts
        x = self.hist[t].transpose(1, 2).contiguous()
        return x, self.future_nwp[ids]

    def order(self):
        # Replicate DataLoader's single-process iterator seed, then RandomSampler.
        torch.empty((), dtype=torch.int64).random_()
        g = torch.Generator()
        g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        return self.train[torch.randperm(len(self.train), generator=g).to(self.device)]

    def errors(self, model, ids):
        pred = model.predict_window(*self.inputs(ids))
        gt = self.y[ids]
        valid = self.valid[ids]
        return ((pred - gt).square() * valid).sum(), valid.sum()


class Faults:
    def __init__(self, data):
        assert data.site == "wind_farm_A" and data.h == 16
        self.d = data
        self.cases = readj(CASES)
        with np.load(ARCHIVE / "fault_plan.npz") as a:
            assert np.array_equal(a["targets"], data.test.cpu().numpy())
            self.ranks = torch.as_tensor(a["ranks"], device=data.device)
            self.std = float(a["std"])
        self.ramps = {
            q["name"]: (
                float(q["drift_ms"])
                * torch.linspace(1 / 16, 1.0, 16, dtype=torch.float32)
                / self.std
            ).to(data.device)
            for q in self.cases
            if q["kind"] == "drift"
        }

    def inject(self, hist, rank, case):
        if case["kind"] == "normal":
            return hist
        n = case["turbine_count"]
        active = (rank < n)[:, :, None]
        start = 96 - int(case["duration_hours"] * 4)
        x = hist.clone()
        if case["kind"] == "drift":
            assert start == 80
            x[:, :, start:, 1] += active * self.ramps[case["name"]][None, None, :]
        else:
            assert case["kind"] in ("missing", "frozen")
            dim = 2 if case["channels"] == "both" else 1
            assert case["channels"] in ("power", "both")
            # These four models do not get the matched-retraining missing indicators.
            affected = active.unsqueeze(-1)
            prev = hist[:, :, start - 1 : start, :dim] if start else 0.0
            x[:, :, start:, :dim] = torch.where(
                affected, prev, hist[:, :, start:, :dim]
            )
        return x


BS = 16
LR = 0.001
PATIENCE = 5
EPOCHS = 50


def init_model(bank, name, seed):
    seed_all(seed)
    # Opening the single-process sample loader consumes one RNG draw.
    torch.empty((), dtype=torch.int64).random_()
    return WindAdapter(name, bank.dim).to(bank.device)


def new_opt(model):
    return torch.optim.Adam(model.parameters(), lr=LR, fused=True, capturable=True)


class Step:
    def __init__(self, m, d, opt, graphs=True):
        self.m = m
        self.d = d
        self.opt = opt
        self.graphs = graphs and m.name != "TimesNet"
        self.total = torch.zeros((), device="cuda", dtype=torch.float64)
        self.graph = None
        self.warmup = 5
        self.ids = torch.empty((BS,), device="cuda", dtype=torch.long)

    def plain(self, ids):
        self.opt.zero_grad(set_to_none=True)
        s, n = self.d.errors(self.m, ids)
        (s / n).backward()
        self.opt.step()
        self.total.add_(s.detach())

    def batch(self, ids):
        if not self.graphs or self.warmup > 0 or len(ids) != BS:
            self.plain(ids)
            self.warmup -= 1
            return
        self.ids.copy_(ids)
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.plain(self.ids)
        self.graph.replay()

    def epoch(self):
        self.m.train()
        self.total.zero_()
        for ids in self.d.order().split(BS):
            self.batch(ids)
        return self.total.item() / self.d.valid[self.d.train].sum().item()


@torch.no_grad()
def validate(m, d):
    m.eval()
    torch.empty((), dtype=torch.int64).random_()  # val DataLoader iterator
    scores = []
    for ids in d.val.split(16 if m.name == "TimesNet" else 64):
        scores.append(d.errors(m, ids)[0])
    return torch.stack(scores).double().sum().item() / d.valid[d.val].sum().item()


@torch.no_grad()
def predict(m, d):
    m.eval()
    preds = torch.cat(
        [
            m.predict_window(*d.inputs(ids))
            for ids in d.test.split(16 if m.name == "TimesNet" else 64)
        ]
    )
    assert torch.isfinite(preds).all()
    return preds.clamp_min(0).cpu().numpy()


def score(pred, y):
    mask = np.isfinite(y)
    e = pred[mask].astype("f8") - y[mask].astype("f8")
    return dict(
        n=int(mask.sum()),
        nmae_pct=float(np.abs(e).mean() * 100),
        nrmse_pct=float(np.sqrt(np.mean(e**2)) * 100),
    )


def validate_settings(cfg, model):
    protocol = cfg["baseline_protocol"]
    arch = dict(model.settings)
    if model.name == "DLinear":
        arch["moving_avg"] = 25
    if (
        arch != cfg["model"]["architecture"]
        or cfg["model"] != protocol["model_settings"]
    ):
        raise ValueError("Architecture and configuration disagree")
    expected = dict(
        batch_size=BS,
        lr=LR,
        optimizer="Adam",
        weight_decay=0,
        betas=[0.9, 0.999],
        eps=1e-8,
        min_delta=0.0,
        patience=PATIENCE,
        epochs=EPOCHS,
        precision="float32",
        drop_last=False,
        cuda_graphs=model.name != "TimesNet",
    )
    if (
        cfg["train"] != expected
        or cfg["train"] != protocol["training_settings"]
        or protocol["loss"] != "mse"
    ):
        raise ValueError("Expected the published Adam and validation settings")


def train(cfg, data, folder):
    if data.device != "cuda":
        raise RuntimeError("Refitting requires CUDA")
    exp = cfg["experiment"]
    name = exp["model"]
    m = init_model(data, name, exp["seeds"][0])
    validate_settings(cfg, m)
    folder.mkdir(parents=True, exist_ok=False)
    opt = new_opt(m)
    runner = Step(m, data, opt, graphs=cfg["train"]["cuda_graphs"])
    best = math.inf
    saved = 0
    weights = folder / "weights_best.pt"
    with (folder / "epochs.csv").open("w", encoding="utf-8", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "train_mse", "val_mse", "best_epoch", "steps"])
        for ep in range(1, EPOCHS + 1):
            tr = runner.epoch()
            va = validate(m, data)
            if not math.isfinite(tr + va):
                raise ValueError("Non-finite loss")
            if va < best:
                saved = ep
                best = va
                torch.save(m.state_dict(), weights)
            steps = ep * math.ceil(len(data.train) / BS)
            log.writerow([ep, tr, va, saved, steps])
            stream.flush()
            print(
                f"{name} epoch {ep}: train MSE {tr:.8f}, validation MSE {va:.8f}",
                flush=True,
            )
            if ep - saved >= PATIENCE:
                break
    m.load_state_dict(torch.load(weights, map_location=data.device, weights_only=True))
    if not np.isclose(validate(m, data), best, rtol=1e-5, atol=1e-8):
        raise ValueError("Best validation loss disagrees")
    predictions = predict(m, data)
    np.savez_compressed(
        folder / "predictions.npz",
        pred=predictions,
        ids=data.test.cpu().numpy(),
        capacity=data.capacity,
    )
    summary = dict(
        best_epoch=saved,
        epochs_run=ep,
        val_loss=best,
        metrics=score(predictions, data.targets[data.test].cpu().numpy()),
    )
    for file, value in [("config.json", cfg), ("validation.json", summary)]:
        (folder / file).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(folder, summary)


def difference(got, reference):
    delta = np.abs(got - reference)
    if not np.isfinite(delta).all():
        raise ArithmeticError("Non-finite prediction difference")
    # Batch size and GPU convolution kernels affect the last digits. Report actual discrepancies.
    return float(delta.max()), float(delta.mean(dtype=np.float64))


@torch.no_grad()
def replay(model, data, archive, sample, include_faults):
    model.eval()
    with np.load(archive / "predictions.npz") as a:
        pred = a["pred"]
        assert np.array_equal(a["ids"], data.test.cpu().numpy()) and np.array_equal(
            a["capacity"], data.capacity
        )
    targets = data.targets[data.test].cpu().numpy()
    assert pred.shape == targets.shape and np.isfinite(pred).all()
    reference = readj(archive / "validation.json")
    for k, v in score(pred, targets).items():
        assert np.isclose(reference["metrics"][k], v, rtol=1e-11, atol=1e-12)
    if sample:
        idx = np.unique(np.linspace(0, len(pred) - 1, sample, dtype=int))
    else:
        idx = np.arange(len(pred))
    bs = 16 if model.name == "TimesNet" else 64
    faults = include_faults and data.site == "wind_farm_A" and data.h == 16
    if faults:
        plan = Faults(data)
        with np.load(archive / "fault_forecasts.npz") as a:
            assert np.array_equal(a["scenario"], [q["name"] for q in plan.cases])
            assert np.array_equal(a["targets"], data.test.cpu().numpy())
            stored = a["pred"]
        assert (
            stored.shape == (len(plan.cases), *pred.shape) and np.isfinite(stored).all()
        )
        assert np.allclose(stored[0], pred, atol=3e-4, rtol=1e-5)
        cases = plan.cases
    else:
        cases = [None]
        stored = pred[None]
    output = []
    for start in range(0, len(idx), bs):
        rows = idx[start : start + bs]
        x, w = data.inputs(data.test[rows])
        estimates = []
        for case in cases:
            history = plan.inject(x, plan.ranks[rows], case) if faults else x
            estimates.append(model.predict_window(history, w).clamp_min(0))
        output.append(torch.stack(estimates, 0).cpu().numpy())
    arr = np.concatenate(output, axis=1)
    peak, avg = difference(arr, stored[:, idx])
    if avg > 0.0001 or peak > 0.005:
        raise ValueError(
            f"{archive.name}: check device and predictions (max {peak}, mean {avg})"
        )
    report = dict(
        origins=len(idx), cases=len(cases), max_difference=peak, mean_difference=avg
    )
    if not sample:
        errors = [score(f, targets) for f in arr]
        delta = max(
            abs(errors[i][key] - score(stored[i], targets)[key])
            for i in range(len(cases))
            for key in ["nmae_pct", "nrmse_pct"]
        )
        report["max_metric_difference_pp"] = delta
        if delta > 0.002:
            raise ValueError(
                f"{archive.name} error difference exceeds 0.002 percentage points"
            )
    return report


def refit(cfg, output=None):
    exp = cfg["experiment"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for a training run")
    torch.set_num_threads(2)
    os.chdir(ROOT)
    folder = (
        Path(output)
        if output
        else ROOT
        / "artifacts/time_series"
        / exp["site"]
        / f"{exp['model']}_h{exp['horizon']}_seed{exp['seeds'][0]}"
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        data = Bank(cfg, "cuda")
        train(cfg, data, folder)
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        type=Path,
        metavar="CONFIG",
        help="Refit one published configuration with CUDA",
    )
    parser.add_argument(
        "--output", type=Path, help="New training folder (refuses to overwrite)"
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=8,
        help="Origins per checkpoint. Zero selects all.",
    )
    parser.add_argument("--model", choices=sorted(CORES))
    parser.add_argument("--site", choices=["wind_farm_A", "wind_farm_B", "kelmarsh"])
    parser.add_argument(
        "--horizon", type=int, choices=[1, 4, 16, 48], help="Horizon in 15 min steps"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--faults",
        action="store_true",
        help="Also evaluate all fault scenarios for the Wind Farm A 4 h runs",
    )
    parser.add_argument(
        "--report", type=Path, help="Optional JSON file for inference checks"
    )
    args = parser.parse_args()
    if args.train:
        return refit(readj(args.train), args.output.resolve() if args.output else None)
    if args.sample < 0:
        parser.error("Sample must be nonnegative")
    os.chdir(ROOT)
    torch.set_num_threads(2)
    selected = []
    for entry in readj(ARCHIVE / "runs.json"):
        path = ROOT / entry["config"]
        cfg = readj(path)
        ex = cfg["experiment"]
        seed = ex["seeds"][0]
        if any(
            v is not None and v != w
            for v, w in [
                (args.site, ex["site"]),
                (args.model, ex["model"]),
                (args.horizon, ex["horizon"]),
                (args.seed, seed),
            ]
        ):
            continue
        assert sha(path) == entry["config_sha256"] and cfg == readj(
            ARCHIVE / entry["directory"] / "config.json"
        )
        selected.append((ex["site"], ex["horizon"], entry["directory"], cfg))
    if not selected:
        parser.error("No matching forecast configurations")
    prev = None
    reports = {}
    for site, h, key, cfg in sorted(selected):
        if prev != (site, h):
            d = Bank(cfg, args.device)
            prev = (site, h)
        if d.dim != len(cfg["data"]["revision_protocol"]["nwp_feature_columns"]) + 3:
            raise ValueError("Unexpected NWP dimension")
        model = WindAdapter(cfg["experiment"]["model"], d.dim).to(args.device)
        validate_settings(cfg, model)
        folder = ARCHIVE / key
        info = readj(folder / "validation.json")
        for filename, digest in [
            ("weights_best.pt", "weights_sha256"),
            ("predictions.npz", "predictions_sha256"),
            ("fault_forecasts.npz", "fault_forecasts_sha256"),
        ]:
            if digest in info:
                assert sha(folder / filename) == info[digest]
        model.load_state_dict(
            torch.load(
                folder / "weights_best.pt", map_location=args.device, weights_only=True
            )
        )
        reports[key] = replay(model, d, folder, args.sample, args.faults)
        print(key, reports[key], flush=True)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(reports, indent=2) + "\n", encoding="utf-8"
            )
    print(f"Checked {len(reports)} validation-selected models.")


if __name__ == "__main__":
    main()
