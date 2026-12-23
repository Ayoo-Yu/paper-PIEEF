"""Wind Farm A, h=16. One immutable pair per origin and seed. No experiment selection here."""

import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch, yaml

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "src"))
from pieef.revision_data import build_revision_bundle
from pieef.forecast_corruption import ForecastCorruption
from pieef.faults import _nearest_turbines, _sample_rng, _fault_steps, apply_fault
from r1_scenarios import scada_scenarios

SEEDS = (13, 42, 3407)
T, L, K, H = 29, 96, 12, 16
NFEAT = L * (K + 4) + K
M = BASE / "configs/r2/matched"
SCENARIOS = [dict(name="normal", kind="normal")] + scada_scenarios()
assert len(SCENARIOS) == 40 == len(set(s["name"] for s in SCENARIOS))
CFG = yaml.safe_load((BASE / "configs/vf_main_h16.yaml").read_text(encoding="utf8"))


def save_json(f, obj):
    Path(f).write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.item() if hasattr(x, "item") else str(x),
        ),
        encoding="utf8",
    )


def sha(f):
    with open(f, "rb") as h:
        return (
            hashlib.file_digest(h, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(h.read()).hexdigest()
        )


def raw_bundle():
    c = CFG["data"]
    return build_revision_bundle(
        BASE / c["scada_path"],
        BASE / c["turbines_path"],
        c["seq_len"],
        H,
        CFG["train"]["batch_size"],
        *c["split"][:2],
        c["capacity_mw"],
        None,
        c["revision_protocol"],
    )


def old_layout(h):
    return np.array([_nearest_turbines(h.coords, T, a, T) for a in range(T)], dtype="int64")


def split_payload(b):
    h = b.handler
    payload = {
        k: getattr(b.train_loader.dataset, k).numpy()
        for k in ("power", "wind", "nwp", "future_nwp", "targets")
    }
    payload.update(
        coords=h.coords,
        scada_w_mean=np.array(h.scada_w_mean),
        scada_w_std=np.array(h.scada_w_std),
        nwp_mean=h.nwp_mean,
        nwp_std=h.nwp_std,
        turbine_ids=h.turbine_ids.astype(str),
    )
    for split in ("train", "val", "test"):
        ds = getattr(b, split + "_loader").dataset
        payload[split + "_indices"] = ds.indices
        meta = h.metadata[split]
        for key in ("origin_timestamp", "timestamp", "target_valid"):
            payload[split + "_" + key] = np.asarray(
                meta[key], dtype=bool if key == "target_valid" else str
            )
        assert np.array_equal(meta["target_valid"], np.isfinite(ds.targets.numpy()[ds.indices]))
    return payload


def freeze(b, destination):
    """Regenerate paired inputs into a new directory, leaving the reference files intact."""
    M = Path(destination)
    M.mkdir(parents=True, exist_ok=False)
    h = b.handler
    payload = split_payload(b)
    assert b.num_turbines == T and b.nwp_dim == K
    assert tuple(len(getattr(b, s + "_loader").dataset) for s in ("train", "val", "test")) == (
        26500,
        3801,
        7604,
    )
    assert payload["test_target_valid"].sum() == 220401
    for k in ("power", "wind", "nwp", "future_nwp"):
        assert np.isfinite(payload[k]).all()
    np.savez_compressed(M / "inputs.npz", **payload)
    order = old_layout(h)
    anchors = np.array(
        [_sample_rng(2026, s).integers(T) for s in payload["test_origin_timestamp"]], dtype=np.int64
    )
    np.savez_compressed(
        M / "test.npz",
        order=order,
        anchors=anchors,
        origin_timestamp=payload["test_origin_timestamp"],
        fault_seed=2026,
    )
    save_json(M / "scenarios.json", SCENARIOS)
    for seed in SEEDS:
        gen = ForecastCorruption("f2_block", h.coords, h.scada_w_std, seed, T, L)
        assert np.array_equal(order, gen.neighbor_order)
        patterns = []
        for origin in payload["train_origin_timestamp"]:
            s = gen.scenario(origin)
            patterns.append(
                [
                    s["anchor_turbine"],
                    s["turbine_count"],
                    s["start_index"],
                    s["duration_steps"],
                    int(s["channels"] == "both"),
                ]
            )
        # Even sample IDs are the original windows, odd IDs their fixed modified copies.
        np.savez_compressed(
            M / f"train_{seed}.npz",
            seed=seed,
            pattern=np.array(patterns, dtype=np.int16),
            fields=["anchor_zero_based", "count", "start_zero_based", "length", "joint"],
            order=order,
            origin_timestamp=payload["train_origin_timestamp"],
            indices=payload["train_indices"],
            weights=np.array([0.5, 0.5]),
        )
    return payload


def load_bundle():
    b = raw_bundle()
    actual = split_payload(b)
    with np.load(M / "inputs.npz") as z:
        assert set(actual) == set(z.files)
        for k, a in actual.items():
            ref = z[k]
            if k in ("nwp", "future_nwp", "nwp_mean", "nwp_std", "wind", "scada_w_std", "scada_w_mean"):
                np.testing.assert_allclose(a, ref, rtol=3e-5, atol=3e-5, err_msg=k)
            else:
                np.testing.assert_array_equal(a, ref, err_msg=k)
        # Pin the actual model arrays to a single float32 realization across OS/library builds.
        for key in ("power", "wind", "nwp", "future_nwp", "targets"):
            x = torch.from_numpy(z[key])
            for split in ("train", "val", "test"):
                setattr(getattr(b, split + "_loader").dataset, key, x)
        for key in ("nwp_mean", "nwp_std", "scada_w_mean", "scada_w_std"):
            v = z[key]
            setattr(b.handler, key, v if v.ndim else float(v))
    assert json.loads((M / "scenarios.json").read_text(encoding="utf8")) == SCENARIOS
    return b


class Windows:
    """Fast gather with exactly the same target-index convention as ForecastWindows."""

    def __init__(self, b, split, device, seed=None):
        self.ds = ds = getattr(b, split + "_loader").dataset
        self.device = device
        self.n = len(ds)
        self.meta = b.handler.metadata[split]
        self.split = split
        self.h = b.handler
        self.index = torch.from_numpy(ds.indices).to(device)
        self.p, self.w, self.nwp, self.target_nwp, self.y = (
            getattr(ds, k).to(device) for k in ("power", "wind", "nwp", "future_nwp", "targets")
        )
        self.times = torch.arange(L, device=device)
        self.wind_std = torch.tensor(self.h.scada_w_std, dtype=torch.float32)
        self.drift = {}
        if split in ("train", "test"):
            with np.load(M / (f"train_{seed}.npz" if split == "train" else "test.npz")) as plan:
                assert np.array_equal(plan["origin_timestamp"], self.meta["origin_timestamp"])
                order = plan["order"]
                assert np.array_equal(order, old_layout(self.h))
                rank = np.argsort(order, axis=1)
                if split == "train":
                    assert plan["seed"] == seed and np.array_equal(plan["indices"], ds.indices)
                    pattern = plan["pattern"].astype(np.int64)
                    self.pattern = torch.from_numpy(pattern).to(device)
                    selected = rank[pattern[:, 0]] < pattern[:, 1, None]
                    self.affected = torch.from_numpy(selected).to(device)
                else:
                    assert plan["fault_seed"] == 2026
                    self.ranks = torch.from_numpy(rank[plan["anchors"]]).to(device)
                    for spec in SCENARIOS:
                        if spec["kind"] == "drift":
                            start, end = _fault_steps(spec, L)
                            ramp = torch.linspace(1.0 / (end - start), 1.0, end - start)
                            self.drift[spec["name"]] = (
                                float(spec["drift_ms"]) * ramp / self.wind_std
                            ).to(device)

    def clean(self, ids):
        targets = self.index[ids]
        hist = targets[:, None] - (H + L - 1) + self.times
        return (
            self.p[hist].transpose(1, 2).unsqueeze(-1),
            self.w[hist].transpose(1, 2).unsqueeze(-1),
            self.nwp[hist][:, None].expand(-1, T, -1, -1),
            self.target_nwp[targets][:, None].expand(-1, T, -1),
            self.y[targets],
        )

    def paired(self, batch, flat):
        p, w, hn, tn, y = batch
        ids = flat // 2
        pattern = self.pattern[ids]
        left = pattern[:, 2, None]
        right = left + pattern[:, 3, None]
        idx = self.times[None, :]
        block = ((idx >= left) & (idx < right))[:, None, :, None]
        turbines = self.affected[ids] & (flat % 2 == 1)[:, None]
        pm = block & turbines[:, :, None, None]
        wm = pm & pattern[:, 4, None, None, None].bool()
        # All source windows are finite after R1 causal preprocessing. No observation before t=0 in a window.
        start = left[:, :, None, None]
        pos = (start - 1).clamp_min(0).expand(-1, T, -1, -1)

        def fill(v, m):
            value = torch.where(start > 0, v.gather(2, pos), 0.0)
            return torch.where(m, value, v)

        return (fill(p, pm), fill(w, wm), hn, tn, y), pm.float(), wm.float()

    def evaluate(self, ids, spec):
        p, w, hn, tn, y = clean = self.clean(ids)
        pm = torch.zeros_like(p)
        wm = torch.zeros_like(w)
        kind = spec["kind"]
        if kind == "normal":
            return clean, pm, wm
        start, end = _fault_steps(spec, L)
        assert end == L
        affected = (self.ranks[ids] < spec["turbine_count"])[:, :, None, None]
        if kind == "drift":
            w = w.clone()
            change = self.drift[spec["name"]][None, None, :, None]
            w[:, :, start:end] += affected * change
        else:
            assert kind in ("missing", "frozen")
            inblock = (self.times >= start)[None, None, :, None]
            mask = affected & inblock

            def fill(v):
                return torch.where(mask, v[:, :, start - 1 : start] if start else 0.0, v)

            p = fill(p)
            if kind == "missing":
                pm = mask.float()
            if spec["channels"] == "both":
                w = fill(w)
                if kind == "missing":
                    wm = mask.float()
        return (p, w, hn, tn, y), pm, wm


def baseline(batch, pm, wm):
    p, w, hn, tn, y = batch
    return p, w, torch.cat([hn, pm, wm], -1), tn, y


def features(hist, tn):
    return torch.cat([hist.reshape(-1, L * (K + 4)), tn.reshape(-1, K)], 1).contiguous()


def paired_epoch(n, seed, epoch):
    # Identical supervised-forecast sample order for the two neural models and the tree's only pass.
    order = np.random.default_rng([seed, epoch, 16]).permutation(n)
    return np.stack([order * 2, order * 2 + 1], axis=1).reshape(-1)


def metric(y, pred):
    valid = np.isfinite(y)
    assert y.shape == pred.shape and np.isfinite(pred).all()
    err = pred.astype(np.float64)[valid] - y.astype(np.float64)[valid]
    return dict(
        n=int(valid.sum()),
        nrmse_pct=float(np.sqrt(np.mean(err**2)) * 100),
        nmae_pct=float(np.mean(np.abs(err)) * 100),
    )
