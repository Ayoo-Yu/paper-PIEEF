"""R2 probability module. Layers augment a frozen R1 point forecaster."""

from pathlib import Path
import sys, os, time, json, hashlib, math, platform, csv, contextlib, shutil
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "matched"
sys.path.insert(0, str(PKG))
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from matched import (
    PI,
    SEEDS,
    SCENARIOS,
    sha,
    Windows,
    ForecastCorruption,
    load_fitted,
    load_bundle,
    set_seed,
    save_json,
    predict,
    T,
    L,
    H,
    K,
    M,
    metric,
    CFG,
)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(p, obj):
    path = Path(p)
    tmp = path.with_suffix(".part")
    save_json(tmp, obj)
    tmp.replace(path)


def savearr(p, **obj):
    path = Path(p)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **obj)
    tmp.replace(path)


def csvout(p, records):
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        c = csv.DictWriter(f, fieldnames=list(records[0]))
        c.writeheader()
        c.writerows(records)


ROOT = HERE.parents[1]
PROTOCOL_FILE = ROOT / "configs/r2/quantiles/protocol.json"
PROTOCOL = read(PROTOCOL_FILE)
REF = ROOT / "assets/r2_4h/original"
RECORDS = read(REF / "manifest.json")
RESULTS = ROOT / "artifacts/quantiles"
LEVELS = PROTOCOL["quantiles"]
NFEAT = 128 + 1 + K + 1 + 1
BATCH = PROTOCOL["batch"]
assert PROTOCOL["seeds"] == list(SEEDS) and BATCH == 16 and NFEAT == 143
assert PROTOCOL["horizon"] == H == 16 and T == 29 and L == 96 and len(LEVELS) == 21
assert LEVELS == [0.01] + [x / 20 for x in range(1, 20)] + [0.99]


def verify_package():
    assert (
        sha(REF / "truth.npz") == RECORDS["truth_sha256"]
        and sha(M / "inputs.npz") == RECORDS["inputs_sha256"]
    )


def digest_state(model):
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


class Frozen:
    def __init__(self, b, seed, device):
        self.seed = seed
        self.d = REF / str(seed)
        self.device = device
        self.r = RECORDS["records"][str(seed)]
        for n, val in self.r["files"].items():
            assert sha(self.d / n) == val, n
        assert self.r["best_sha256"] == sha(self.d / "weights_best.pt")
        self.model = model = load_fitted(b, PI, seed, self.d, device)
        model.eval()
        model.requires_grad_(False)
        assert not model.joint_masking and model.d_model == 128
        self.state = digest_state(model)
        self.capture = []
        self.handle = model.graph.register_forward_hook(self._hook)

    def _hook(self, module, args, out):
        self.capture.append(out.detach())

    def unchanged(self):
        assert not self.model.training and not self.capture
        assert all(not p.requires_grad and p.grad is None for p in self.model.parameters())
        assert digest_state(self.model) == self.state

    @torch.no_grad()
    def extract(self, batch, pm=None, wm=None):
        p, w, hn, tn, _ = batch
        m = self.model
        assert not m.training and not self.capture
        _, feat, _, _ = m.forward_stage1_reconstruct(p, w, hn, force_mask=pm, force_wind_mask=wm)
        v, phys = m.forward_stage2_calibration(w, tn)
        pred = m.forward_stage3_forecast(feat, v, phys, tn, hist_power=p, hist_power_mask=pm)
        assert len(self.capture) == 1
        graph = self.capture.pop()
        x = torch.cat((graph, v, tn, phys, pred.clamp_min(0.0).unsqueeze(-1)), dim=-1)
        assert x.shape == (p.shape[0], T, NFEAT)
        return x

    def close(self):
        self.unchanged()
        self.handle.remove()


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(NFEAT))
        self.register_buffer("scale", torch.ones(NFEAT))
        self.register_buffer("tau", torch.tensor(LEVELS, dtype=torch.float32))
        self.register_buffer("steps", torch.tensor([0.05] * 9 + [0.1], dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(NFEAT, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 21)
        )

    @torch.no_grad()
    def normalize_on_train(self, x):
        # Only the clean training feature tensor can enter here.
        assert x.shape == (26500, T, NFEAT) and torch.isfinite(x).all()
        sd, avg = torch.std_mean(x, dim=(0, 1), unbiased=False)
        self.mu.copy_(avg)
        self.scale.copy_(sd.clamp_min(1e-5))

    def forward(self, x):
        z = self.net((x - self.mu) / self.scale)
        med = x[..., -1:] + 0.08 * z[..., 0:1]
        low = torch.cumsum(F.softplus(z[..., 1:11] - 1.0) * self.steps, dim=-1)
        high = torch.cumsum(F.softplus(z[..., 11:21] - 1.0) * self.steps, dim=-1)
        return torch.cat((med - low.flip(-1), med, med + high), dim=-1)

    def loss(self, x, y):
        q = self(x)
        valid = torch.isfinite(y)
        err = torch.where(valid, y, 0.0).unsqueeze(-1) - q
        pin = torch.maximum(self.tau * err, (self.tau - 1.0) * err)
        per_target = torch.where(valid, pin.mean(-1), 0.0)
        return per_target.sum(), valid.sum()


def check_replay(pred, ref, tag):
    assert pred.shape == ref.shape == (7604, 29) and np.isfinite(pred).all()
    diff = np.abs(pred.astype("float64") - ref)
    assert diff.max() <= 1e-5, (tag, diff.max())
    return dict(max_diff_pu=float(diff.max()), mae_vs_ref_pu=float(diff.mean()))
