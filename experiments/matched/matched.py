"""Frozen R2 forecasters, supervised loaders and portable inference for Table S14."""

from paired_data import *
import time, os, sys, math
from pieef.core import set_seed
from pieef.artifacts import save_preprocessing
from pieef.model_factory import build_main_model
from pieef.power_training_stats import check_model_training_statistics
from pieef.train_main import train_multistep, TrainConfig
from pieef.baselines import (
    ACFormerModel,
    DLTrainConfig,
    train_dl_model,
    _iter_flat_xy,
    lightgbm_loss_options,
)
import lightgbm as lgb

PI = "PI-EEF"
AC = "ACFormer"
GB = "LightGBM"
MODELS = (PI, AC, GB)
BATCH = 16


def config(typ, seed):
    assert typ in MODELS and seed in SEEDS
    if typ == PI:
        return CFG
    (path,) = (BASE / "configs/main_baselines").glob(f"main_{typ}_h16_s{seed}_*.json")
    data = json.loads(path.read_text(encoding="utf8"))
    assert data["experiment"]["horizon"] == 16 and data["experiment"]["seeds"] == [seed]
    assert data["train"]["batch_size"] == BATCH
    return data


def dl_model(b, typ, seed, device):
    c = config(typ, seed)
    if typ == PI:
        return build_main_model(b, L, c["model"], device)
    assert typ == AC
    opts = dict(c["model"]["architecture"])
    opts["seq_len"] = L
    return ACFormerModel(**opts, nwp_dim=b.nwp_dim, history_flags=True).to(device)


def tree_opts(seed, jobs):
    opts = dict(config(GB, seed)["model"]["architecture"])
    assert opts["objective"] == lightgbm_loss_options(None, 0.1)["objective"] == "regression"
    opts.update(
        random_state=int(seed), verbosity=-1, force_col_wise=True, histogram_pool_size=64, n_jobs=jobs
    )
    return opts


def load_fitted(b, typ, seed, folder, device, jobs=1):
    folder = Path(folder)
    if typ == GB:
        return lgb.Booster(model_file=str(folder / "model.txt"))
    model = dl_model(b, typ, seed, device)
    if typ == AC:
        model._decoder(T, device)
    model.load_state_dict(
        torch.load(folder / "weights_best.pt", map_location=device, weights_only=True), strict=True
    )
    if typ == PI:
        check_model_training_statistics(model, b)
    return model.eval()


class InputAudit:
    """Hash the arrays *after* model-specific input packing. Order is origins, turbines, lag, fields."""

    def __init__(self, train):
        self.train = train
        self.fps = {
            k: hashlib.sha256() for k in ("window_ids", "valid", "features", "labels", "all_features")
        }
        self.windows = 0
        self.valid = 0
        self.rows = 0
        self.pm = 0
        self.wm = 0
        self.batches = 0

    def begin(self, ids, y):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.y = y

    def update(self, key, arr):
        self.fps[key].update(np.ascontiguousarray(arr).view(np.uint8))

    def packed(self, x, y):
        assert x.dtype == y.dtype == np.float32 and x.shape == (len(self.ids) * T, NFEAT)
        y = y.reshape(-1)
        valid = np.isfinite(y)
        self.update("window_ids", self.ids)
        self.update("valid", valid)
        self.update("all_features", x)
        (
            self.update("features", x[valid] if self.train and not valid.all() else x)
            if self.train
            else None
        )
        self.update("labels", y[valid] if self.train else np.where(valid, y, 0.0))
        self.windows += len(self.ids)
        self.valid += int(valid.sum())
        self.rows += len(x)
        history = x[:, :-K].reshape(-1, L, K + 4)
        self.pm += int(history[:, :, K + 2].sum(dtype=np.float64))
        self.wm += int(history[:, :, K + 3].sum(dtype=np.float64))
        self.batches += 1

    def ac(self, hist, target):
        self.packed(features(hist, target).detach().cpu().numpy(), self.y.detach().cpu().numpy())

    def pi(self, p, w, hn, tn, y, pm, wm):
        self.y = y
        self.ac(torch.cat([p, w, hn, pm, wm], -1), tn)

    def summary(self):
        hashes = {k: f.hexdigest() for k, f in self.fps.items() if self.train or k != "features"}
        return dict(
            windows=self.windows, rows=self.rows, valid=self.valid, pm=self.pm, wm=self.wm, sha256=hashes
        )


class Paired:
    paired_loader = True

    def __init__(self, b, typ, seed, device, model=None, batch=BATCH):
        self.w = Windows(b, "train", device, seed)
        self.typ = typ
        self.seed = seed
        self.batch = batch
        self.model = model
        self.device = device
        self.n = self.w.n * 2
        self.epochs = 0
        self.audit = InputAudit(True)
        self.probe = typ == AC  # R1 train_dl_model peeks once to prepare the decoder before Adam.
        self.epoch_orders = []

    def __len__(self):
        return math.ceil(self.n / self.batch)

    def __iter__(self):
        if self.probe:
            self.probe = False
            x = self.w.clean(torch.arange(1, device=self.device))
            yield baseline(x, torch.zeros_like(x[0]), torch.zeros_like(x[1]))
            return
        epoch = self.epochs
        order = paired_epoch(self.w.n, self.seed, epoch)
        assert np.array_equal(np.sort(order), np.arange(self.n))
        self.epoch_orders.append(hashlib.sha256(order.tobytes()).hexdigest())
        self.epochs += 1
        if self.typ == AC and epoch == 0:
            self.model.trace_inputs = self.audit.ac
        for pos in range(0, self.n, self.batch):
            self.ids = order[pos : pos + self.batch]
            self.flat = torch.from_numpy(self.ids).to(self.device)
            clean = self.w.clean(self.flat // 2)
            if epoch == 0:
                self.audit.begin(self.ids, clean[-1])
            if self.typ == PI:
                yield clean
            else:
                x, pm, wm = self.w.paired(clean, self.flat)
                yield baseline(x, pm, wm)
        if self.typ == AC:
            self.model.trace_inputs = None
        if epoch == 0 and self.typ != GB:
            assert self.audit.windows == self.n and self.audit.valid == 1535332
            print("Verified supervised pass", self.typ, self.audit.summary(), flush=True)

    def corrupt(self, clean):
        return self.w.paired(clean, self.flat)

    def received(self, *args):
        self.audit.pi(*args)


class Val:
    def __init__(self, b):
        self.loader = b.val_loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for x in self.loader:
            yield baseline(x, torch.zeros_like(x[0]), torch.zeros_like(x[1]))


def fit_tree(b, loader, seed, jobs, folder):
    nvalid = 2 * int(b.handler.metadata["train"]["target_valid"].sum())
    X = np.empty((nvalid, NFEAT), dtype="float32")
    Y = np.empty(nvalid, dtype="float32")
    pos = 0
    for j, (x, y, n) in enumerate(_iter_flat_xy(loader, drop_invalid_targets=False)):
        assert n == T
        loader.audit.packed(x, y)
        valid = np.isfinite(y)
        end = pos + int(valid.sum())
        X[pos:end] = x[valid]
        Y[pos:end] = y[valid]
        pos = end
        if j % 150 == 0:
            print("Tree matrix", pos, "/", nvalid, flush=True)
    assert pos == nvalid and loader.audit.valid == nvalid and loader.audit.windows == loader.n
    assert hashlib.sha256(memoryview(X)).hexdigest() == loader.audit.fps["features"].hexdigest()
    assert hashlib.sha256(memoryview(Y)).hexdigest() == loader.audit.fps["labels"].hexdigest()
    save_json(folder / "train_inputs.json", loader.audit.summary())
    print("Tree matrix verified", X.shape, flush=True)
    opts = tree_opts(seed, jobs)
    tic = time.perf_counter()
    reg = lgb.LGBMRegressor(**opts)

    def report(env):
        if (env.iteration + 1) % 10 == 0:
            print(
                "Boosting", env.iteration + 1, "elapsed", round(time.perf_counter() - tic, 2), flush=True
            )

    reg.fit(X, Y, callbacks=[report])
    model = reg.booster_
    model.save_model(str(folder / "model.txt"))
    assert model.num_feature() == NFEAT and model.num_trees() == 300
    return model, dict(
        params=opts, train_rows=nvalid, trees=model.num_trees(), features=model.num_feature(), loss="mse"
    )


def fit(b, typ, seed, device, folder, jobs=1):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    c = config(typ, seed)
    save_json(
        folder / "config.json",
        dict(
            model=typ,
            seed=seed,
            horizon_steps=H,
            source_config=c,
            supervised_windows="one clean & one fixed masked per origin",
            history_features=[
                "power",
                "wind",
                *b.handler.feature_columns,
                "removed_power",
                "removed_wind",
            ],
            target_weather=b.handler.feature_columns,
            shared_inputs={
                f.name: sha(f)
                for f in (
                    M / "inputs.npz",
                    M / "test.npz",
                    M / "scenarios.json",
                    M / f"train_{seed}.npz",
                )
            },
            device=str(device),
            python=sys.version.split()[0],
            torch=torch.__version__,
            lightgbm=lgb.__version__,
            numpy=np.__version__,
            gpu=torch.cuda.get_device_name(device) if typ != GB else None,
        ),
    )
    save_preprocessing(folder, b, revin_missing_policy="train_stats_20" if typ == PI else "legacy")
    tic = time.perf_counter()
    model = None if typ == GB else dl_model(b, typ, seed, device)
    train = Paired(b, typ, seed, device, model, batch=128 if typ == GB else BATCH)
    if typ == PI:
        opts = {k: v for k, v in c["train"].items() if k in TrainConfig.__dataclass_fields__}
        cfg = TrainConfig(**opts, checkpoint_dir=str(folder), log_every_batches=250)
        model, summary = train_multistep(
            model, b.train_loader, b.val_loader, device, cfg, corruption=train
        )
        assert train.epochs <= cfg.epochs_stage3 and summary["best_epoch"] >= 1
    elif typ == AC:
        opts = {k: v for k, v in c["train"].items() if k in DLTrainConfig.__dataclass_fields__}
        cfg = DLTrainConfig(**opts)
        model = train_dl_model(
            model,
            train,
            device,
            cfg,
            progress_label=f"{typ}_{seed}",
            val_loader=Val(b),
            checkpoint_dir=folder,
        )
        summary = model.training_summary
        assert summary["loss_name"] == "l1" and train.epochs == summary["epochs_run"]
    else:
        model, summary = fit_tree(b, train, seed, jobs, folder)
    assert train.epochs >= 1 and train.audit.windows == train.n and train.audit.valid == 1535332
    if typ != GB:
        save_json(folder / "training_timing.json", model.training_timing)
    weight = folder / ("model.txt" if typ == GB else "weights_best.pt")
    save_json(folder / "train_inputs.json", train.audit.summary())
    save_json(
        folder / "trained.json",
        dict(
            model=typ,
            seed=seed,
            elapsed_s=time.perf_counter() - tic,
            epochs=train.epochs,
            epoch_order_sha256=train.epoch_orders,
            summary=summary,
            weights_sha256=sha(weight),
            weights=weight.name,
        ),
    )
    print(
        "Training complete",
        typ,
        seed,
        "epochs",
        train.epochs,
        "s",
        round(time.perf_counter() - tic, 1),
        flush=True,
    )
    return model


def predict(model, typ, batch, pm, wm, audit=None, jobs=1):
    p, w, hn, tn, y = batch
    if typ == GB:
        x, target, n = next(_iter_flat_xy([baseline(batch, pm, wm)]))
        if audit is not None:
            audit.packed(x, target)
        return model.predict(x, num_threads=jobs).reshape(-1, T)
    if typ == AC:
        model.trace_inputs = audit.ac if audit else None
        try:
            xp, xw, h, f, _ = baseline(batch, pm, wm)
            pred = model(xp, x_w=xw, x_n_hist=h, x_nwp_target=f)
        finally:
            model.trace_inputs = None
    else:
        assert typ == PI and not model.joint_masking
        if audit is not None:
            audit.pi(p, w, hn, tn, y, pm, wm)
        pm = pm if bool(pm.any()) else None
        wm = wm if bool(wm.any()) else None
        _, feat, _, _ = model.forward_stage1_reconstruct(p, w, hn, force_mask=pm, force_wind_mask=wm)
        v, phys = model.forward_stage2_calibration(w, tn)
        pred = model.forward_stage3_forecast(feat, v, phys, tn, hist_power=p, hist_power_mask=pm)
    return pred.detach().cpu().numpy()


@torch.no_grad()
def evaluate(b, typ, seed, device, folder, jobs=1, original=None):
    folder = Path(folder)
    model = load_fitted(b, typ, seed, folder, device, jobs)
    test = Windows(b, "test", device)
    if original is not None:
        if typ != GB:
            original.eval()
        ids = torch.arange(16, device=device)
        for s in [SCENARIOS[0], SCENARIOS[14], SCENARIOS[-1]]:
            batch, pm, wm = test.evaluate(ids, s)
            ref = predict(original, typ, batch, pm, wm, jobs=jobs)
            pred = predict(model, typ, batch, pm, wm, jobs=jobs)
            np.testing.assert_allclose(pred, ref, rtol=1e-6, atol=1e-6)
    n = test.n
    y = test.ds.targets.numpy()[test.ds.indices]
    assert np.array_equal(np.isfinite(y), test.meta["target_valid"])
    size = 128 if typ == GB else (64 if typ == AC else 16)
    scores = []
    audits = {}
    tic = time.perf_counter()
    cached = folder / "scenarios"
    cached.mkdir(exist_ok=True)
    pred_list = []
    for ix, s in enumerate(SCENARIOS):
        label = s["name"]
        done = cached / f"{ix:02d}.npz"
        if not done.exists():
            audit = InputAudit(False)
            pieces = []
            for offset in range(0, n, size):
                idx = np.arange(offset, min(n, offset + size), dtype=np.int64)
                batch, pm, wm = test.evaluate(torch.from_numpy(idx).to(device), s)
                audit.begin(idx, batch[-1])
                pieces.append(predict(model, typ, batch, pm, wm, audit, jobs))
            pred = np.maximum(0.0, np.concatenate(pieces, axis=0))
            assert pred.shape == (n, T) and np.isfinite(pred).all()
            with (done.with_suffix(".tmp")).open("wb") as f:
                np.savez(f, name=label, pred=pred, audit=json.dumps(audit.summary()))
            done.with_suffix(".tmp").replace(done)
        with np.load(done) as f:
            assert str(f["name"]) == label
            pred = f["pred"]
            audits[label] = qa = json.loads(str(f["audit"]))
        assert qa["windows"] == n and qa["valid"] == 220401
        if s["kind"] != "missing":
            assert qa["pm"] == qa["wm"] == 0
        else:
            count = n * s["turbine_count"] * 4 * s["duration_hours"]
            assert qa["pm"] == count and qa["wm"] == (count if s["channels"] == "both" else 0)
        scores.append(dict(model=typ, seed=seed, scenario=label, **metric(y, pred)))
        pred_list.append(pred)
        print(
            "Test",
            typ,
            seed,
            ix,
            label,
            round(scores[-1]["nrmse_pct"], 5),
            round(scores[-1]["nmae_pct"], 5),
            "elapsed",
            round(time.perf_counter() - tic, 1),
            flush=True,
        )
    save_json(folder / "test_inputs.json", audits)
    save_json(folder / "metrics.json", scores)
    np.savez_compressed(
        folder / "predictions.npz",
        origin_timestamp=test.meta["origin_timestamp"].astype(str),
        timestamp=test.meta["timestamp"].astype(str),
        turbine_ids=b.handler.turbine_ids.astype(str),
        target_indices=test.ds.indices,
        seed=seed,
        model=typ,
        horizon=H,
        scenarios=[s["name"] for s in SCENARIOS],
        test_fault_seed=2026,
        target_valid=test.meta["target_valid"],
        target_pu=y,
        pred_pu=np.stack(pred_list),
    )
    required = [
        "config.json",
        "train_inputs.json",
        "trained.json",
        "metrics.json",
        "predictions.npz",
        "test_inputs.json",
        "preprocessing.npz",
        "data_protocol.json",
        "model.txt" if typ == GB else "weights_best.pt",
    ]
    save_json(
        folder / "complete.json",
        dict(
            model=typ,
            seed=seed,
            scenarios=40,
            seconds=time.perf_counter() - tic,
            hashes={f: sha(folder / f) for f in required},
        ),
    )
    print("Complete", typ, seed, flush=True)
