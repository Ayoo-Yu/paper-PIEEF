from heads import *
import argparse


def gather(windows, backbone, split):
    """Eval mode: index clean frozen features once. No targets or event labels as features."""
    assert windows.split == split
    device = backbone.device
    out = torch.empty((windows.n, T, NFEAT), device=device)
    for i in range(0, windows.n, BATCH):
        idx = torch.arange(i, min(i + BATCH, windows.n), device=device)
        out[i : i + BATCH] = backbone.extract(windows.clean(idx))
    assert torch.isfinite(out).all()
    return out


def check_backbone(b, backbone):
    t = Windows(b, "test", backbone.device)
    before = gather(t, backbone, "test")[..., -1].cpu().numpy()
    d = backbone.d
    with np.load(d / "predictions.npz", allow_pickle=False) as z:
        v = check_replay(before, z["y_pred_mw"] / 2.0, "R1 normal")
    test = check_replay(before, np.load(d / "point_replay_pu.npy", mmap_mode="r")[0], "R1 repeat normal")
    backbone.unchanged()
    return dict(original=v, reinferred=test, parameters_sha256=backbone.state)


def apply_f2(windows, ids, gen, backbone, clean):
    # Use R1's exact dynamic sampler on its native CPU inputs, then move only the
    # corrupted history and weather data required by the frozen network to the device.
    inputs = windows.clean(ids)
    mixed, pm, wm = gen.corrupt(inputs)
    if pm is None:
        return clean[ids.to(backbone.device)]
    x = tuple(u.to(backbone.device) for u in mixed[:4]) + (None,)
    return backbone.extract(x, pm.to(backbone.device), wm.to(backbone.device))


@torch.no_grad()
def loss_val(head, x, y):
    head.eval()
    total = torch.zeros(2, device=x.device, dtype=torch.float64)
    for j in range(0, len(y), 128):
        loss, n = head.loss(x[j : j + 128], y[j : j + 128])
        total[0] += loss
        total[1] += n
    assert int(total[1]) == int(torch.isfinite(y).sum())
    return float((total[0] / total[1]).item())


def smoke(b, backbone):
    # Shape, finite loss, original sampler and gradient checks. No optimizer step.
    dev = backbone.device
    test = Windows(b, "test", dev)
    ids = torch.arange(0, 16, device=dev)
    origs = np.load(backbone.d / "point_replay_pu.npy", mmap_mode="r")
    for j in [0, 1, 16, 32, 33, 37, 39]:
        s = SCENARIOS[j]
        data, pm, wm = test.evaluate(ids, s)
        x = backbone.extract(
            data, pm if s["kind"] == "missing" else None, wm if s["kind"] == "missing" else None
        )
        assert x.shape == (16, T, 143) and torch.isfinite(x).all()
        np.testing.assert_allclose(x[..., -1].cpu().numpy(), origs[j, :16], atol=1e-5, rtol=1e-5)
    t = Windows(b, "train", torch.device("cpu"), backbone.seed)
    gen = ForecastCorruption("f2_block", b.handler.coords, b.handler.scada_w_std, backbone.seed, T, L)
    q = Head().to(dev)
    clean = backbone.extract(tuple(k.to(dev) for k in t.clean(ids.cpu())))
    for j in range(20):
        x = apply_f2(t, ids.cpu(), gen, backbone, clean)
        if 0 < gen.counts["corrupted_batches"] < gen.counts["batches"]:
            break
    assert 0 < gen.counts["corrupted_batches"] < gen.counts["batches"]
    out = q(x)
    assert (
        out.shape == (16, T, 21) and torch.isfinite(out).all() and (out[..., 1:] >= out[..., :-1]).all()
    )
    sample = t.clean(ids.cpu())[-1].to(dev).clone()
    sample[0, 0] = float("nan")
    loss, n = q.loss(x, sample)
    loss = loss / n
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in q.parameters())
    original = sample.cpu().numpy().reshape(-1)
    v = np.isfinite(original)
    u = original[v, None] - out.detach().cpu().numpy().reshape(-1, 21)[v]
    np.testing.assert_allclose(
        loss.detach().item(),
        np.maximum(u * np.array(LEVELS), u * (np.array(LEVELS) - 1)).mean(),
        atol=1e-6,
    )
    alt = sample.clone()
    alt[0, 0] = float("nan")
    assert int(n) == int(torch.isfinite(sample).sum())
    backbone.unchanged()
    print(
        "PROBE OK",
        backbone.seed,
        "point, sequences, labels masked, ordered head, frozen backbone, clean and F2",
        gen.counts,
        flush=True,
    )


def fit(b, seed, dev, d):
    cfg = PROTOCOL
    set_seed(seed)
    base = Frozen(b, seed, dev)
    tic = time.perf_counter()
    replay = check_backbone(b, base)
    print("Replay R1 passed", seed, replay, flush=True)
    d.mkdir(parents=True, exist_ok=False)
    save(
        d / "preflight.json",
        dict(
            seed=seed,
            verified_utc=stamp(),
            checks=replay,
            point_checkpoint=base.r["best_sha256"],
            inputs_sha256=sha(M / "inputs.npz"),
            protocol_sha256=sha(PROTOCOL_FILE),
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(dev),
            code={p.name: sha(p) for p in (HERE / "heads.py", HERE / "fit.py")},
        ),
    )
    t = Windows(b, "train", dev, seed)
    val = Windows(b, "val", dev)
    clean = gather(t, base, "train")
    vx = gather(val, base, "val")
    ytrain = t.y[t.index]
    vy = val.y[val.index]
    windows = Windows(b, "train", torch.device("cpu"), seed)
    assert int(torch.isfinite(ytrain).sum()) == 767666 and not clean.requires_grad
    assert t.n == 26500 and val.n == 3801 and t.index.max() < val.index.min()
    assert t.index.max().item() < int(b.test_loader.dataset.indices.min())
    print(
        "Cached frozen features",
        seed,
        tuple(clean.shape),
        tuple(vx.shape),
        round(time.perf_counter() - tic, 1),
        flush=True,
    )
    head = Head().to(dev)
    head.normalize_on_train(clean)
    assert set(map(id, head.parameters())).isdisjoint(set(map(id, base.model.parameters())))
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    lrplan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=0.00005)
    gen = ForecastCorruption("f2_block", b.handler.coords, b.handler.scada_w_std, seed, T, L)
    rng = np.random.default_rng(seed)
    hist = []
    best = None
    best_loss = float("inf")
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.perf_counter()
        head.train()
        perm = rng.permutation(t.n)
        assert np.array_equal(np.sort(perm), np.arange(t.n))
        tot = torch.zeros(2, device=dev, dtype=torch.float64)
        original_counts = dict(gen.counts)
        lr = opt.param_groups[0]["lr"]
        stream = hashlib.sha256()
        for i in range(0, t.n, BATCH):
            ids = torch.from_numpy(perm[i : i + BATCH])
            x = apply_f2(windows, ids, gen, base, clean)
            stream.update(json.dumps(gen.last_scenarios, sort_keys=True, separators=(",", ":")).encode())
            y = ytrain[ids.to(dev)]
            opt.zero_grad(set_to_none=True)
            cum, n = head.loss(x, y)
            loss = cum / n
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tot[0] += cum.detach()
            tot[1] += n
            if (i // BATCH + 1) % 500 == 0:
                print(
                    "Training", seed, epoch, i + BATCH, round(time.perf_counter() - start, 2), flush=True
                )
        assert int(tot[1]) == 767666
        avg = float((tot[0] / tot[1]).item())
        vl = loss_val(head, vx, vy)
        assert math.isfinite(vl) and math.isfinite(avg)
        lrplan.step()
        cnt = {k: v - original_counts[k] for k, v in gen.counts.items()}
        assert cnt["batches"] == math.ceil(t.n / BATCH)
        hist.append(
            dict(
                epoch=epoch,
                train_pinball=avg,
                val_pinball=vl,
                train_targets=int(tot[1]),
                val_targets=int(torch.isfinite(vy).sum()),
                lr=lr,
                epoch_s=time.perf_counter() - start,
                order_sha256=hashlib.sha256(perm.tobytes()).hexdigest(),
                f2_sha256=stream.hexdigest(),
                **cnt,
            )
        )
        if vl < best_loss:
            best_loss = vl
            best = epoch
            tmp = d / "weights.part"
            torch.save(head.state_dict(), tmp)
            tmp.replace(d / "weights_head.pt")
        save(d / "history.json", hist)
        print(
            "Validation",
            seed,
            epoch,
            "train",
            avg,
            "val",
            vl,
            "best",
            best,
            "s",
            round(hist[-1]["epoch_s"], 2),
            cnt,
            flush=True,
        )
        if epoch - best >= cfg["patience"]:
            break
    base.close()
    head.load_state_dict(
        torch.load(d / "weights_head.pt", weights_only=True, map_location=dev), strict=True
    )
    val_check = loss_val(head, vx, vy)
    assert (
        abs(val_check - best_loss) < 1e-7
        and best == min(hist, key=lambda row: row["val_pinball"])["epoch"]
    )
    save(
        d / "trained.json",
        dict(
            seed=seed,
            epochs=len(hist),
            best_epoch=best,
            validation=best_loss,
            reload_val=val_check,
            completed_utc=stamp(),
            seconds=time.perf_counter() - tic,
            parameters=sum(p.numel() for p in head.parameters()),
            backbone_unchanged=True,
            weights_sha256=sha(d / "weights_head.pt"),
            history_sha256=sha(d / "history.json"),
            inputs_sha256=sha(M / "inputs.npz"),
            protocol_sha256=sha(PROTOCOL_FILE),
            source_sha256=base.r["best_sha256"],
            f2=gen.counts,
        ),
    )
    print("FIT OK", seed, best, best_loss, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["fit", "probe"])
    ap.add_argument("seed", type=int, choices=SEEDS)
    ap.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args()
    torch.set_num_threads(2)
    set_seed(a.seed)
    dev = torch.device(a.device)
    verify_package()
    b = load_bundle()
    if a.action == "probe":
        base = Frozen(b, a.seed, dev)
        smoke(b, base)
        base.close()
    else:
        fit(b, a.seed, dev, a.out / str(a.seed))
