"""Check the shared input path, train one model, or evaluate a stored checkpoint."""

import argparse, shutil
from matched import *
from pieef.baselines import _iter_flat_xy


def probe(b, typ, device, seed):
    set_seed(seed)
    m = dl_model(b, typ, seed, device) if typ != GB else None
    loader = Paired(b, typ, seed, device, m)
    if typ == AC:
        sample = next(iter(loader))
        m._decoder(sample[0].shape[1], device)
        assert m.hist_proj.in_features == 16 and m.target_proj.in_features == 12
    if typ == GB:
        print("Tree settings", tree_opts(seed, 2))
        for ix, (x, y, n) in enumerate(_iter_flat_xy(loader)):
            loader.audit.packed(x, y)
            if ix >= 2:
                break
    else:
        for ix, data in enumerate(loader):
            if typ == PI:
                x, pm, wm = loader.corrupt(data)
                loader.received(*x, pm, wm)
                p, w, h, f, y = x
                from pieef.train_main import _stage3_features

                feats = _stage3_features(m, p, w, h, "joint", force_power_mask=pm, force_wind_mask=wm)
                v, phys = m.forward_stage2_calibration(w, f)
                pred = m.forward_stage3_forecast(feats, v, phys, f, hist_power=p, hist_power_mask=pm)
                aux = m.forward_stage1_reconstruct(*data[:3])[0]
            else:
                p, w, h, f, y = data
                pred = m(p, x_w=w, x_n_hist=h, x_nwp_target=f)
                aux = 0.0
            ok = torch.isfinite(y)
            loss = (pred[ok] - y[ok]).abs().mean() + 0.05 * aux
            assert torch.isfinite(loss)
            loss.backward()
            assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None)
            m.zero_grad(set_to_none=True)
            if ix >= 2:
                break
    print("Input path verified", typ, seed, loader.audit.summary(), flush=True)
    return loader.audit.summary()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "run", "evaluate", "replay"))
    parser.add_argument("model", choices=(*MODELS, "all"))
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--out", type=Path, default=BASE / "artifacts/matched")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    print("Start", args, flush=True)
    torch.set_num_threads(2)
    model = args.model
    seed = args.seed
    device = torch.device("cpu" if model == GB else args.device)
    if device.type == "cuda":
        assert torch.cuda.is_available()
        print("Device", torch.cuda.get_device_name(0), torch.cuda.mem_get_info(), flush=True)
    b = load_bundle()
    if args.action == "check":
        if model == "all":
            a = [probe(b, t, torch.device("cpu") if t == GB else device, seed) for t in MODELS]
            assert a[0] == a[1] == a[2]
        else:
            probe(b, model, device, seed)
        print("PROBE OK", model, seed, flush=True)
        return
    assert model in MODELS
    folder = args.out / f"{model}_{seed}"
    fitted = None
    if args.action == "replay":
        source = BASE / "assets/r2_4h/matched" / folder.name
        cert = json.loads((source / "complete.json").read_text(encoding="utf8"))
        folder.mkdir(parents=True, exist_ok=False)
        for name, checksum in cert["hashes"].items():
            if name in ("predictions.npz", "metrics.json", "test_inputs.json"):
                continue
            assert sha(source / name) == checksum
            shutil.copyfile(source / name, folder / name)
    if args.action == "run":
        fitted = fit(b, model, seed, device, folder, args.jobs)
    assert (folder / "trained.json").is_file() and not (folder / "complete.json").exists()
    tr = json.loads((folder / "trained.json").read_text(encoding="utf8"))
    assert (
        tr["model"] == model
        and tr["seed"] == seed
        and tr["weights_sha256"] == sha(folder / tr["weights"])
    )
    evaluate(b, model, seed, device, folder, args.jobs, original=fitted)
    if args.action == "replay":
        ref = json.loads((source / "metrics.json").read_text(encoding="utf8"))
        got = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
        assert len(ref) == len(got) == 40
        for a, b in zip(ref, got):
            assert (a["scenario"], a["n"]) == (b["scenario"], b["n"])
            for name in ("nrmse_pct", "nmae_pct"):
                np.testing.assert_allclose(a[name], b[name], rtol=0, atol=0.002)
        print("All archived and replayed errors agree to within 0.002 percentage points.")


if __name__ == "__main__":
    main()
