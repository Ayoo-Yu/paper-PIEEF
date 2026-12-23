"""Forward-only timing using a common set of unmodified 4 h forecast origins."""

import os

for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import sys, time, json, hashlib, platform, datetime, csv, argparse, gc, subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "matched"))
import numpy as np, torch, lightgbm
from threadpoolctl import threadpool_info
from matched import (
    PI,
    AC,
    GB,
    load_fitted,
    load_bundle,
    sha,
    Windows,
    baseline,
    _iter_flat_xy,
    T,
    H,
    L,
    SEEDS,
    NFEAT,
    SCENARIOS,
    save_json,
)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def read(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def csvout(file, data):
    with file.open("w", encoding="utf-8-sig", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)


cfg = read(ROOT / "configs/r2/timing/protocol.json")
assert (
    cfg["seeds"] == list(SEEDS)
    and cfg["turbines"] == T == 29
    and cfg["horizon_steps"] == H == 16
    and L == 96
)
assert cfg["num_threads"] == torch.get_num_threads() == torch.get_num_interop_threads() == 1
assert SCENARIOS[0]["kind"] == "normal"


def cpu_name():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    return platform.processor()


def hardware():
    gpu = torch.cuda.get_device_name(0)
    return dict(
        utc=utc(),
        cpu=cpu_name(),
        logical=os.cpu_count(),
        gpu=gpu,
        system=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        n_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        numpy=np.__version__,
        lightgbm=lightgbm.__version__,
        input_dtype="float32",
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        matmul_precision=torch.get_float32_matmul_precision(),
        timer=time.get_clock_info("perf_counter").implementation,
        protocol_sha256=sha(ROOT / "configs/r2/timing/protocol.json"),
        code_sha256=sha(Path(__file__)),
        input_sha256=sha(ROOT / "configs/r2/matched/inputs.npz"),
    )


def infer_pi(m, inputs):
    p, w, hn, tn = inputs
    _, seq, _, _ = m.forward_stage1_reconstruct(p, w, hn)
    v, phys = m.forward_stage2_calibration(w, tn)
    return m.forward_stage3_forecast(seq, v, phys, tn, hist_power=p, hist_power_mask=None).clamp_min(0.0)


def infer_ac(m, inputs):
    p, w, hn, tn = inputs
    return m(p, x_w=w, x_n_hist=hn, x_nwp_target=tn).clamp_min(0.0)


def infer_gb(m, inputs):
    return np.maximum(m.predict(inputs, num_threads=1), 0.0).reshape(-1, T)


def prep(w, model, indices):
    x = w.clean(torch.as_tensor(indices, device=w.device))
    if model == PI:
        arr = x[:4]
    else:
        raw = baseline(x, torch.zeros_like(x[0]), torch.zeros_like(x[1]))
        if model == GB:
            flat, _, n = next(_iter_flat_xy([raw]))
            assert n == T and flat.shape == (len(indices) * 29, NFEAT) and flat.dtype == np.float32
            return np.ascontiguousarray(flat)
        arr = raw[:4]
    assert all(t.dtype == torch.float32 and t.device.type == w.device.type for t in arr)
    return arr


def open_model(b, typ, sd, device, probe):
    root = ROOT / "assets/r2_4h/matched" / f"{typ}_{sd}"
    cert = read(root / "complete.json")
    assert cert["model"] == typ and cert["seed"] == sd and cert["scenarios"] == 40
    weight = "model.txt" if typ == GB else "weights_best.pt"
    code = sha(root / weight)
    assert code == cert["hashes"][weight]
    assert sha(root / "predictions.npz") == cert["hashes"]["predictions.npz"]
    with np.load(root / "predictions.npz") as z:
        assert str(z["scenarios"][0]) == "normal" and int(z["horizon"]) == 16
        assert np.array_equal(z["target_indices"], b.test_loader.dataset.indices)
        expected = z["pred_pu"][0]
    assert expected.shape == (7604, 29)
    # Set LightGBM threads on each prediction call, not via ignored model-file options.
    model = (
        lightgbm.Booster(model_file=str(root / "model.txt"))
        if typ == GB
        else load_fitted(b, typ, sd, root, device, jobs=1)
    )
    params = None if typ == GB else sum(t.numel() for t in model.parameters())
    if typ != GB:
        assert not model.training
    if typ == GB:
        assert model.num_trees() == 300 and model.num_feature() == NFEAT
    return model, expected, code, params


def gpu_snapshot():
    if not torch.cuda.is_available():
        return None
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,utilization.gpu,memory.used,clocks.sm,power.draw,driver_version",
                "--format=csv,noheader",
            ],
            timeout=8,
            encoding="utf-8",
        ).strip()
    except Exception:
        return "unavailable"


@torch.no_grad()
def series(w, typ, model, expected, indices, probe):
    fun = {PI: infer_pi, AC: infer_ac, GB: infer_gb}[typ]
    gpu = w.device.type == "cuda"
    groups = [prep(w, typ, ids) for ids in indices]
    # No packing, disk operations, calculations of metrics or transfers in timed region.
    timings = []
    results = []
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for inputs in groups:
            if gpu:
                torch.cuda.synchronize(w.device)
            if not probe:
                tic = time.perf_counter_ns()
            value = fun(model, inputs)
            if gpu:
                torch.cuda.synchronize(w.device)
            if not probe:
                timings.append(time.perf_counter_ns() - tic)
            results.append(value)
    finally:
        if was_enabled:
            gc.enable()
    if typ == GB:
        out = np.stack(results, axis=0)
    else:
        out = torch.stack(results).cpu().numpy()
    assert out.shape == (*indices.shape, T) and np.isfinite(out).all()
    ref = expected[indices]
    np.testing.assert_allclose(out, ref, atol=2e-5, rtol=2e-5)
    worst = np.abs(out - ref).max(axis=(1, 2))
    return timings, worst, hashlib.sha256(out.tobytes()).hexdigest()


def main(action):
    probe = action == "check"
    b = load_bundle()
    order = (
        np.random.default_rng(2026)
        .permutation(len(b.test_loader.dataset))[: 2 * 110 * 16]
        .reshape(2, 110, 16)
    )
    assert len(np.unique(order)) == 3520
    if not probe:
        dest = ROOT / "artifacts/timing"
        if not torch.cuda.is_available():
            raise RuntimeError("The full benchmark requires a CUDA GPU")
        dest.mkdir(parents=True, exist_ok=False)
        info = hardware()
        save_json(dest / "hardware.json", info)
        np.save(dest / "windows.npy", order)
        assignments = []
        with np.load(ROOT / "configs/r2/matched/inputs.npz") as z:
            for j, run in enumerate(order):
                for i, group in enumerate(run):
                    for pos, a in enumerate(group):
                        assignments.append(
                            dict(
                                round=j + 1,
                                iteration=i + 1,
                                warmup=int(i < 10),
                                position=pos + 1,
                                test_id=int(a),
                                source_row=int(z["test_indices"][a]),
                                origin=z["test_origin_timestamp"][a],
                                target=z["test_timestamp"][a],
                            )
                        )
        csvout(dest / "windows.csv", assignments)
    data = []
    traces = []
    env = []
    for mode, models in cfg["hardware_groups"].items():
        if probe and mode == "cuda" and not torch.cuda.is_available():
            continue
        device = torch.device(mode)
        w = Windows(b, "test", device)
        for j in range(1 if probe else 2):
            for k, seed in enumerate(SEEDS[:1] if probe else SEEDS):
                # Rotate order across seeds and reverse in repeat 2. No concurrent runs.
                sequence = models[k % len(models) :] + models[: k % len(models)]
                if j == 1:
                    sequence = sequence[::-1]
                for typ in sequence:
                    model, expected, code, params = open_model(b, typ, seed, device, probe)
                    for B in ([1, 16] if j == 0 else [16, 1]):
                        selection = order[j, : 2 if probe else 110, :B].copy()
                        begin = utc()
                        durations, delta, outs = series(w, typ, model, expected, selection, probe)
                        print(
                            action,
                            mode,
                            seed,
                            typ,
                            "B",
                            B,
                            "round",
                            j + 1,
                            "params",
                            params,
                            "outputs",
                            len(delta) * B * 29,
                            "max difference",
                            float(delta.max()),
                            flush=True,
                        )
                        thread_info = [(q["internal_api"], q["num_threads"]) for q in threadpool_info()]
                        assert thread_info and all(v == 1 for k, v in thread_info), thread_info
                        if probe:
                            continue
                        assert len(durations) == 110 and min(durations) > 0
                        for i, (lat, err) in enumerate(zip(durations, delta)):
                            data.append(
                                dict(
                                    device=mode,
                                    model=typ,
                                    seed=seed,
                                    round=j + 1,
                                    batch_windows=B,
                                    turbine_rows=B * T,
                                    iteration=i + 1,
                                    warmup=int(i < 10),
                                    elapsed_ns=lat,
                                    max_abs_output_diff_pu=float(err),
                                    parameters=params,
                                )
                            )
                        traces.append(
                            dict(
                                device=mode,
                                model=typ,
                                seed=seed,
                                round=j + 1,
                                batch=B,
                                weights_sha256=code,
                                outputs_sha256=outs,
                                started=begin,
                                finished=utc(),
                                max_delta=float(delta.max()),
                                n_predictions=len(selection) * B * T,
                                thread_pools=thread_info,
                            )
                        )
                        csvout(dest / "timings.csv", data)
                        save_json(dest / "validation.json", traces)
                    del model, expected
                    gc.collect()
            if not probe:
                env.append(dict(mode=mode, round=j + 1, status=gpu_snapshot()))
        del w
    if not probe:
        assert len(data) == 6600 and len(traces) == 60
        save_json(
            dest / "complete.json",
            dict(
                utc=utc(),
                measured=6000,
                warmups=600,
                system_trace=env,
                hardware=info,
                sha256={p.name: sha(p) for p in dest.iterdir() if p.is_file()},
            ),
        )
    print("BENCH OK", action, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "run"])
    main(parser.parse_args().action)
