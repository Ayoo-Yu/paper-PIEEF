"""Verify every retained R2 fit on an independent set of original-form fault-operator batches, on local CPU."""

from pathlib import Path
import sys, os, argparse

D = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(D / "experiments/matched"))
from matched import *
from pieef.faults import apply_fault
from torch.utils.data import default_collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    args = ap.parse_args()
    b = load_bundle()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    ds = b.test_loader.dataset
    ids = np.array([0, 42, 1234, 3177, 4507, 5690, 7123, 7603])
    meta = b.handler.metadata["test"]
    base = default_collate([ds[i] for i in ids])
    check = []
    for spec in SCENARIOS:
        if spec["kind"] == "normal":
            batch = (base, torch.zeros_like(base[0]), torch.zeros_like(base[1]))
        else:
            batch = apply_fault(
                base,
                dict(spec, sample_ids=meta["origin_timestamp"][ids]),
                b.handler.scada_w_std,
                b.handler.coords,
                2026,
            )
        check.append(batch)
    for typ in args.models:
        for seed in args.seeds:
            folder = D / "assets/r2_4h/matched" / f"{typ}_{seed}"
            receipt = json.loads((folder / "complete.json").read_text(encoding="utf8"))
            fitted = load_fitted(b, typ, seed, folder, device, jobs=2)
            with np.load(folder / "predictions.npz") as z:
                assert z["scenarios"].tolist() == [s["name"] for s in SCENARIOS]
                expected = z["pred_pu"][:, ids]
            with torch.no_grad():
                values = np.maximum(np.stack([predict(fitted, typ, *v, jobs=2) for v in check]), 0.0)
            # Tolerance is only for CPU vs GPU arithmetic, never for input identities or target alignment.
            np.testing.assert_allclose(values, expected, rtol=2e-5, atol=2e-5)
            maxerr = float(np.abs(values - expected).max())
            parameters = sum(p.numel() for p in fitted.parameters()) if typ != GB else None
            (D / "artifacts/checks").mkdir(parents=True, exist_ok=True)
            save_json(
                D / "artifacts/checks" / f"reloaded_{typ}_{seed}.json",
                dict(
                    seed=seed,
                    model=typ,
                    device="CPU",
                    test_indices=ids.tolist(),
                    n_predictions=int(values.size),
                    max_abs_pu=maxerr,
                    neural_parameters=parameters,
                    weight_sha256=receipt["hashes"]["model.txt" if typ == GB else "weights_best.pt"],
                    scenarios=len(check),
                    verified=True,
                ),
            )
            print(typ, seed, "CPU reload OK", values.size, "predictions, max delta", maxerr)


if __name__ == "__main__":
    main()
