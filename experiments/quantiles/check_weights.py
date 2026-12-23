"""Reload the final weights and independently generate faults on a CPU sample."""

from heads import *
from pieef.faults import apply_fault
from torch.utils.data import default_collate


@torch.no_grad()
def audit(seeds):
    verify_package()
    dev = torch.device("cpu")
    b = load_bundle()
    ds = b.test_loader.dataset
    ids = np.array([0, 42, 1234, 3177, 4507, 5690, 7123, 7603])
    clean = default_collate([ds[int(i)] for i in ids])
    meta = b.handler.metadata["test"]
    control = meta["origin_timestamp"][ids]
    cases = []
    for sc in SCENARIOS:
        if sc["kind"] == "normal":
            data = (clean, None, None)
        else:
            x, mp, mw = apply_fault(
                clean, dict(sc, sample_ids=control), b.handler.scada_w_std, b.handler.coords, 2026
            )
            data = (x, mp, mw) if sc["kind"] == "missing" else (x, None, None)
        cases.append(data)
    assert len(cases) == 40
    dest = ROOT / "artifacts/checks"
    dest.mkdir(parents=True, exist_ok=True)
    for sd in seeds:
        path = ROOT / "assets/r2_4h/heads" / str(sd)
        end = read(path / "trained.json")
        wt = path / "weights_head.pt"
        assert sha(wt) == end["weights_sha256"]
        backbone = Frozen(b, sd, dev)
        head = Head().to(dev)
        head.load_state_dict(torch.load(wt, weights_only=True, map_location=dev), strict=True)
        head.eval()
        assert sum(t.numel() for t in head.parameters()) == 21397
        state = digest_state(head)
        absq = []
        absp = []
        for j, (sc, batch) in enumerate(zip(SCENARIOS, cases)):
            with np.load(ROOT / "results/r2/quantiles" / f"sample_{sd}.npz") as z:
                np.testing.assert_array_equal(ids, z["test_indices"])
                ref_q = z["quantile_pu"][j]
            ref_p = np.load(backbone.d / "point_replay_pu.npy", mmap_mode="r")[j, ids]
            features = backbone.extract(*batch)
            q = head(features).numpy()
            point = features[:, :, -1].numpy()
            assert q.shape == (8, 29, 21) and np.all(q[..., 1:] >= q[..., :-1])
            np.testing.assert_allclose(point, ref_p, rtol=2e-5, atol=2e-5)
            np.testing.assert_allclose(q, ref_q, rtol=2e-5, atol=2e-5)
            absq.append(float(np.abs(q - ref_q).max()))
            absp.append(float(np.abs(point - ref_p).max()))
        backbone.close()
        assert digest_state(head) == state
        record = dict(
            verified=True,
            seed=sd,
            device="cpu",
            test_indices=ids.tolist(),
            scenarios=len(cases),
            quantiles=21,
            n_values=40 * 8 * 29 * 21,
            n_points=40 * 8 * 29,
            head_sha256=sha(wt),
            frozen_sha256=sha(backbone.d / "weights_best.pt"),
            max_quantile_diff_pu=max(absq),
            max_point_diff_pu=max(absp),
            tolerance={"rtol": 2e-5, "atol": 2e-5},
        )
        save(dest / f"reload_head_{sd}.json", record)
        print(
            "CPU reload",
            sd,
            record["n_values"],
            "quantiles +",
            record["n_points"],
            "points. Max differences",
            max(absq),
            max(absp),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    seeds = list(map(int, sys.argv[1:])) or list(SEEDS)
    assert set(seeds).issubset(SEEDS)
    audit(seeds)
