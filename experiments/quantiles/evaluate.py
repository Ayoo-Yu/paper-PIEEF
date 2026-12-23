"""Final evaluation only. Fitting and early stopping do not read these results."""

from heads import *
from probability_scores import score
import argparse
from collections import Counter


@torch.no_grad()
def evaluate(b, dev, seed, d):
    tr = read(d / "trained.json")
    pre = read(d / "preflight.json")
    assert tr["seed"] == seed and tr["protocol_sha256"] == sha(PROTOCOL_FILE)
    assert tr["backbone_unchanged"] and tr["weights_sha256"] == sha(d / "weights_head.pt")
    assert tr["history_sha256"] == sha(d / "history.json")
    if "code" in pre:
        assert all(sha(HERE / k) == v for k, v in pre["code"].items())
    assert pre["point_checkpoint"] == tr["source_sha256"] == RECORDS["records"][str(seed)]["best_sha256"]
    assert sha(M / "inputs.npz") == tr["inputs_sha256"] == pre["inputs_sha256"]
    h = Head().to(dev)
    h.load_state_dict(
        torch.load(d / "weights_head.pt", map_location=dev, weights_only=True), strict=True
    )
    h.eval()
    np.testing.assert_array_equal(h.tau.cpu().numpy(), np.array(LEVELS, dtype=np.float32))
    base = Frozen(b, seed, dev)
    assert base.state == pre["checks"]["parameters_sha256"]
    t = Windows(b, "test", dev)
    with np.load(REF / "truth.npz") as data:
        assert np.array_equal(data["test_indices"], t.ds.indices)
        assert np.array_equal(data["test_origin_timestamp"], t.meta["origin_timestamp"])
        assert np.array_equal(data["test_timestamp"], t.meta["timestamp"])
        assert np.array_equal(data["turbine_ids"], b.handler.turbine_ids)
        V = data["test_target_valid"]
        Y = data["target_pu"]
        groups = data["events"]
        assert np.array_equal(t.meta["target_valid"], V)
        assert np.array_equal(t.ds.targets.numpy()[t.ds.indices], Y, equal_nan=True)
        assert list(data["scenarios"]) == [s["name"] for s in SCENARIOS]
    assert Counter(groups[V]) == RECORDS["events"]
    assert not (d / "complete.json").exists() and V.sum() == 220401
    dest = d / "outputs"
    dest.mkdir(exist_ok=True)
    point = np.load(base.d / "point_replay_pu.npy", mmap_mode="r")
    scores = []
    post = []
    records = []
    tic = time.perf_counter()
    for j, s in enumerate(SCENARIOS):
        label = s["name"]
        f = dest / f"{j:02}.npz"
        if not f.exists():
            qs = []
            ps = []
            for start in range(0, t.n, BATCH):
                idx = torch.arange(start, min(start + BATCH, t.n), device=dev)
                batch, pm, wm = t.evaluate(idx, s)
                if s["kind"] != "missing":
                    pm = None
                    wm = None
                x = base.extract(batch, pm, wm)
                q = h(x)
                qs.append(q)
                ps.append(x[..., -1].contiguous())
            pred = torch.cat(ps).cpu().numpy()
            qout = torch.cat(qs).cpu().numpy()
            del qs, ps
            check_replay(pred, point[j], label)
            assert np.isfinite(qout).all() and (qout[:, :, 1:] >= qout[:, :, :-1]).all()
            savearr(
                f,
                quantile_pu=qout,
                point_pu=pred,
                scenario=label,
                seed=seed,
                levels=np.array(LEVELS),
                truth_sha256=RECORDS["truth_sha256"],
                head_sha256=tr["weights_sha256"],
                fault_seed=2026,
                backbone_sha256=base.r["best_sha256"],
            )
        with np.load(f, allow_pickle=False) as saved:
            assert (str(saved["scenario"]), int(saved["seed"]), int(saved["fault_seed"])) == (
                label,
                seed,
                2026,
            )
            assert (
                str(saved["head_sha256"]) == tr["weights_sha256"]
                and str(saved["backbone_sha256"]) == base.r["best_sha256"]
            )
            assert str(saved["truth_sha256"]) == RECORDS["truth_sha256"]
            assert np.array_equal(saved["levels"], np.array(LEVELS))
            qout = saved["quantile_pu"]
            pred = saved["point_pu"]
            assert (
                qout.shape == (7604, T, 21)
                and np.isfinite(qout).all()
                and (qout[:, :, 1:] >= qout[:, :, :-1]).all()
            )
        chk = check_replay(pred, point[j], label)
        v = score(Y[V], qout[V])
        scores.append(dict(seed=seed, scenario=label, kind=s["kind"], **v))
        if j == 0:
            for k in PROTOCOL["groups"]:
                mask = V & (groups == k)
                assert int(mask.sum()) == RECORDS["events"][k]
                post.append(dict(seed=seed, scenario=k, kind="observed", **score(Y[mask], qout[mask])))
            for nm in ["crps_pct", "coverage_90_pct", "width_90_pct", "coverage_80_pct", "width_80_pct"]:
                assert abs(sum(a[nm] * a["n"] for a in post) / v["n"] - v[nm]) < 1e-10
        records.append(dict(file=f.name, scenario=label, sha256=sha(f), **chk))
        print(
            "Test",
            seed,
            j,
            label,
            "CRPS",
            round(v["crps_pct"], 5),
            "90%",
            round(v["coverage_90_pct"], 5),
            "max_pu",
            round(chk["max_diff_pu"], 9),
            "seconds",
            round(time.perf_counter() - tic, 1),
            flush=True,
        )
    assert len(records) == 40 and len(post) == 4
    base.close()
    csvout(d / "scores.csv", scores + post)
    save(
        d / "complete.json",
        dict(
            seed=seed,
            completed_utc=stamp(),
            tested=40,
            post_hoc=4,
            n=int(V.sum()),
            levels=LEVELS,
            head_sha256=tr["weights_sha256"],
            truth_sha256=RECORDS["truth_sha256"],
            scores_sha256=sha(d / "scores.csv"),
            predictions=records,
            code={k: sha(HERE / k) for k in ["heads.py", "evaluate.py", "probability_scores.py"]},
            seconds=time.perf_counter() - tic,
        ),
    )
    print("EVALUATED", seed, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["evaluate", "replay"])
    ap.add_argument("seed", type=int, choices=SEEDS)
    ap.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args()
    torch.set_num_threads(2)
    set_seed(a.seed)
    verify_package()
    folder = a.out / str(a.seed)
    if a.action == "replay":
        shutil.copytree(ROOT / "assets/r2_4h/heads" / str(a.seed), folder)
    evaluate(load_bundle(), torch.device(a.device), a.seed, folder)
    if a.action == "replay":

        def rows(path):
            with path.open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))

        archived = rows(ROOT / "results/r2/quantiles" / f"scores_{a.seed}.csv")
        observed = rows(folder / "scores.csv")
        assert len(archived) == len(observed) == 44
        for x, y in zip(archived, observed):
            for k in ("scenario", "kind", "seed", "n"):
                assert x[k] == y[k]
            for k in ("crps_pct", "width_90_pct", "width_80_pct"):
                np.testing.assert_allclose(float(x[k]), float(y[k]), atol=0.002, rtol=0)
            for k in ("coverage_90_pct", "coverage_80_pct"):
                # Allow one target on a numerical interval boundary.
                assert abs(float(x[k]) - float(y[k])) <= 100 / int(x["n"]) + 1e-8
        print("Checked 44 replayed scores against stored results.")
