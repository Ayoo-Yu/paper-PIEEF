#!/usr/bin/env python3
"""Check the public site labels, relative layouts and release metadata.

Private identifier dictionaries stay outside the public repository. These
structural checks complement, and cannot replace, the private-source review.
"""
from pathlib import Path
import argparse
import csv
import json
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def layout(site, count):
    path = ROOT / f"data/wind_farm_{site}/turbines.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [f"T{i:02}" for i in range(1, count + 1)]
    assert [r["turbine_id"] for r in rows] == ids
    assert not {"latitude", "longitude", "latitude_deg", "longitude_deg"} & set(rows[0])
    matrix = np.array([[float(row[k]) for k in ["x_coord", "y_coord", "elevation_m"]] for row in rows])
    np.testing.assert_array_equal(matrix.min(axis=0), np.zeros(3))
    if site == "B":
        assert {r["model"] for r in rows} == {"type_01", "type_02"}
    return ids, matrix[:, :2]


def check_arrays(path, ids, coords):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["turbine_ids"].astype(str), ids)
        if "coords" in data:
            np.testing.assert_allclose(data["coords"], coords, rtol=0, atol=0.002)
        for name in data.files:
            assert data[name].dtype.kind != "O"


def check_keys(obj):
    if isinstance(obj, dict):
        reserved = {"host", "hostname", "username", "node_name", "home", "personal_email"}
        assert not reserved.intersection(obj.keys())
        for value in obj.values():
            check_keys(value)
    elif isinstance(obj, list):
        for value in obj:
            check_keys(value)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", action="store_true", help="Check A, B and R2 4 h archives after extraction"
    )
    args = parser.parse_args()
    locations = {"A": layout("A", 29), "B": layout("B", 72)}
    check_arrays(ROOT / "configs/r2/matched/inputs.npz", *locations["A"])
    for directory in ["configs/r2", "results/r2", "configs/main_baselines", "configs/extension_baselines"]:
        for file in (ROOT / directory).rglob("*.json"):
            check_keys(json.loads(file.read_text(encoding="utf-8-sig")))
    with zipfile.ZipFile(ROOT / "results/Supplementary_Data_S1.xlsx") as book:
        for name in book.namelist():
            assert not name.startswith(("docProps/", "xl/externalLinks/", "xl/embeddings/"))
            if name.endswith(".rels"):
                assert b'TargetMode="External"' not in book.read(name)
    if args.assets:
        for folder, site, count in [
            ("pieef_wind_farm_A", "A", 20),
            ("pieef_wind_farm_B", "B", 9),
            ("r2_4h/matched", "A", 9),
        ]:
            directory = ROOT / "assets" / folder
            for name in ("preprocessing.npz", "predictions.npz"):
                files = list(directory.rglob(name))
                assert len(files) == count
                for f in files:
                    check_arrays(f, *locations[site])
        check_arrays(ROOT / "assets/r2_4h/original/truth.npz", *locations["A"])
        direct = ROOT / "assets/r2_baselines"
        if direct.exists():
            for path in direct.rglob("*.json"):
                check_keys(json.loads(path.read_text(encoding="utf-8")))
            assert len(list(direct.rglob("weights_best.pt"))) == 98
            assert len(list(direct.rglob("fault_forecasts.npz"))) == 20
            for file in direct.rglob("*.npz"):
                with np.load(file, allow_pickle=False) as data:
                    allowed = {"pred", "ids", "capacity", "targets", "scenario", "ranks", "std"}
                    assert set(data.files) <= allowed
                    for name in data.files:
                        assert data[name].dtype.kind in ("U" if name == "scenario" else "fiu")
    print("Public identifiers, relative layouts and R2 metadata verified.")


if __name__ == "__main__":
    main()
