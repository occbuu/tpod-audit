"""Build a held-out U-2 OS cohort from public EPA count and sample tables."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

GRID = np.array([0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
METADATA = "httr_u2os_toxcast_metadata_sample_info_w_qc_metrics.csv"


def cohort(meta, cell="U-2 OS"):
    eligible = meta.loc[meta.cell_type.eq(cell) & meta.timeh.eq(24) & meta.qc_flag.eq("OK")]
    vehicle = eligible.loc[eligible.stype.eq("vehicle control")]
    treated = eligible.loc[
        eligible.stype.eq("test sample") & eligible.conc_unit.eq("uM")
        & eligible.dose_level.isin(range(1, 9)) & eligible.conc.gt(0)
        & eligible.dtxsid.str.fullmatch(r"DTXSID\d+", na=False)
    ].copy()
    unique = treated.groupby("dtxsid").chem_id.nunique()
    treated = treated.loc[treated.dtxsid.isin(unique[unique.eq(1)].index)]
    target = GRID[treated.dose_level.to_numpy(dtype=int) - 1]
    treated = treated.loc[np.abs(np.log10(treated.conc / target)) <= .15]
    valid = treated.groupby(["dtxsid", "dose_level"]).agg(
        wells=("sample_id", "size"), replicates=("replicate_num", "nunique"),
        concentrations=("conc", "nunique"), plates=("plate_id", "nunique")
    )
    good = valid.eq({"wells": 3, "replicates": 3, "concentrations": 1, "plates": 3}).all(axis=1)
    complete = valid.loc[good].groupby(level=0).size()
    treated = treated.loc[treated.dtxsid.isin(complete[complete.eq(8)].index)].sort_values(
        ["dtxsid", "dose_level", "replicate_num"]
    )
    if treated.sample_id.duplicated().any() or set(treated.plate_id) - set(vehicle.plate_id):
        raise ValueError("Repeated sample identifiers or missing qualified plate vehicles")
    return treated, vehicle


def verify_files(directory, filenames):
    expected = {}
    for line in (directory / "Count_data.md5").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        expected[Path(name.lstrip("*")).name] = checksum.lower()
    for name in filenames:
        with (directory / name).open("rb") as source:
            actual = hashlib.file_digest(source, "md5").hexdigest()
        if actual != expected.get(name):
            raise ValueError(f"EPA checksum mismatch for {name}")


def build(raw, out, panel_size, match_u2os=None, *, heparg=False, peer=None, rank_own=False):
    if match_u2os:
        heparg, peer = True, match_u2os
    metadata_file = ("httr_heparg2d_toxcast_metadata_sample_info_w_qc_metrics.csv"
                     if heparg else METADATA)
    meta = pd.read_csv(raw / metadata_file, low_memory=False)
    treated, vehicle = cohort(meta, "HepaRG-2D" if heparg else "U-2 OS")
    names = treated.dtxsid.unique()
    if len(names) < 100:
        raise ValueError("Too few complete eight-level series")
    treated = treated.assign(row=np.arange(len(treated)))
    order = np.random.default_rng(284321).permutation(len(names))
    train, val, test = np.split(order, [len(order)*6//10, len(order)*8//10])
    fixed_panel = None
    if peer:
        with np.load(peer) as paired:
            fixed_panel = None if rank_own else paired["probes"]
            peer_ids = paired["chemicals"]
            sides = {key: i for i, side in enumerate(("train", "val", "test"))
                     for key in peer_ids[paired[side]]}
        own = {int(row): i for i, group in enumerate((train, val, test)) for row in group}
        groups = [[i for i, key in enumerate(names) if sides.get(key, own[i]) == group]
                  for group in range(3)]
        train, val, test = (np.asarray(group) for group in groups)
    directory = raw / ("heparg_geo" if heparg else "u2os_counts")
    needed = sorted({Path(name).name for name in treated.count_file.unique()})
    if not heparg:
        verify_files(directory, needed)
    out.parent.mkdir(parents=True, exist_ok=True)
    probes = None
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=out.parent) as scratch:
        dense = None
        for count_file, part in treated.groupby("count_file", sort=True):
            controls = vehicle.loc[vehicle.plate_id.isin(part.plate_id)]
            if not controls.count_file.eq(count_file).all():
                raise ValueError("Treatment and matched vehicles span separate matrices")
            sample_ids = set(part.sample_id) | set(controls.sample_id)
            name = Path(count_file).name
            if heparg:
                name = f"GSE284321_{name}.gz"
            counts = pd.read_csv(directory / name, index_col="probe_id",
                                 usecols=lambda col: col == "probe_id" or col in sample_ids,
                                 dtype={name: np.float32 for name in sample_ids})
            if set(counts.columns) != sample_ids or counts.index.has_duplicates:
                raise ValueError(f"Unexpected matrix headers in {count_file}")
            if probes is None:
                probes = counts.index.to_numpy(dtype=str)
                dense = np.memmap(Path(scratch) / "profiles.f32", mode="w+", dtype=np.float32,
                                  shape=(len(names), 8, 3, len(probes)))
            if not np.array_equal(probes, counts.index):
                raise ValueError("Probe IDs or probe order vary by matrix")
            matrix = counts.to_numpy(copy=True)
            depth = matrix.sum(axis=0, dtype=np.float64)
            if (depth <= 0).any() or not np.isfinite(depth).all() or (matrix < 0).any():
                raise ValueError(f"Invalid read counts in {count_file}")
            matrix *= (1e6 / depth).astype(np.float32)
            np.log2(matrix + 1, out=matrix)
            index = {k: i for i, k in enumerate(counts.columns)}
            flattened = dense.reshape(len(treated), -1)
            for plate, group in part.groupby("plate_id"):
                control_columns = [index[k] for k in controls.loc[controls.plate_id.eq(plate)].sample_id]
                treatment_columns = [index[k] for k in group.sample_id]
                baseline = matrix[:, control_columns].mean(axis=1)
                flattened[group.row.to_numpy()] = (matrix[:, treatment_columns] - baseline[:, None]).T
            del flattened
            print(f"Prepared {Path(count_file).name} ({len(part)} treatment wells)", flush=True)

        signal = np.zeros(len(probes), dtype=np.float64)
        noise = np.zeros_like(signal)
        for group in np.array_split(train, max(1, len(train)//10)):
            wells = np.asarray(dense[group])
            signal += np.square(wells.mean(axis=2)).sum(axis=(0, 1), dtype=np.float64)
            noise += wells.var(axis=2, ddof=1).sum(axis=(0, 1), dtype=np.float64)
        ranking = signal / np.maximum(noise, 1e-8)
        if fixed_panel is None:
            chosen = np.argsort(-ranking, kind="stable")[:panel_size]
        else:
            chosen = pd.Index(probes).get_indexer(fixed_panel)
            if (chosen < 0).any():
                raise ValueError("The cohort does not contain every probe in the peer panel")
        selected = np.take(dense, chosen, axis=3)
        dense._mmap.close()
        del dense
    np.savez(out, chemicals=np.asarray(names, dtype="U"), grid=GRID, probes=probes[chosen],
             wells=selected, train=train, val=val, test=test)
    counts = {"n_raw_metadata": len(meta), "n_chemicals": len(names), "n_panel": len(chosen),
              "n_available_probes": len(probes), "n_train": len(train), "n_calibration": len(val),
              "n_test": len(test), "n_count_files": len(needed)}
    out.with_suffix(".json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/u2os.npz"))
    parser.add_argument("--panel-size", type=int, default=2000)
    parser.add_argument("--match-u2os", type=Path, help="Build matched HepaRG using existing U-2 OS splits and probes")
    parser.add_argument("--heparg", action="store_true", help="Read HepaRG rather than U-2 OS")
    parser.add_argument("--peer", type=Path, help="Use the supplied cohort to align shared chemical splits and probe order")
    parser.add_argument("--rank-own-panel", action="store_true", help="Rank this cohort's training probes while inheriting shared splits")
    args = parser.parse_args()
    if args.match_u2os and (args.heparg or args.peer or args.rank_own_panel):
        parser.error("--match-u2os is the shorthand for --heparg --peer")
    if args.rank_own_panel and not args.peer:
        parser.error("--rank-own-panel requires --peer")
    if args.panel_size < 1:
        parser.error("--panel-size must be positive")
    build(args.raw, args.out, args.panel_size, args.match_u2os, heparg=args.heparg,
          peer=args.peer, rank_own=args.rank_own_panel)
