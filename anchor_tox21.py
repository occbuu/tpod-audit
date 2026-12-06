"""Measure aggregate agreement with independent EPA Tox21 AC50 assays."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from evaluate import anchor_agreement

DTXSID = re.compile(r"\bDTXSID\d+\b")
COLUMNS = ["PUBCHEM_ACTIVITY_OUTCOME", "PUBCHEM_ACTIVITY_URL", "AC50"]


def observations_from_release(path, cohort):
    observations = defaultdict(dict)
    n_endpoints = 0
    with ZipFile(path) as archive:
        n_workbooks = 0
        for item in archive.infolist():
            if not item.filename.endswith(".xlsx"):
                continue
            n_workbooks += 1
            book = load_workbook(BytesIO(archive.read(item)), read_only=True, data_only=True)
            try:
                general = dict(book["General"].values)
                title = str(general.get("PUBCHEM_ASSAY_NAME", ""))
                if not title.upper().startswith("TOX21_"):
                    continue
                n_endpoints += 1
                values = iter(book["Results"].values)
                header = list(next(values))
                outcome, url, ac50 = (header.index(name) for name in COLUMNS)
                endpoint = general["PUBCHEM_EXT_DATASOURCE_REGID"]
                for row in values:
                    if row[0] == "RESULT_UNIT" and row[ac50] != "MICROMOLAR":
                        raise ValueError(f"Unexpected AC50 units in assay {endpoint}")
                    if row[outcome] not in (2, "2"):
                        continue
                    matched = DTXSID.search(str(row[url]))
                    if matched is None or matched[0] not in cohort:
                        continue
                    try:
                        concentration = float(row[ac50])
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(concentration) or concentration <= 0:
                        continue
                    existing = observations[matched[0]].get(endpoint, np.inf)
                    observations[matched[0]][endpoint] = min(existing, concentration)
            finally:
                book.close()
    return observations, {"n_workbooks": n_workbooks, "n_tox21_assays": n_endpoints,
                          "n_valid_chemical_anchors": len(observations)}


def anchors(path, cohort):
    observations, stats = observations_from_release(path, cohort)
    table = pd.DataFrame.from_records([
        {"chem": chemical, "minimum": float(np.log10(min(endpoint_values.values()))),
         "median": float(np.median(np.log10(list(endpoint_values.values()))))}
        for chemical, endpoint_values in observations.items()
    ], columns=["chem", "minimum", "median"])
    return table, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path(
        "data/raw/toxcast/pubchem_invitrodb_v4_3_19AUG2026.zip"))
    parser.add_argument("--cohort", type=Path, default=Path("data/processed/u2os.npz"))
    parser.add_argument("--points", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("results/tox21_u2os.json"))
    parser.add_argument("--heparg-crosswalk", type=Path)
    parser.add_argument("--heparg-archive", type=Path, default=Path("data/archive"))
    args = parser.parse_args()
    with np.load(args.cohort) as data:
        expected = set(data["chemicals"][data["test"]])
    heparg = (pd.read_csv(args.heparg_crosswalk, dtype={"dtxsid": str})
              if args.heparg_crosswalk else None)
    aliases = set(heparg.dtxsid) if heparg is not None else set()
    table, metadata = anchors(args.release, expected | aliases)
    results = {}
    for mode in ("mean", "median"):
        test = pd.read_csv(args.points / f"heldout_{mode}.csv")
        if set(test.chem) != expected:
            raise ValueError(f"{mode} prediction cache does not match the declared test set")
        results[f"U-2 OS {mode}"] = {
            statistic: anchor_agreement(test, table[["chem", statistic]].rename(
                columns={statistic: "bioactivity"}))
            for statistic in ("minimum", "median")
        }
    if heparg is not None:
        rows = pd.read_csv(args.heparg_archive / "s50_joint_tpod_rows_test.csv")
        translated = table.merge(heparg, left_on="chem", right_on="dtxsid", validate="one_to_one")
        for label, tag in [("HepaRG 1+3+6+8", "budget_m4"), ("HepaRG 3+5+7+8", "sparse_main_3+5+7+8")]:
            points = rows.loc[rows.design_tag.eq(tag)].rename(columns={
                "gold": "reference", "hill_direct": "direct", "ridge_joint_med": "median",
            })
            results[label] = {
                statistic: anchor_agreement(points, translated[["chem_y", statistic]].rename(
                    columns={"chem_y": "chem", statistic: "bioactivity"}))
                for statistic in ("minimum", "median")
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"source": args.release.name, **metadata, "agreement": results},
                                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(metadata)


if __name__ == "__main__":
    main()
