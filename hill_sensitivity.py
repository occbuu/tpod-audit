"""Separate the effects of a fitted baseline and in-grid crossings at fixed rank."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bioactivity_audit import bootstrap_correlation
from endpoint_audit import crossings, fitted_curve, summarize


def read_endpoints(path):
    with np.load(path) as data:
        ids = data["chemicals"][data["test"]]
        wells = data["wells"]
        grid = np.log10(data["grid"])
        test = wells[data["test"]].mean(axis=2)
        benchmark = 2*np.maximum(np.median(wells[data["train"]].std(axis=2, ddof=1),
                                         axis=(0, 1)), 1e-9)
    rows = []
    for batch in np.array_split(test, max(1, len(test)//8)):
        row = {}
        for constant, kind in [(False,"zero"),(True,"offset")]:
            fit = fitted_curve(batch, range(8), grid, constant=constant)
            for in_grid, bounds in [(False,"extended"),(True,"in_grid")]:
                row[f"{kind}_{bounds}"] = summarize(
                    crossings(fit,benchmark,grid,(len(batch),batch.shape[-1]),in_range=in_grid), 20)
        rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True).assign(chem=ids)


if __name__ == "__main__":
    proc = Path("data/processed")
    anchor = pd.read_csv(proc/"activity_anchors.csv", usecols=["chem","specific_p5"])
    result = {}
    with threadpool_limits(limits=4):
        for cell, stem in [("HepaRG","heparg_matched"),("U-2 OS","u2os")]:
            frame = read_endpoints(proc/f"{stem}.npz")
            columns = frame.columns.drop("chem")
            matched = anchor.merge(frame,on="chem",validate="one_to_one")
            result[cell] = {"n_full": frame[columns].count().to_dict(),
                            "per_rule": {k: bootstrap_correlation(matched[["specific_p5",k]].dropna())
                                         for k in columns},
                            "all_four": bootstrap_correlation(matched[["specific_p5",*columns]].dropna())}
    Path("results/hill_sensitivity.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",
                                                     encoding="utf-8")
