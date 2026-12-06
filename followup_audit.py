"""Replay additional measured levels with policies selected on validation only."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from endpoint_audit import OBS, MISS, endpoints
from evaluate import followup

BUDGETS = (.1, .2, .3, .4, .5)
RULES = ("p5_1","rank20_2")


def replay(root, cohort, slug):
    with np.load(root/f"{cohort}.npz") as data:
        wells, grid, ids, train, val, test = (data[k] for k in (
            "wells","grid","chemicals","train","val","test"))
    grid = np.log10(grid)
    scale = np.maximum(np.median(wells[train].std(axis=2,ddof=1),axis=(0,1)), 1e-9)
    rows = pd.read_csv(root/f"endpoint_{slug}.csv")
    rows = rows.loc[rows["mode"].eq("Within")]
    curves = wells.mean(axis=2)
    held = np.concatenate([val,test])
    full = endpoints(curves[val],range(8),grid,scale,draw_only=True)
    results = {}
    for n in (1,2):
        options = list(combinations(MISS,n))
        outcomes = [endpoints(curves[held], np.sort(np.r_[OBS, added]), grid, scale, draw_only=True)
                    for added in options]
        for rule in RULES:
            errors = np.abs(np.array([option[rule][:len(val)] for option in outcomes])-full[rule])
            valid = np.isfinite(errors).all(axis=0)
            if valid.sum() < 10:
                results[f"{rule} {n}"] = {"n_policy_validation":int(valid.sum())}
                continue
            pick = int(np.argmin(errors[:,valid].mean(axis=1)))
            expected = pd.DataFrame({"chem":ids[test],"after_endpoint":outcomes[pick][rule][len(val):]})
            observed = rows.loc[rows.rule.eq(rule)].merge(expected,on="chem",validate="one_to_one")
            observed = observed.assign(initial=np.abs(observed.reference-observed.direct),
                                       after=np.abs(observed.reference-observed.after_endpoint),
                                       width=observed.hi-observed.lo)
            results[f"{rule} {n}"] = {
                "n_policy_validation": int(valid.sum()),
                "additional_levels": (np.asarray(options[pick])+1).tolist(),
                "budgets": [{**followup(observed,"initial","after","width",fraction),
                             "fraction":fraction} for fraction in BUDGETS],
            }
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        out = {cell:replay(Path("data/processed"),stem,slug)
               for cell,stem,slug in [("HepaRG","heparg_matched","heparg"),("U-2 OS","u2os","u2os")]}
    Path("results/followup_audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",
                                                 encoding="utf-8")
