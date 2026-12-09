"""Isolate differences in the BMR scale on fixed panels and fixed test curves."""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from review_audit import batch_endpoints, load_cohort, noise


def summary(x):
    return np.quantile(x,[.25,.5,.75]).tolist() if len(x) else []


def evaluate(panel, heparg, u2os):
    h,u = load_cohort(heparg),load_cohort(u2os)
    if not np.array_equal(h["probes"],u["probes"]) or not np.array_equal(h["grid"],u["grid"]):
        raise ValueError("The panel or the dose grid does not align.")
    grid = np.log10(h["grid"])
    scales = {name:noise(c["wells"][c["train"]]) for name,c in [("HepaRG",h),("U-2 OS",u)]}
    ratio = scales["U-2 OS"]/scales["HepaRG"]
    result = {"panel":panel,"n_probes":len(ratio),"u2os_over_heparg_q":summary(ratio),
              "fraction_ratio_above_1":float((ratio>1).mean()),"targets":{}}
    for target,cohort in [("HepaRG",h),("U-2 OS",u)]:
        curves=cohort["wells"][cohort["test"]].mean(axis=2)
        per_scale={k:batch_endpoints(curves,range(8),grid,v)["rank20_2"] for k,v in scales.items()}
        valid={k:np.isfinite(v) for k,v in per_scale.items()}
        paired=valid["HepaRG"]&valid["U-2 OS"]
        shift=per_scale["U-2 OS"][paired]-per_scale["HepaRG"][paired]
        result["targets"][target] = {
            "n_test":len(curves),"n_paired":int(paired.sum()),
            "n_by_scale":{k:int(v.sum()) for k,v in valid.items()},
            "reference_q":{k:summary(v[valid[k]]) for k,v in per_scale.items()},
            "paired_shift_u2os_minus_heparg_q":summary(shift),
        }
    return result


if __name__=="__main__":
    with threadpool_limits(limits=3):
        report={panel:evaluate(panel,hepa,u2os) for panel,hepa,u2os in
                [("HepaRG","heparg_own","u2os_heparg_panel"),
                 ("U-2 OS","heparg_matched","u2os")]}
    Path("results/review_noise.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",
                                                encoding="utf-8")
