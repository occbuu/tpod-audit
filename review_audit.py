"""Replicate-aware Hill sensitivity and source-only cross-line point evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f, spearmanr
from threadpoolctl import threadpool_limits

from bioactivity_audit import bootstrap_correlation
from conditional_curve import ConditionalCurveModel
from endpoint_audit import OBS, crossings, endpoints, predict, summarize
from evaluate import paired_ci
from run_u2os import design_matrix

ROOT = Path("data/processed")
OUTPUT = Path("results")
RULES = ("p5_1", "rank20_2")


def load_cohort(stem):
    with np.load(ROOT/f"{stem}.npz") as f:
        return {k:f[k] for k in f.files}


def noise(wells):
    return np.maximum(np.median(wells.std(axis=2,ddof=1), axis=(0,1)),1e-9)


def bh_mask(pvalues, alpha=.05):
    ordered = np.sort(pvalues, axis=1)
    cutoffs = np.max(np.where(ordered <= alpha*np.arange(1,ordered.shape[1]+1)/ordered.shape[1],
                             ordered,-1.),axis=1)
    return pvalues <= cutoffs[:,None]


def replicate_fit(wells, observed, grid, offset):
    """Apply BIC to individual wells using the same Hill search and mean-based cap."""
    y = wells[:,observed].astype(np.float64)
    n_dose, n_rep = y.shape[1:3]
    observed_means = y.mean(axis=2)
    grand = observed_means.mean(axis=1,keepdims=True)
    within = np.square(y-observed_means[:,:,None,:]).sum(axis=(1,2))
    between = n_rep*np.square(observed_means-grand).sum(axis=1)
    with np.errstate(invalid="ignore",divide="ignore"):
        p = f.sf((between/(n_dose-1))/(within/(n_dose*(n_rep-1))),
                 n_dose-1,n_dose*(n_rep-1))
    screened = bh_mask(np.nan_to_num(p,nan=1.))
    model, _, midpoint, slope = design_matrix(tuple(observed),tuple(grid))
    design = model.astype(np.float64)
    data = observed_means.transpose(1,0,2).reshape(n_dose,-1)
    cap = 1.2*(np.ptp(data,axis=0) if offset else np.abs(data).max(axis=0))
    if offset:
        data = data-data.mean(axis=0)
        design = design-design.mean(axis=1,keepdims=True)
    null = within.ravel()+n_rep*np.square(data).sum(axis=0)
    xx = np.maximum(n_rep*np.square(design).sum(axis=1)[:,None],1e-12)
    xy = n_rep*(design @ data)
    a = np.clip(xy/xx,-cap,cap)
    rss = null-(2*xy-a*xx)*a
    pick = rss.argmin(axis=0)
    j = np.arange(len(pick))
    n = n_dose*n_rep
    hit = n*np.log(np.maximum(rss[pick,j],1e-12)/np.maximum(null,1e-12))+3*np.log(n)<0
    return (np.abs(a[pick,j]),midpoint[pick],slope[pick],hit), screened


def well_sensitivity():
    anchor = pd.read_csv(ROOT/"activity_anchors.csv", usecols=["chem","specific_p5"])
    result = {}
    for cell, stem in [("HepaRG","heparg_matched"),("U-2 OS","u2os")]:
        data = load_cohort(stem)
        grid = np.log10(data["grid"])
        sigma = noise(data["wells"][data["train"]])
        frames = []
        for block in np.array_split(data["wells"][data["test"]],24):
            row = {}
            for levels, kind in [(np.arange(8),"full"),(OBS,"sparse")]:
                for offset, baseline in [(False,"zero"),(True,"offset")]:
                    fit, screen = replicate_fit(block,levels,grid,offset)
                    shape = (len(block),len(sigma))
                    if not offset:
                        early = crossings(fit,sigma,grid,shape)
                        row[f"{kind}_p5"] = summarize(early)
                        row[f"{kind}_p5_screen"] = summarize(np.where(screen,early,np.nan))
                    bmd = crossings(fit,2*sigma,grid,shape,in_range=offset)
                    row[f"{kind}_{baseline}"] = summarize(bmd,20)
                    row[f"{kind}_{baseline}_screen"] = summarize(np.where(screen,bmd,np.nan),20)
            frames.append(pd.DataFrame(row))
        values = pd.concat(frames,ignore_index=True).assign(chem=data["chemicals"][data["test"]])
        matched = anchor.merge(values,on="chem",validate="one_to_one")
        fit_columns = values.columns.drop("chem")
        pairs = {"legacy_vs_fixed":["full_p5","full_zero"],
                 "baseline":["full_zero","full_offset"],
                 "screened_legacy_vs_fixed":["full_p5_screen","full_zero_screen"],
                 "screened_baseline":["full_zero_screen","full_offset_screen"]}
        result[cell] = {
            "n":values[fit_columns].count().to_dict(),
            "medians":{k: float(values[k].median()) if values[k].notna().any() else None for k in fit_columns},
            "matched":{key:bootstrap_correlation(matched[["specific_p5",*cols]].dropna())
                       for key,cols in pairs.items()},
            "per_rule":{k:bootstrap_correlation(matched[["specific_p5",k]].dropna()) for k in fit_columns},
        }
    return result


def batch_endpoints(curves, observed, grid, sigma):
    batches = [endpoints(block,observed,grid,sigma,draw_only=True)
               for block in np.array_split(curves,max(1,(len(curves)+7)//8))]
    return {rule:np.concatenate([part[rule] for part in batches]) for rule in RULES}


def transfer(source, target, panel, draws):
    if not np.array_equal(source["probes"],target["probes"]):
        raise ValueError("Source and target probes disagree in identity or order")
    if not np.array_equal(source["grid"],target["grid"]):
        raise ValueError("Source and target dose grids disagree")
    train, test = source["train"], target["test"]
    if set(source["chemicals"][train]) & set(target["chemicals"][test]):
        raise ValueError("Source training and target test chemicals overlap")
    grid = np.log10(source["grid"])
    wells = source["wells"][train]
    sigma = noise(wells)
    ref_source = batch_endpoints(wells.mean(axis=2),range(8),grid,sigma)
    curves = target["wells"][test].mean(axis=2)
    reference = batch_endpoints(curves,range(8),grid,sigma)
    direct = batch_endpoints(curves,OBS,grid,sigma)
    frozen = predict(ConditionalCurveModel().fit(wells),curves,grid,sigma,draws)
    results = {}
    for rule in RULES:
        const = float(np.nanmedian(ref_source[rule]))
        y, d, j = reference[rule], direct[rule], frozen[rule][:,1]
        ok = np.isfinite(y)&np.isfinite(d)&np.isfinite(j)
        re, de, je = y[ok],d[ok],j[ok]
        joint_err = np.abs(re-je)
        constant_err = np.abs(re-const)
        results[rule] = {"n":int(ok.sum()),"n_target":len(curves),"constant":const,
                         "direct":float(np.median(np.abs(re-de))),
                         "joint":float(np.median(joint_err)),
                         "constant_error":float(np.median(constant_err)),
                         "constant_gain_ci":paired_ci(constant_err-joint_err,
                                                      np.random.default_rng(781),np.median),
                         "reference_q":np.quantile(re,[.25,.5,.75]).tolist(),
                         "joint_rank_rho":float(spearmanr(re,je).statistic)}
    return {"panel":panel,"n_source":len(train),"rules":results}


def compute_panel(panel, draws):
    hepa, u2os = (("heparg_own","u2os_heparg_panel") if panel=="HepaRG"
                  else ("heparg_matched","u2os"))
    a,b = load_cohort(hepa),load_cohort(u2os)
    return {"HepaRG to U-2 OS":transfer(a,b,panel,draws),
            "U-2 OS to HepaRG":transfer(b,a,panel,draws),
            "panel_probe_count":len(a["probes"]),"draws":draws}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=["wells","heparg","u2os"])
    p.add_argument("--draws",type=int,default=128)
    args = p.parse_args()
    with threadpool_limits(limits=3):
        report = (well_sensitivity() if args.case=="wells" else
                  compute_panel("HepaRG" if args.case=="heparg" else "U-2 OS",args.draws))
    (OUTPUT/f"review_{args.case}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",
                                                 encoding="utf-8")
