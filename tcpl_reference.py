"""Run the filtered-Tox21 held-out U-2 OS cohort through the EPA tcplfit2 fitting core."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import f

from bioactivity_audit import bootstrap_correlation
from endpoint_audit import crossings, fitted_curve, summarize
from review_audit import ROOT, load_cohort, noise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rscript",default="Rscript")
    p.add_argument("--source",type=Path,help="Optional unpacked CRAN tcplfit2 source for headless use")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cohort",choices=["all-filtered","pilot"],default="all-filtered",
                   help="Use every filtered-anchor match or reproduce the original seeded sample")
    p.add_argument("--reuse-fits",action="store_true",help="Summarize cached fits after verifying the exact input shards")
    args=p.parse_args()
    data=load_cohort("u2os")
    anchor=pd.read_csv(ROOT/"activity_anchors.csv").set_index("chem").specific_p5
    test=data["test"]
    candidates=test[anchor.reindex(data["chemicals"][test]).notna().to_numpy()]
    chosen=(candidates if args.cohort=="all-filtered" else
            np.random.default_rng(31908).choice(candidates,30,replace=False))
    suffix="" if args.cohort=="pilot" else "_full"
    wells=data["wells"][chosen]
    scale=noise(data["wells"][data["train"]])
    means=wells.mean(axis=2)
    between=3*np.square(means-means.mean(axis=1,keepdims=True)).sum(axis=1)
    within=np.square(wells-means[:,:,None,:]).sum(axis=(1,2))
    with np.errstate(divide="ignore",invalid="ignore"):
        anova=f.sf((between/7)/(within/16),7,16)
    included=(np.abs(np.median(wells,axis=2)).max(axis=1)>scale)&(anova<.05)
    case,probe=np.where(included)
    observations=wells[case,:,:,probe].reshape(len(case),-1)
    frame=pd.DataFrame(observations,columns=[f"r{i+1}" for i in range(observations.shape[1])])
    frame.insert(0,"sigma",scale[probe])
    frame.insert(0,"probe",probe)
    frame.insert(0,"case",case)
    if args.workers<1:
        p.error("--workers must be positive")

    def run(shard):
        idx, section = shard
        assay=ROOT/f"tcpl{suffix}_input_{idx}.csv"
        response=ROOT/f"tcpl{suffix}_output_{idx}.csv"
        if args.reuse_fits:
            if not assay.exists() or assay.read_text()!=section.to_csv(index=False,lineterminator="\n"):
                raise ValueError(f"Cached input differs for shard {idx}")
            cached = pd.read_csv(response)
            if len(cached)!=len(section):
                raise ValueError(f"Cached result length differs for shard {idx}")
            return cached
        section.to_csv(assay,index=False)
        cmd=[str(args.rscript),"--vanilla",str(Path(__file__).with_suffix(".R")),
             str(assay),str(response)]
        if args.source:
            cmd.append(str(args.source))
        subprocess.run(cmd,check=True)
        return pd.read_csv(response)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        indices=np.array_split(np.arange(len(frame)),args.workers)
        results=pd.concat(pool.map(run,enumerate(frame.iloc[i] for i in indices)),ignore_index=True)
    pairs=pd.DataFrame({"anchor":anchor.reindex(data["chemicals"][chosen]).to_numpy()})
    for key, name, rank in [("bmd1","p5_1",None),("bmd2","rank20_2",20)]:
        bmd=np.full((len(chosen),len(scale)),np.nan)
        positive=results[key].gt(0)
        bmd[case[positive],probe[positive]]=np.log10(results.loc[positive,key])
        pairs[name]=summarize(bmd,rank)
    matched=bootstrap_correlation(pairs.dropna())
    grid=np.log10(data["grid"])
    fit=fitted_curve(means,range(8),grid)
    custom=pairs[["anchor"]].copy()
    for multiplier,key,rank in [(1,"p5_1",None),(2,"rank20_2",20)]:
        raw=crossings(fit,multiplier*scale,grid,included.shape)
        custom[key]=summarize(np.where(included,raw,np.nan),rank)
    comparison=pd.concat([pairs,custom[["p5_1","rank20_2"]].add_prefix("grid_")],axis=1)
    original = (pd.read_csv(ROOT/"endpoint_u2os.csv")
                .loc[lambda d:d["mode"].eq("Within")]
                .pivot(index="chem",columns="rule",values="reference"))
    legacy = original[["p5_1","rank20_2"]].reindex(data["chemicals"][chosen]).notna().all(axis=1).to_numpy()
    report={"engine":str(results.version.iloc[0]),"cohort":args.cohort,
            "original_common_count":int(legacy.sum()),
            "tcpl_on_original_common":bootstrap_correlation(pairs.loc[legacy].dropna()),"n":len(chosen),"screened_probes":len(case),
            "n_fit_error":int(results.failed.sum()),"n_endpoints":pairs[["p5_1","rank20_2"]].count().to_dict(),
            "matched":matched,"grid_matched":bootstrap_correlation(custom.dropna()),
            "both_engines":bootstrap_correlation(comparison.dropna()),
            "grid_n_endpoints":custom[["p5_1","rank20_2"]].count().to_dict(),"each":{k:bootstrap_correlation(pairs[["anchor",k]].dropna())
                                     for k in ("p5_1","rank20_2")},
            "model_counts":results.model.value_counts().to_dict()}
    Path(f"results/tcpl_reference{suffix}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",
                                                   encoding="utf-8")


if __name__=="__main__":
    main()
