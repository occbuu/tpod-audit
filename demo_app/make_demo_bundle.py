"""Export an independently seeded subset and archived display inputs."""
import argparse
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

ASSETS = Path(__file__).resolve().parent/"assets"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model2",type=Path)
    args=p.parse_args()
    processed=args.model2/"data/processed"
    results=args.model2/"results"
    ASSETS.mkdir(exist_ok=True)
    anchor=pd.read_csv(processed/"activity_anchors.csv").set_index("chem")
    for name in ["endpoint_u2os","endpoint_heparg","activity_anchors","oral_rat_noael"]:
        copy2(processed/f"{name}.csv",ASSETS)
    for name in ["endpoint_u2os","endpoint_heparg","followup_audit",
                 "review_heparg","review_u2os","review_wells"]:
        if (results/f"{name}.json").exists():
            copy2(results/f"{name}.json",ASSETS)
    with np.load(processed/"u2os.npz") as f:
        wells,ids,grid,probes,train,test=(f[k] for k in ("wells","chemicals","grid","probes","train","test"))
    candidates=np.flatnonzero(anchor.specific_p5.reindex(ids[test]).notna())
    selected=test[np.random.default_rng(3509).choice(candidates,30,replace=False)]
    curves=wells[selected].mean(axis=2)
    noise=np.maximum(np.median(wells[train].std(axis=2,ddof=1),axis=(0,1)),1e-9)
    np.savez_compressed(ASSETS/"u2os_subset.npz",curves=curves,dtxsid=ids[selected],grid=grid,
                        probes=probes,noise=noise)
    sample=pd.DataFrame(curves[0],columns=probes)
    sample.insert(0,"concentration_uM",grid)
    sample.to_csv(ASSETS/"profile_example.csv",index=False,float_format="%.7g")
    sample.iloc[[0,2,5,7]].to_csv(ASSETS/"profile_four_doses.csv",index=False,float_format="%.7g")


if __name__=="__main__":
    main()
