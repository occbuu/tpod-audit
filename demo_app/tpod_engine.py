"""Small live interface to the benchmark's Hill, crossings and ranking code."""
import numpy as np
import pandas as pd

if __package__:
    from .curve_core import crossings, fitted_curve, summarize
else:
    from curve_core import crossings, fitted_curve, summarize


def compute(curves, observed, grid, noise, multiplier, aggregation, value, offset, in_grid):
    fit = fitted_curve(curves, observed, np.log10(grid), constant=offset)
    eligible = crossings(fit,multiplier*noise,np.log10(grid),
                         (len(curves),curves.shape[-1]),in_range=in_grid)
    if aggregation == "Rank":
        t = summarize(eligible,value)
    else:
        t = np.full(len(curves),np.nan)
        for i,row in enumerate(eligible):
            valid = row[np.isfinite(row)]
            if len(valid)>=5:
                t[i] = np.percentile(valid,value)
    return t,np.isfinite(eligible).sum(axis=1)


def parse_profile(frame, grid, probes):
    if not 4<=len(frame)<=len(grid) or set(frame.columns)!={"concentration_uM",*probes}:
        raise ValueError("Use the template with 4–8 concentration rows and all probe columns.")
    dose = pd.to_numeric(frame["concentration_uM"]).to_numpy()
    matches = np.isclose(dose[:,None],grid,rtol=1e-6,atol=1e-8)
    if not (matches.sum(axis=1)==1).all() or (matches.sum(axis=0)>1).any():
        raise ValueError("Concentrations must be unique values on the template grid.")
    values = frame.loc[:,probes.tolist()].apply(pd.to_numeric).to_numpy(dtype=np.float32)
    complete = np.isfinite(values).all(axis=1)
    if not (complete | np.isnan(values).all(axis=1)).all() or complete.sum()<4:
        raise ValueError("Provide four or more complete rows. Unmeasured rows may be blank.")
    curve = np.full((1,len(grid),len(probes)),np.nan,dtype=np.float32)
    curve[0,matches.argmax(axis=1)] = values
    return curve,np.flatnonzero(np.isfinite(curve[0]).all(axis=1))
