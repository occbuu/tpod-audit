"""Within-study replication of the ridge and uncertainty workflow on U-2 OS."""
import argparse
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from conditional_curve import ConditionalCurveModel
from evaluate import anchor_agreement, calibrate, followup, paired_ci


@lru_cache
def design_matrix(observed, grid):
    centers = np.linspace(grid[0], grid[-1], 17)
    slope, midpoint = np.array(list(itertools.product((.5, 1., 2., 4.), centers))).T
    design = 1 / (1 + 10 ** (slope[:, None] * (midpoint[:, None] - np.asarray(grid)[list(observed)])))
    design = design.astype(np.float32)
    return design, np.square(design).sum(axis=1)[:, None], midpoint, slope


def endpoints(curves, observed, grid, bmr):
    """Paper 1 constrained Hill family, BIC against zero and probe-level p5."""
    x, xx, midpoint, slope = design_matrix(tuple(observed), tuple(grid))
    n = len(observed)
    data = curves[:, list(observed), :].transpose(1, 0, 2).reshape(n, -1)
    yy = np.square(data).sum(axis=0)
    xy = x @ data
    cap = 1.2 * np.abs(data).max(axis=0)
    fit = np.clip(xy / xx, -cap, cap)
    sse = yy - (2*xy - fit*xx)*fit
    idx = np.argmin(sse, axis=0)
    column = np.arange(len(idx))
    rss = sse[idx, column]
    top = np.abs(fit[idx, column])
    hit = n * np.log(np.maximum(rss, 1e-12)/n) + 3*np.log(n) < n*np.log(np.maximum(yy, 1e-12)/n)
    bmr = np.tile(bmr, len(curves))
    with np.errstate(invalid="ignore", divide="ignore"):
        crossing = midpoint[idx] - np.log10(top / bmr - 1) / slope[idx]
    hit &= (top > 1.001*bmr) & (crossing >= grid[0] - .5) & (crossing <= grid[-1] + .5)
    values = np.where(hit, crossing, np.nan).reshape(len(curves), -1)
    return np.array([np.percentile(row[np.isfinite(row)], 5)
                     if np.isfinite(row).sum() >= 5 else np.nan for row in values])


def prediction(model, curves, observed, grid, bmr, nsamples, seed):
    hidden = np.setdiff1d(np.arange(8), observed)
    location, residuals, _, _ = model.condition_cross_probe(curves[:, observed], observed, hidden)
    rng = np.random.default_rng(seed)
    result = []
    for curve, mean in zip(curves, location):
        draws = model.sample_mean_curves(mean, residuals, nsamples, rng)
        completed = np.broadcast_to(curve, (nsamples, *curve.shape)).copy()
        completed[:, hidden] = draws
        sampled = np.concatenate([
            endpoints(batch, range(8), grid, bmr)
            for batch in np.array_split(completed, max(1, nsamples//4))
        ])
        finite = sampled[np.isfinite(sampled)]
        result.append(np.quantile(finite, [.025, .5, .975])
                      if len(finite) >= nsamples / 2 else [np.nan]*3)
    return np.asarray(result)


def point_summary(reference, direct, joint):
    keep = np.isfinite(reference) & np.isfinite(direct) & np.isfinite(joint)
    baseline = np.abs(reference[keep] - direct[keep])
    completed = np.abs(reference[keep] - joint[keep])
    return {
        "n_total": len(reference), "n_reference": int(np.isfinite(reference).sum()),
        "n_direct": int(np.isfinite(direct).sum()), "n_ridge": int(np.isfinite(joint).sum()),
        "n_common": int(keep.sum()),
        "direct_median_absolute_error": float(np.median(baseline)),
        "ridge_median_absolute_error": float(np.median(completed)),
        "median_paired_gain_ci": paired_ci(baseline-completed, np.random.default_rng(712), np.median),
    }


def run(data, draws, anchor_path=None, cache=None):
    with np.load(data) as contents:
        wells, ids, grid = (contents[k] for k in ("wells", "chemicals", "grid"))
        train, val, test = (contents[k] for k in ("train", "val", "test"))
    if np.unique(np.concatenate([train, val, test])).size != len(wells):
        raise ValueError("Chemical split overlaps or omits chemicals")
    observed = np.asarray([0, 2, 5, 7])
    held_out = np.concatenate([val, test])
    grid = np.log10(grid)
    bmr = np.maximum(np.median(wells[train].std(axis=2, ddof=1), axis=(0, 1)), 1e-9)
    mean = wells.mean(axis=2)
    refs = endpoints(mean[held_out], range(8), grid, bmr)
    report = {"draws": draws, "observed_levels": (observed+1).tolist(), "methods": {}}
    for mode, curves in [("mean", mean), ("median", np.median(wells, axis=2))]:
        print(f"Fitting U-2 OS {mode} aggregation", flush=True)
        model = ConditionalCurveModel().fit(wells[train] if mode == "mean"
                                            else curves[train, :, None, :])
        fit = prediction(model, curves[held_out], observed, grid, bmr, draws, seed=81)
        direct = endpoints(curves[held_out], observed, grid, bmr)
        amplitudes = np.linalg.norm(
            (curves[:, observed] - model.center[observed]).reshape(len(curves), -1), axis=1
        )
        rows = pd.DataFrame({"chem": ids[held_out], "reference": refs,
                             "direct": direct, "median": fit[:, 1], "lo": fit[:, 0],
                             "hi": fit[:, 2], "obs_norm": amplitudes[held_out]})
        val_rows, test_rows = rows.iloc[:len(val)], rows.iloc[len(val):]
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            test_rows[["chem", "reference", "direct", "median"]].to_csv(
                cache / f"heldout_{mode}.csv", index=False,
            )
        result = {
            "points": point_summary(test_rows.reference.to_numpy(), test_rows.direct.to_numpy(),
                                    test_rows["median"].to_numpy()),
            "calibration": calibrate(val_rows, test_rows, threshold=float(np.median(amplitudes[train]))),
        }
        if anchor_path is not None:
            result["activity_anchor"] = anchor_agreement(test_rows, pd.read_csv(anchor_path))
        if mode == "mean":
            result["limited_followup"] = {}
            missed = sorted(set(range(8)) - set(observed))
            for n_doses in [1, 2]:
                candidates = list(itertools.combinations(missed, n_doses))
                errors = []
                for extra in candidates:
                    measured = tuple(sorted([*observed, *extra]))
                    after = endpoints(mean[held_out], measured, grid, bmr)
                    errors.append(np.abs(refs-after))
                errors = np.array(errors)
                common_val = np.isfinite(errors[:, :len(val)]).all(axis=0)
                if not common_val.any():
                    raise ValueError("No complete paired validation comparison for additional dose policy")
                choice = int(np.argmin(errors[:, :len(val)][:, common_val].mean(axis=1)))
                test_policy = test_rows.assign(initial=np.abs(refs[len(val):]-direct[len(val):]),
                                               after=errors[choice, len(val):],
                                               width=fit[len(val):, 2]-fit[len(val):, 0])
                result["limited_followup"][str(n_doses)] = {
                    "extra_levels": [level+1 for level in candidates[choice]],
                    "n_validation_common": int(common_val.sum()),
                    **followup(test_policy, "initial", "after", "width"),
                }
        report["methods"][mode] = result
        print(f"Finished {mode} aggregation", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/u2os.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/u2os.json"))
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.draws < 20 or args.threads < 1:
        parser.error("Use at least 20 draws and at least one thread")
    with threadpool_limits(limits=args.threads):
        result = run(args.data, args.draws, args.anchors, args.cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
