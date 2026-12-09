"""Compare endpoint definitions and frozen-source transfer with held-out chemicals."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import betabinom, spearmanr
from threadpoolctl import threadpool_limits

from conditional_curve import ConditionalCurveModel
from evaluate import conformal_quantile, paired_ci
from run_u2os import design_matrix

OBS = np.array([0, 2, 5, 7])
MISS = np.array([1, 3, 4, 6])
RULES = ("p5_1", "p5_1349", "rank20_1349", "rank20_2", "rank20_constant_2",
         "reactome_1349")


def fitted_curve(curves, observed, grid, constant=False):
    if constant and len(observed) <= 4:
        raise ValueError("The free-offset mean fit requires more than four concentrations")
    model, _, midpoint, slope = design_matrix(tuple(observed), tuple(grid))
    data = curves[:, observed, :].transpose(1, 0, 2).reshape(len(observed), -1)
    cap = 1.2 * (np.ptp(data, axis=0) if constant else np.abs(data).max(axis=0))
    if constant:
        data = data - data.mean(axis=0)
        model = model - model.mean(axis=1, keepdims=True)
    yy = np.square(data).sum(axis=0)
    xx = np.maximum(np.square(model).sum(axis=1)[:, None], 1e-12)
    xy = model @ data
    amplitudes = np.clip(xy / xx, -cap, cap)
    sse = yy - (2 * xy - amplitudes * xx) * amplitudes
    idx = np.argmin(sse, axis=0)
    j = np.arange(len(idx))
    n = len(observed)
    hit = n * np.log(np.maximum(sse[idx, j], 1e-12) / np.maximum(yy, 1e-12)) + 3*np.log(n) < 0
    return np.abs(amplitudes[idx, j]), midpoint[idx], slope[idx], hit


def crossings(fit, bmr, grid, shape, in_range=False):
    amplitude, midpoint, slope, hit = fit
    baseline = grid[0] if in_range else grid[0] - .5
    ceiling = grid[-1] if in_range else grid[-1] + .5
    benchmark = np.tile(bmr, shape[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        crossing = midpoint - np.log10(amplitude/benchmark - 1)/slope
    eligible = hit & (amplitude > 1.001*benchmark) & (crossing >= baseline) & (crossing <= ceiling)
    return np.where(eligible, crossing, np.nan).reshape(shape)


def summarize(values, rank=None):
    out = np.full(len(values), np.nan)
    sizes = np.isfinite(values).sum(axis=1)
    for i in np.flatnonzero(sizes >= (rank or 5)):
        valid = values[i, np.isfinite(values[i])]
        out[i] = np.partition(valid, rank-1)[rank-1] if rank else np.percentile(valid, 5)
    return out


def reactome_map(probes, manifest, annotation):
    gene = pd.read_csv(manifest, usecols=["Probe_Name", "Entrez_ID"]).dropna()
    lookup = dict(zip(gene.Probe_Name, gene.Entrez_ID.astype(int)))
    # Use one fixed representative probe per gene in the pathway analysis.
    selected = {}
    for i, probe in enumerate(probes):
        if probe in lookup:
            selected.setdefault(lookup[probe], i)
    pathways = {}
    with annotation.open(encoding="utf-8") as file:
        for row in file:
            gene_id, pathway, _, _, _, species = row.rstrip("\r\n").split("\t")
            if species == "Homo sapiens" and gene_id.isdigit() and int(gene_id) in selected:
                pathways.setdefault(pathway, set()).add(selected[int(gene_id)])
    return [np.asarray(sorted(group)) for group in pathways.values() if 10 <= len(group) <= 200]


class PathwayEndpoint:
    def __init__(self, sets, probes):
        rows = np.repeat(np.arange(len(sets)), [len(group) for group in sets])
        cols = np.concatenate(sets)
        self.membership = csr_matrix((np.ones(len(cols), dtype=np.int16), (rows, cols)),
                                     shape=(len(sets), probes))
        self.sets = sets
        self.require = np.maximum(3, np.ceil(.05*np.array([len(s) for s in sets]))).astype(int)

    def __call__(self, bmd):
        counts = self.membership @ np.isfinite(bmd).T.astype(np.int16)
        result = np.full(len(bmd), np.nan)
        for i, row in enumerate(bmd):
            valid = np.flatnonzero(counts[:, i] >= self.require)
            if len(valid):
                result[i] = min(np.nanmedian(row[self.sets[j]]) for j in valid)
        return result


def endpoints(curves, observed, grid, bmr, pathway=None, draw_only=False):
    shape = (len(curves), curves.shape[-1])
    fit = fitted_curve(curves, observed, grid)
    low = crossings(fit, bmr, grid, shape)
    middle = crossings(fit, 1.349*bmr, grid, shape)
    high = crossings(fit, 2*bmr, grid, shape)
    result = {"p5_1": summarize(low), "p5_1349": summarize(middle),
              "rank20_1349": summarize(middle, 20), "rank20_2": summarize(high, 20)}
    if not draw_only:
        result["rank20_constant_2"] = np.full(len(curves), np.nan)
        if len(observed) > 4:
            offset = fitted_curve(curves, observed, grid, constant=True)
            result["rank20_constant_2"] = summarize(
                crossings(offset, 2*bmr, grid, shape, in_range=True), 20)
        result["reactome_1349"] = pathway(middle)
        result["n_legacy_hits"] = np.isfinite(low).sum(axis=1)
        result["n_early"] = (low <= grid[0]+.25).sum(axis=1)
    return result


def predict(model, curves, grid, bmr, nsamples):
    location, residuals, _, _ = model.condition_cross_probe(curves[:, OBS], OBS, MISS)
    rng = np.random.default_rng(81)
    result = {key: [] for key in RULES[:4]}
    for curve, center in zip(curves, location):
        filled = np.broadcast_to(curve, (nsamples, *curve.shape)).copy()
        filled[:, MISS] = model.sample_mean_curves(center, residuals, nsamples, rng)
        parts = [endpoints(part, range(8), grid, bmr, draw_only=True)
                 for part in np.array_split(filled, max(1, nsamples//8))]
        for key in result:
            data = np.concatenate([part[key] for part in parts])
            finite = data[np.isfinite(data)]
            output = np.quantile(finite, [.025, .5, .975]) if len(finite) >= nsamples/2 else [np.nan]*3
            result[key].append(output)
    return {key: np.asarray(value) for key, value in result.items()}


def finite(value):
    return float(value) if np.isfinite(value) else None


def adaptive(train_feature, train_abs_error, calibration, test):
    keep = np.isfinite(train_abs_error)
    if keep.sum() < 20:
        return {"status": "fewer than 20 finite training residuals"}
    x = np.log1p(train_feature[keep])
    origin, scale = float(x.mean()), max(float(x.std()), .05)
    z = (x-origin)/scale
    log_error = np.log(np.maximum(train_abs_error[keep], .05))
    slope = z @ (log_error-log_error.mean()) / (z @ z + 10)
    intercept = log_error.mean()

    def local(frame):
        return np.exp(intercept + slope*np.clip((np.log1p(frame["obs_norm"])-origin)/scale, -3, 3))

    cols = ["reference", "median", "lo", "hi", "obs_norm"]
    calibration, test = (x.dropna(subset=cols) for x in (calibration, test))
    if len(calibration) < 20 or test.empty:
        return {"status": "insufficient finite calibration or test predictions",
                "n_calibration": len(calibration), "n": len(test)}
    cal_error = np.abs(calibration.reference-calibration["median"])
    true_error = np.abs(test.reference-test["median"])
    periods = {"raw_width": lambda frame: np.maximum((frame.hi-frame.lo)/2, .05),
               "local": local, "constant": lambda frame: np.ones(len(frame))}
    result = {"n": len(test), "n_calibration": len(calibration), "n_scale_training": int(keep.sum())}
    groups = test.obs_norm >= np.median(train_feature)
    result["levels"] = {}
    result["finite_sample_reference"] = coverage_reference(len(calibration), len(test), .95)
    for name, scaling in periods.items():
        scores = (cal_error/scaling(calibration)).to_numpy()
        scale_test = scaling(test)
        tau = conformal_quantile(scores)
        margin = tau*scale_test
        result["levels"][name] = {}
        for level in range(80, 100):
            order = int(np.ceil(level*(len(scores)+1)/100))
            if order <= len(scores):
                evaluated = np.partition(scores, order-1)[order-1] * scale_test
                result["levels"][name][str(level)] = {
                    "coverage": float(np.mean(true_error <= evaluated)),
                    "width": float(np.median(2*evaluated)),
                }
        hit = np.asarray(true_error <= margin)
        width = np.asarray(2*margin)
        result[name] = {
            "coverage": float(hit.mean()), "width": float(np.median(width)),
            "groups": [{"n": int(g.sum()), "coverage": finite(hit[g].mean()) if g.any() else None,
                        "width": finite(np.median(width[g])) if g.any() else None}
                       for g in (np.asarray(~groups), np.asarray(groups))],
        }
    return result


def coverage_reference(n_calibration, n_test, confidence):
    """Central predictive range for empirical coverage with continuous IID scores."""
    order = int(np.ceil(confidence*(n_calibration+1)))
    if order > n_calibration:
        return [1., 1.]
    return (betabinom.ppf([.025,.975], n_test, order, n_calibration+1-order)/n_test).tolist()


def case(target, name, raw, draws, source=None):
    with np.load(target) as f:
        wells, ids, grid, probes, train, val, test = (f[k] for k in (
            "wells", "chemicals", "grid", "probes", "train", "val", "test"))
    label = "heparg2d" if name == "HepaRG" else "u2os"
    pathway = PathwayEndpoint(reactome_map(probes, raw/f"httr_{label}_toxcast_probe_manifest.csv",
                                         raw/"NCBI2Reactome_All_Levels.txt"), len(probes))
    grid = np.log10(grid)
    bmr = np.maximum(np.median(wells[train].std(axis=2, ddof=1), axis=(0, 1)), 1e-9)
    curves = wells.mean(axis=2)
    whole, direct = [], []
    for start in range(0, len(wells), 8):
        batch = curves[start:start+8]
        whole.append(endpoints(batch, range(8), grid, bmr, pathway))
        direct.append(endpoints(batch, OBS, grid, bmr, pathway))
    whole, direct = ({key: np.concatenate([part[key] for part in results])
                      for key in results[0]} for results in (whole, direct))
    print(f"{name}: observed-series endpoints complete", flush=True)
    amplitude = np.linalg.norm((curves[:, OBS] - curves[train][:, OBS].mean(axis=0))
                               .reshape(len(wells), -1), axis=1)
    held = np.concatenate([val, test])
    model = ConditionalCurveModel().fit(wells[train])
    fit = predict(model, curves[held], grid, bmr, draws)
    print(f"{name}: within-line draws complete", flush=True)
    modes = {"Within": fit}
    n_source = 0
    if source:
        with np.load(source) as donor:
            dt = donor["train"]
            if not np.array_equal(donor["probes"], probes):
                raise ValueError("Transfer panel order differs")
            if set(ids[held]) & set(donor["chemicals"][dt]):
                raise ValueError("Target calibration or test chemicals overlap the source training split")
            frozen = ConditionalCurveModel().fit(donor["wells"][dt])
        n_source = len(dt)
        modes["Transfer"] = predict(frozen, curves[held], grid, bmr, draws)

    rows = []
    stats = {"n_train": len(train), "n_validation": len(val), "n_test": len(test),
             "n_source": n_source, "n_pathways": len(pathway.sets), "draws": draws}
    stats["mechanism"] = {
        "hit_vs_p5_rho": finite(spearmanr(whole["n_legacy_hits"][test], whole["p5_1"][test],
                                       nan_policy="omit").statistic),
        "early_hit_fraction": float(whole["n_early"][test].sum()/whole["n_legacy_hits"][test].sum()),
    }
    stats["endpoints"], stats["adaptive"] = {}, {}
    for rule in RULES:
        ref = whole[rule][test]
        direction = direct[rule][test]
        valid = np.isfinite(ref)
        stats["endpoints"][rule] = {
            "n": int(valid.sum()), "q": np.quantile(ref[valid], [.25,.5,.75]).tolist() if valid.any() else [],
            "near_floor": float(np.mean(ref[valid] <= grid[0]+.25)) if valid.any() else None}
        for mode, fit in modes.items():
            if rule not in fit and mode == "Transfer":
                continue
            result = fit.get(rule, np.full((len(held),3), np.nan))
            frame = pd.DataFrame({"chem": ids[held], "cell": name, "mode": mode, "rule": rule,
                                  "reference": whole[rule][held], "direct": direct[rule][held],
                                  "lo": result[:,0], "median": result[:,1], "hi": result[:,2],
                                  "obs_norm": amplitude[held]})
            if name == "U-2 OS" and rule == "p5_1" and mode == "Within":
                frame["hit_count"] = whole["n_legacy_hits"][held]
            validation, testing = frame.iloc[:len(val)], frame.iloc[len(val):]
            rows.append(testing)
            if rule in fit:
                abs_err = np.abs(whole[rule][train]-direct[rule][train])
                stats["adaptive"][f"{mode} {rule}"] = adaptive(amplitude[train], abs_err, validation, testing)
                ok = np.isfinite(ref)&np.isfinite(direction)&np.isfinite(testing["median"])
                dr = np.abs(ref[ok]-direction[ok])
                jr = np.abs(ref[ok]-testing["median"].to_numpy()[ok])
                if ok.any():
                    training_reference = whole[rule][train]
                    constant = float(np.nanmedian(training_reference))
                    stats["endpoints"][rule][mode] = {
                        "n": int(ok.sum()), "direct": float(np.median(dr)), "joint": float(np.median(jr)),
                        "train_constant": constant,
                        "constant_error": float(np.median(np.abs(ref[ok]-constant))),
                        "test_oracle_error": float(np.median(np.abs(ref[ok]-np.median(ref[ok])))),
                        "reference_q": np.quantile(ref[ok], [.25,.5,.75]).tolist(),
                        "joint_minus_constant_ci": paired_ci(np.abs(ref[ok]-constant)-jr,
                                                             np.random.default_rng(712), np.median),
                        "median_gain_ci": paired_ci(dr-jr, np.random.default_rng(712), np.median)}
    return stats, pd.concat(rows, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--cell", choices=["heparg", "u2os", "both"], default="both")
    args = p.parse_args()
    root, raw, out = Path("data/processed"), Path("data/raw"), Path("results")
    heparg = root/"heparg_matched.npz"
    jobs = [("heparg", heparg, "HepaRG", None), ("u2os", root/"u2os.npz", "U-2 OS", heparg)]
    with threadpool_limits(limits=4):
        for slug, dataset, cell, source in jobs:
            if args.cell not in ("both", slug):
                continue
            summary, rows = case(dataset, cell, raw, args.draws, source)
            rows.to_csv(root/f"endpoint_{slug}.csv", index=False)
            (out/f"endpoint_{slug}.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                                     encoding="utf-8")
            print(f"Completed {cell}", flush=True)


if __name__ == "__main__":
    main()
