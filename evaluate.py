"""Aggregate-only evaluation for independent calibration and limited follow-up."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DRAWS = 2000
SEED = 20261206


def paired_ci(values, rng, statistic=np.mean):
    samples = values[rng.integers(len(values), size=(DRAWS, len(values)))]
    return np.quantile(statistic(samples, axis=1), [0.025, 0.975]).tolist()


def conformal_quantile(scores, alpha=0.05):
    """Finite-sample conformal order statistic, with an explicit infinite case."""
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return float(np.partition(scores, k - 1)[k - 1]) if k <= len(scores) else np.inf


def calibrate(validation, test, min_group_size=20, threshold=None):
    columns = ["obs_norm", "reference", "median", "lo", "hi"]
    for frame in (validation, test):
        if frame["chem"].duplicated().any():
            raise ValueError("Duplicate chemical in calibration or test")
    if set(validation.chem) & set(test.chem):
        raise ValueError("Calibration and test chemicals overlap")
    n_test = len(test)
    validation = validation.dropna(subset=columns).reset_index(drop=True)
    test = test.dropna(subset=columns).reset_index(drop=True)
    if len(validation) < min_group_size or test.empty:
        raise ValueError("Insufficient finite estimates for calibration")
    rng = np.random.default_rng(SEED)
    if threshold is None:
        order = rng.permutation(len(validation))
        fit_size = max(1, len(order) // 3)
        threshold = float(validation.iloc[order[:fit_size]].obs_norm.median())
        calibration = validation.iloc[order[fit_size:]]
    else:
        fit_size = 0
        calibration = validation
    cal_groups = (calibration.obs_norm.to_numpy() >= threshold).astype(int)
    test_groups = (test.obs_norm.to_numpy() >= threshold).astype(int)
    scale = np.maximum((calibration.hi - calibration.lo).to_numpy() / 2, 0.05)
    scores = np.abs(calibration.reference - calibration["median"]).to_numpy() / scale
    global_factor = conformal_quantile(scores)
    if not np.isfinite(global_factor):
        raise ValueError("Insufficient samples for a finite global interval")
    counts = np.bincount(cal_groups, minlength=2)
    fallback = counts < min_group_size
    factors = np.array([global_factor if fallback[i] else conformal_quantile(scores[cal_groups == i])
                        for i in (0, 1)])
    scale_test = np.maximum((test.hi - test.lo).to_numpy() / 2, 0.05)
    err = np.abs(test.reference - test["median"]).to_numpy()
    global_width = 2 * global_factor * scale_test
    strata_width = 2 * factors[test_groups] * scale_test
    global_cover = err <= global_width / 2
    strata_cover = err <= strata_width / 2
    raw_cover = test.reference.between(test.lo, test.hi)
    return {
        "n_test": n_test, "n_evaluated": len(test), "threshold": threshold,
        "n_threshold": fit_size, "n_calibration": len(calibration),
        "n_calibration_by_group": counts.tolist(), "used_global_by_group": fallback.tolist(),
        "global_factor": global_factor, "stratified_factors": factors.tolist(),
        "raw": {"coverage": float(raw_cover.mean()), "width": float((test.hi-test.lo).median())},
        "global": {"coverage": float(global_cover.mean()), "width": float(np.median(global_width))},
        "stratified": {"coverage": float(strata_cover.mean()), "width": float(np.median(strata_width))},
        "coverage_difference_ci": paired_ci(strata_cover.astype(float) - global_cover, rng),
        "median_paired_width_difference_ci": paired_ci(strata_width-global_width, rng, np.median),
        "groups": [
            {"n": int(sel.sum()), "global_coverage": float(global_cover[sel].mean()),
             "stratified_coverage": float(strata_cover[sel].mean()),
             "global_width": float(np.median(global_width[sel])),
             "stratified_width": float(np.median(strata_width[sel]))}
            if sel.any() else {"n": 0}
            for sel in [test_groups == 0, test_groups == 1]
        ],
    }


def followup(test, error_col, final_col, width_col, fraction=0.30):
    """Replay measured follow-up; marginalize random selection at the same budget."""
    complete = test.dropna(subset=[error_col, final_col, width_col])
    size = len(complete)
    if size < 2:
        raise ValueError("Insufficient evaluable test chemicals for follow-up")
    before = complete[error_col].to_numpy()
    after = complete[final_col].to_numpy()
    budget = int(round(size * fraction))
    select = np.argsort(-complete[width_col].to_numpy(), kind="stable")[:budget]
    observed = before.copy()
    observed[select] = after[select]
    p = budget / size
    return {
        "n_total": len(test), "n_evaluable": size, "n_followup": budget,
        "mean_error": {"initial": float(before.mean()), "triage": float(observed.mean()),
                       "random_expected": float(((1 - p) * before + p * after).mean())},
        "within_decade": {
            "initial": float((before < 1).mean()), "triage": float((observed < 1).mean()),
            "random_expected": float(((1 - p) * (before < 1) + p * (after < 1)).mean()),
        },
        "p90_initial": float(np.quantile(before, .90)),
        "p90_triage": float(np.quantile(observed, .90)),
    }


def anchor_agreement(test, activity):
    """Compare paired Spearman correlations against a separately measured anchor."""
    cols = ["chem", "bioactivity", "reference", "median", "direct"]
    combined = test.merge(activity, on="chem", validate="one_to_one")
    matched = combined[cols].dropna()
    if (len(matched) < 10
            or any(matched[col].nunique() < 2 for col in cols[1:])):
        return {"n_test": len(test), "n_matched": len(matched), "status": "insufficient variation"}
    values = matched[cols[1:]].to_numpy()

    def correlations(data):
        return np.asarray(spearmanr(data, axis=0).statistic)[0, 1:]

    observed = correlations(values)
    rng = np.random.default_rng(SEED)
    delta = []
    for idx in rng.integers(len(values), size=(DRAWS, len(values))):
        reference, joint, _ = correlations(values[idx])
        delta.append(joint-reference)
    return {
        "n_test": len(test), "n_matched": len(matched),
        "reference_rho": float(observed[0]), "joint_rho": float(observed[1]),
        "direct_rho": float(observed[2]), "joint_minus_reference": float(observed[1]-observed[0]),
        "joint_minus_reference_ci": np.nanquantile(delta, [.025, .975]).tolist(),
    }


def archived_layout(tp, strategy, name, design):
    tp = tp.loc[tp.design_tag.eq(design),
                ["chem", "gold", "ridge_joint_med", "ridge_joint_lo", "ridge_joint_hi"]]
    merged = tp.merge(strategy, on="chem", validate="one_to_one")
    if len(merged) != len(tp) or not np.allclose(merged.gold_x, merged.gold_y):
        raise ValueError(f"Archived {name} identifiers or reference tPODs differ")
    return merged.rename(columns={"gold_x": "reference", "ridge_joint_med": "median",
                                  "ridge_joint_lo": "lo", "ridge_joint_hi": "hi"})


def archived(source):
    val_tp = pd.read_csv(source / "s50_joint_tpod_rows_val.csv")
    test_tp = pd.read_csv(source / "s50_joint_tpod_rows_test.csv")
    design_test = pd.read_csv(source / "s51_triage_nextdose_rows_test.csv")
    report = {}
    for name, design in [("even_1+3+6+8", "budget_m4"), ("archived_3+5+7+8", "sparse_main_3+5+7+8")]:
        feature_val = pd.read_csv(source / f"s51_triage_rows_val_{name}.csv")
        val = archived_layout(val_tp, feature_val, name, design)
        test = archived_layout(test_tp, design_test.loc[design_test.design_name.eq(name)], name, design)
        report[name] = {
            "calibration": calibrate(val, test),
            "fixed_fifth": followup(test, "err4", "err5_fixed_val", "ridge_joint_width"),
            "ridge_fifth": followup(test, "err4", "err5_bayes_ridge", "ridge_joint_width"),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/archive"))
    parser.add_argument("--out", type=Path, default=Path("results/heparg_archived.json"))
    args = parser.parse_args()
    result = archived(args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
