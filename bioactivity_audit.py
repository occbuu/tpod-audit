"""Retrospective cohort-level anchor comparisons on fixed complete-case sets."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from anchor_tox21 import observations_from_release

SEED = 20261206
RELEASE = "pubchem_invitrodb_v4_3_19AUG2026.zip"
CLEAN = "assay_annotations_v43.xlsx"


def assay_types(annotation):
    af = pd.read_excel(annotation, sheet_name="assay_component_endpoint")
    af = af.loc[af.assay_component_endpoint_name.str.upper().str.startswith("TOX21_", na=False)]
    name = af.assay_component_endpoint_name.str.lower()
    function = af.assay_function_type.str.lower()
    cyto = (af.cell_viability_assay.eq(1) | af.burst_assay.eq(1) | function.eq("viability"))
    auxiliary = (function.isin(["background control", "substrate", "product"])
                 | name.str.contains(r"auto.?fluor|(?:^|_)(?:ch1|ch2|counter.?screen)(?:_|$)",
                                     flags=re.I, regex=True))
    return (set(af.loc[~(cyto|auxiliary), "aeid"]), set(af.loc[cyto, "aeid"]))


def assemble(raw, ids):
    atlas, info = observations_from_release(raw/RELEASE, ids)
    specific, viability = assay_types(raw/CLEAN)
    records = []
    for chemical, values in atlas.items():
        measured = {int(key): val for key,val in values.items()}
        vals = np.log10(list(measured.values()))
        clean = [value for key,value in measured.items() if key in specific]
        cyto = [value for key,value in measured.items() if key in viability]
        records.append({
            "chem": chemical, "raw_min": float(vals.min()), "raw_p5": float(np.percentile(vals,5)),
            "raw_median": float(np.median(vals)), "n_active": len(vals),
            "specific_p5": float(np.percentile(np.log10(clean),5)) if clean else np.nan,
            "specific_median": float(np.median(np.log10(clean))) if clean else np.nan,
            "n_specific": len(clean),
            "cytotoxicity_p5": float(np.percentile(np.log10(cyto),5)) if cyto else np.nan,
        })
    info.update({"n_annotated_specific": len(specific), "n_annotated_viability":len(viability),
                 "n_exported_specific_active_assays": len({int(a) for v in atlas.values() for a in v if int(a) in specific}),
                 "n_exported_viability_active_assays": len({int(a) for v in atlas.values() for a in v if int(a) in viability})})
    return pd.DataFrame(records), info


def bootstrap_correlation(data, draws=2000):
    """Return marginal and paired correlations, allowing for tied ranks."""
    if len(data) < 10:
        return None
    values = data.to_numpy()
    if np.unique(values[:, 0]).size < 2 or np.unique(values[:, 1]).size < 2:
        return None
    columns = data.columns[1:]
    rng = np.random.default_rng(SEED)
    samples = values[rng.integers(len(values), size=(draws, len(values)))]
    ranked = rankdata(samples, axis=1)
    centered = ranked-ranked.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(centered, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws_rho = (centered[:,:,:1]*centered[:,:,1:]).sum(axis=1)/(lengths[:,:1]*lengths[:,1:])
    result = {"n": len(data)}
    for i, name in enumerate(columns):
        if np.isfinite(draws_rho[:,i]).any():
            result[name] = float(spearmanr(values[:,0], values[:,i+1]).statistic)
            result[f"{name}_ci"] = np.nanquantile(draws_rho[:,i], [.025,.975]).tolist()
    if "median" in columns and "median" in result:
        delta = draws_rho[:,columns.get_loc("median")] - draws_rho[:,0]
        result["joint_minus_full_ci"] = np.nanquantile(delta,[.025,.975]).tolist()
    if {"specific_p5", "cytotoxicity_p5"} <= set(columns):
        delta = draws_rho[:, columns.get_loc("cytotoxicity_p5")] - draws_rho[:, columns.get_loc("specific_p5")]
        if np.isfinite(delta).any():
            result["viability_minus_filtered_ci"] = np.nanquantile(delta, [.025,.975]).tolist()
    if {"p5_1", "rank20_2"} <= set(columns):
        delta = draws_rho[:,columns.get_loc("rank20_2")] - draws_rho[:,columns.get_loc("p5_1")]
        if np.isfinite(delta).any():
            result["rank_minus_p5_ci"] = np.nanquantile(delta,[.025,.975]).tolist()
    return result


def compare(rows, anchors):
    out = {}
    for (cell, mode), data in rows.groupby(["cell","mode"]):
        cohort = {}
        complete_ref = data.pivot(index="chem", columns="rule", values="reference")
        rank_subset = complete_ref[["p5_1","rank20_2"]].dropna()
        cohort["same_chemicals"] = {}
        for anchor in ["raw_min","specific_p5","cytotoxicity_p5","oral_rat_noael"]:
            if anchor in anchors:
                common = anchors[["chem",anchor]].merge(rank_subset, on="chem").dropna()
                cohort["same_chemicals"][anchor] = bootstrap_correlation(common[[anchor,"p5_1","rank20_2"]])
        if {"specific_p5", "cytotoxicity_p5"} <= set(anchors.columns):
            keys = ["specific_p5", "cytotoxicity_p5"]
            common_anchors = anchors[["chem",*keys]].merge(rank_subset[["rank20_2"]],on="chem").dropna()
            cohort["same_chemicals_anchor_classes"] = bootstrap_correlation(common_anchors[["rank20_2",*keys]])
        if "hit_count" in data and data.hit_count.notna().any():
            legacy = data.loc[data.rule.eq("p5_1"),["chem","reference"]].merge(
                anchors[["chem","n_active"]],on="chem").dropna()
            cohort["legacy_vs_active_count"] = bootstrap_correlation(legacy[["n_active","reference"]])
        results = {}
        for rule, sub in data.groupby("rule"):
            matrices = {}
            merged = sub.merge(anchors,on="chem",validate="one_to_one")
            for anchor in ["raw_min","raw_p5","raw_median","specific_p5","specific_median",
                           "cytotoxicity_p5","oral_rat_noael"]:
                if anchor not in merged:
                    continue
                cols = [anchor, "reference"]
                if merged["direct"].notna().any():
                    cols.append("direct")
                if merged["median"].notna().any():
                    cols.append("median")
                # Preserve the full-series matched count before availability of sparse fits.
                full = merged[[anchor,"reference"]].dropna()
                full_result = bootstrap_correlation(full)
                paired = bootstrap_correlation(merged[cols].dropna()) if len(cols)>2 else None
                matrices[anchor] = {"full": full_result, "paired": paired}
            results[rule] = matrices
        cohort["endpoint"] = results
        out[f"{cell} {mode}"] = cohort
    return out


def cross_line_reference(rows):
    report = {}
    paired = rows.loc[rows["mode"].eq("Within")].pivot(
        index=["chem","rule"], columns="cell", values="reference")
    n_shared = rows.loc[rows["mode"].eq("Within")].groupby("chem").cell.nunique().eq(2).sum()
    for rule, same_chemicals in paired.groupby(level="rule"):
        common = same_chemicals[["HepaRG", "U-2 OS"]].dropna()
        report[rule] = {
            "n_eligible": len(common),
            "n_shared_test": int(n_shared),
            "ranks": bootstrap_correlation(common),
            "median_abs_log_difference": float(np.abs(common["HepaRG"]-common["U-2 OS"]).median())
                if len(common) else None,
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    raw, proc, out = Path("data/raw/toxcast"),Path("data/processed"),Path("results")
    cache, source_meta = proc/"activity_anchors.csv", proc/"activity_anchors.json"
    if args.prepare:
        ids = set()
        for cohort in ["u2os","heparg_matched"]:
            with np.load(proc/f"{cohort}.npz") as data:
                ids.update(data["chemicals"][data["test"]])
        values, info = assemble(raw, ids)
        values.to_csv(cache,index=False)
        source_meta.write_text(json.dumps(info,indent=2),encoding="utf-8")
        print(info,flush=True)
    else:
        values = pd.read_csv(cache)
        toxval = proc/"oral_rat_noael.csv"
        if toxval.exists():
            values = values.merge(pd.read_csv(toxval),on="chem",how="outer",validate="one_to_one")
        rows = pd.concat([pd.read_csv(proc/f"endpoint_{slug}.csv") for slug in ["heparg","u2os"]])
        sources = json.loads(source_meta.read_text())
        if toxval.exists():
            sources["toxvaldb"] = json.loads(toxval.with_suffix(".json").read_text())
        report = {"sources": sources, "results": compare(rows,values),
                  "cross_line_reference": cross_line_reference(rows)}
        (out/"bioactivity_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",
                                                 encoding="utf-8")
