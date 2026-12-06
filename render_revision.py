"""Build publication plots and tables from validated aggregate benchmark outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CELLS = ["HepaRG", "U-2 OS"]
RULES = ["p5_1", "p5_1349", "rank20_1349", "rank20_2", "rank20_constant_2", "reactome_1349"]
NAMES = ["p5, 1 SD", "p5, 1.349 SD", "Rank 20, 1.349 SD", "Rank 20, 2 SD",
         "Rank 20, 2 SD, offset", "Reactome, 1.349 SD"]
BLUE, ORANGE, GREEN, GRAY = "#076b9e", "#ad4c26", "#287b69", "#606873"
plt.rcParams.update({"font.size": 11, "axes.spines.top":False, "axes.spines.right":False,
                     "pdf.fonttype":42})


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(alignment, header, rows):
    header = " & ".join(header) + r" \\"
    return "\n".join([rf"\begin{{tabular}}{{{alignment}}}", r"\toprule", header, r"\midrule"] +
                     [" & ".join(row) + r" \\" for row in rows] +
                     [r"\bottomrule", r"\end{tabular}"])


def fmt(value, places=3):
    return "--" if value is None else f"{value:.{places}f}"


def interval(values):
    return "["+", ".join(fmt(x) for x in values)+"]"


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def mechanisms(out, stats):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.25), layout="constrained")
    ax = axes[0]
    early = np.linspace(-1.48,-1.38,50)
    sizes = np.arange(0,1501,10)
    late = np.linspace(-.5,1,1500)
    mixtures = [np.r_[early,late[:n]] for n in sizes]
    ax.plot(sizes,[np.percentile(x,5) for x in mixtures],label="p5",color=BLUE)
    ax.plot(sizes,[x[19] for x in mixtures],label="Rank 20",color=ORANGE)
    ax.set(xlabel="Number of added later crossings",ylabel=r"Summary (log$_{10}$ $\mu$M)",
           title="A. Fixed early crossings, variable denominator")
    ax.legend(frameon=False)
    ax = axes[1]
    y = np.arange(6)
    for shift, cell, color in [(-.13,"HepaRG",BLUE),(.13,"U-2 OS",ORANGE)]:
        for i, rule in enumerate(RULES):
            q = stats[cell]["endpoints"][rule]["q"]
            if q:
                ax.plot([q[0],q[2]],[i+shift]*2,c=color,label=cell if i==0 else None)
                ax.plot(q[1],i+shift,"o",color=color,ms=3)
    ax.set(yticks=y,yticklabels=NAMES,xlabel=r"Full-series tPOD (log$_{10}$ $\mu$M)",
           title="B. Held-out median and interquartile range")
    ax.invert_yaxis()
    ax.legend(frameon=False,loc="best")
    save(fig,out/"definition.pdf")


def anchor_plot(out, correlations):
    fig, axes = plt.subplots(1,2,figsize=(8.65,3.3),layout="constrained",sharey=True)
    for ax,cell in zip(axes,CELLS):
        info = correlations[f"{cell} Within"]["endpoint"]
        for shift, anchor, color, label, marker in [
            (-.13,"raw_min",GRAY,"Unfiltered minimum","o"),
            (.13,"specific_p5",GREEN,"Filtered p5","s"),
        ]:
            for i, rule in enumerate(RULES):
                x = info[rule][anchor]["full"]
                if x is not None:
                    rho = x["reference"]
                    lo,hi = x["reference_ci"]
                    ax.plot([lo,hi],[i+shift]*2,c=color)
                    ax.plot(rho,i+shift,marker,color=color,ms=4,label=label if i==0 else None)
        ax.axvline(0, color="#a0a0a0", linestyle=":")
        ax.set(yticks=np.arange(6),yticklabels=NAMES,title=cell,xlabel="Spearman correlation")
        ax.set_xlim(-.75,.75)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False,fontsize=8)
    save(fig,out/"anchor.pdf")


def matched_scatter(out, processed, correlations):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6), layout="constrained")
    tox21 = pd.read_csv(processed/"activity_anchors.csv", usecols=["chem", "specific_p5"])
    toxval = pd.read_csv(processed/"oral_rat_noael.csv")
    anchors = [("specific_p5", tox21, r"Filtered Tox21 p5 (log$_{10}$ $\mu$M)"),
               ("oral_rat_noael", toxval, r"Oral rat NOAEL (log$_{10}$ mg/kg/day)")]
    for i, (cell, slug) in enumerate(zip(CELLS, ["heparg", "u2os"])):
        frame = pd.read_csv(processed/f"endpoint_{slug}.csv")
        whole = frame.loc[frame["mode"].eq("Within")].pivot(
            index="chem", columns="rule", values="reference")
        for j, (anchor, values, xlabel) in enumerate(anchors):
            ax = axes[i, j]
            matched = values.merge(whole[["p5_1", "rank20_2"]], on="chem").dropna()
            stats = correlations[f"{cell} Within"]["same_chemicals"][anchor]
            for key, name, marker, color in [("p5_1", "Legacy p5", "o", BLUE),
                                              ("rank20_2", "Rank 20", "^", ORANGE)]:
                ax.scatter(matched[anchor], matched[key], s=15, alpha=.65, marker=marker,
                           color=color, linewidths=0,
                           label=f"{name} ({stats[key]:.2f})")
            ax.set(title=f"{cell}, n = {len(matched)}", xlabel=xlabel, ylim=(-2.1, 2.55))
            if j == 0:
                ax.set_ylabel(r"tPOD (log$_{10}$ $\mu$M)")
            ax.legend(loc="center right", frameon=False, fontsize=9)
    save(fig, out/"matched_anchors.pdf")


def transfer_plot(out, stats):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9), layout="constrained")
    comparators = [("HepaRG","Within",BLUE),("U-2 OS","Within",ORANGE),("U-2 OS","Transfer",GREEN)]
    ticks = np.arange(4)
    for i,(cell,mode,color) in enumerate(comparators):
        vals = [stats[cell]["endpoints"][k].get(mode,{}) for k in RULES[:4]]
        name = f"{cell} {mode.lower()}"
        axes[0].plot(ticks,[v.get("joint",np.nan) for v in vals],"o-",color=color,label=name)
        axes[1].plot(ticks,[v.get("n",0)/stats[cell]["n_test"] for v in vals],"s-",color=color)
    for ax,title,label in [(axes[0],"A. Paired point recovery","Median absolute error"),
                           (axes[1],"B. Estimability","Paired fraction of test cohort")]:
        ax.set(xticks=ticks,xticklabels=NAMES[:4],title=title,ylabel=label)
        ax.tick_params(axis="x",rotation=22)
    axes[0].legend(frameon=False,fontsize=7)
    save(fig,out/"transfer.pdf")


def calibration_plot(out, stats):
    fig, axes = plt.subplots(1,2,figsize=(8.6,2.8),layout="constrained")
    cases = [(cell,mode,key) for cell,mode in [("HepaRG","Within"),("U-2 OS","Within"),
             ("U-2 OS","Transfer")] for key in ["p5_1","rank20_2"]]
    y = np.arange(len(cases))
    for shift,method,marker,color in [(-.15,"constant","D",GRAY),(0,"raw_width","o",BLUE),
                                     (.15,"local","s",ORANGE)]:
        for i,(cell,mode,key) in enumerate(cases):
            scores = stats[cell]["adaptive"][f"{mode} {key}"]
            if method in scores:
                axes[0].plot(scores[method]["coverage"]*100,i+shift,marker,ms=5,color=color,
                             label={"constant":"Constant","raw_width":"Raw-width scaled","local":"Residual normalized"}[method] if i==0 else None)
                axes[1].plot(scores[method]["width"],i+shift,marker,ms=5,color=color)
    labels = [f"{cell} {mode.lower()}, {'p5' if key=='p5_1' else 'rank 20'}" for cell,mode,key in cases]
    for ax,label in zip(axes,["Empirical coverage (%)",r"Median width (log$_{10}$ $\mu$M)"]):
        ax.set(yticks=y,yticklabels=labels,xlabel=label)
        ax.invert_yaxis()
    axes[1].tick_params(labelleft=False)
    axes[0].axvline(95,ls=":",c="#888888")
    axes[0].legend(frameon=False,fontsize=7,ncols=3,loc="lower left",bbox_to_anchor=(0,1))
    save(fig,out/"adaptive.pdf")


def followup(out, stats):
    fig, axes = plt.subplots(1,2,figsize=(8.5,2.8),layout="constrained")
    for cell, ax in zip(CELLS,axes):
        for n,color in [(1,BLUE),(2,ORANGE)]:
            data = stats[cell][f"p5_1 {n}"].get("budgets",[])
            if not data:
                continue
            x = [d["fraction"]*100 for d in data]
            ax.plot(x,[d["mean_error"]["triage"] for d in data],"o-",color=color,label=f"{n} added, width")
            ax.plot(x,[d["mean_error"]["random_expected"] for d in data],"--",color=color,label=f"{n} added, random")
        ax.set(title=cell,xlabel="Chemicals followed up (%)",ylabel="Mean absolute error")
    axes[0].legend(frameon=False,fontsize=7)
    save(fig,out/"budget.pdf")


def main(root=Path("results"), out=Path("generated"), processed=Path("data/processed"),
         summary_only=False):
    out.mkdir(parents=True,exist_ok=True)
    stats = {name:load(root/f"endpoint_{slug}.json") for name,slug in zip(CELLS,["heparg","u2os"])}
    correlations = load(root/"bioactivity_audit.json")["results"]
    replay = load(root/"followup_audit.json")
    mechanisms(out,stats)
    anchor_plot(out,correlations)
    if not summary_only:
        matched_scatter(out, processed, correlations)
    transfer_plot(out,stats)
    calibration_plot(out,stats)
    followup(out,replay)
    anchors = []
    diagnostics = []
    cal = []
    for cell in CELLS:
        for k,label in zip(RULES,NAMES):
            d = stats[cell]["endpoints"][k]
            diagnostics.append([cell,label,str(d["n"]), fmt(d["q"][1] if d["q"] else None),
                                fmt(d["near_floor"]),str(d.get("Within",{}).get("n","--")),
                                fmt(d.get("Within",{}).get("joint"))])
            r = correlations[f"{cell} Within"]["endpoint"][k]["specific_p5"]
            p = r["paired"]
            f = r["full"]
            anchors.append([cell,label,str(f["n"]) if f else "--",fmt(f["reference"] if f else None),
                            str(p["n"]) if p else "--",fmt(p.get("direct") if p else None),
                            fmt(p.get("median") if p else None),
                            interval(p["joint_minus_full_ci"]) if p and "joint_minus_full_ci" in p else "--"])
        for k in ("p5_1","rank20_2"):
            for mode in ("Within","Transfer"):
                v = stats[cell]["adaptive"].get(f"{mode} {k}",{})
                if "local" in v:
                    cal.append([cell,mode,"p5" if k=="p5_1" else "Rank 20",str(v["n_calibration"]),str(v["n"])] +
                               [f'{100*v[t]["coverage"]:.1f} / {v[t]["width"]:.2f}'
                                for t in ("constant","raw_width","local")])
    for name,text in {
        "revision_endpoints":table("llrrrrr",["Cell","Rule","Full $n$","Median","At floor","Paired $n$","Joint error"],diagnostics),
        "revision_anchor":table("llrrrrrr",["Cell","Rule","Full $n$","Full $\\rho$","Paired $n$","Direct $\\rho$","Joint $\\rho$","Diff. CI"],anchors),
        "revision_calibration":table("lllrrrrr",["Cell","Mode","Rule","Cal. $n$","Test $n$","Constant","Raw width","Local"],cal),
    }.items():
        (out/f"{name}.tex").write_text(text+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("generated"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--summary-only", action="store_true",
                        help="Render the five aggregate figures and three tables without per-chemical inputs")
    args = parser.parse_args()
    main(args.results, args.out, args.processed, args.summary_only)
