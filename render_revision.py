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
    percentile = .05
    last_early = (len(early)-1)/percentile + 1 - len(early)
    first_late = len(early)/percentile + 1 - len(early)
    sizes = np.unique(np.r_[np.arange(0,1501,10), np.arange(int(last_early),int(first_late)+1)])
    ax.axvspan(last_early+1,first_late,color="#d7e5ed",alpha=.8,linewidth=0)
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
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.8), layout="constrained")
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
            for key, name, marker, color in [("p5_1", "p5, 1 SD", "o", BLUE),
                                              ("rank20_2", "Rank 20", "^", ORANGE)]:
                ax.scatter(matched[anchor], matched[key], s=15, alpha=.65, marker=marker,
                           color=color, linewidths=0,label=name)
            ax.axhline(2, color="#aeb6c0", linestyle=":", linewidth=1)
            ax.set(title=(f"{cell} | n={len(matched)} | "
                          f"ρ: {stats['p5_1']:.2f}, {stats['rank20_2']:.2f}"),
                   xlabel=xlabel, ylim=(-2.1, 2.55))
            if j == 0:
                ax.set_ylabel(r"tPOD (log$_{10}$ $\mu$M)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=2,frameon=False)
    save(fig, out/"matched_anchors.pdf")


def transfer_plot(out, stats):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    ticks = np.arange(4)
    u = stats["U-2 OS"]["endpoints"]
    h = stats["HepaRG"]["endpoints"]
    for offset, cell, mode, field, name, color, marker in [
        (-.24,h,"Within","joint","HepaRG joint",BLUE,"o"),
        (-.12,u,"Within","joint","U-2 OS joint",ORANGE,"s"),
        (0.,u,"Transfer","joint","U-2 OS frozen weights",GREEN,"^"),
        (.12,u,"Transfer","direct","U-2 OS direct",GRAY,"D"),
        (.24,u,"Transfer","constant_error","U-2 OS training median","#9d448a","X"),
    ]:
        vals = [cell[k][mode] for k in RULES[:4]]
        axes[0].plot(ticks+offset,[v[field] for v in vals],marker,ls="none",color=color,ms=5,label=name)
        if field=="joint":
            denom=stats["HepaRG" if cell is h else "U-2 OS"]["n_test"]
            axes[1].plot(ticks+offset,[v["n"]/denom for v in vals],marker,ls="none",color=color,ms=5)
    for ax,title,label in [(axes[0],"A. Paired point recovery","Median absolute error"),
                           (axes[1],"B. Estimability","Paired fraction of test cohort")]:
        ax.set(xticks=ticks,xticklabels=NAMES[:4],title=title,ylabel=label,xlim=(-.45,3.45))
        ax.tick_params(axis="x",rotation=22)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=3,fontsize=8,frameon=False)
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
    sources = []
    for slug in ("heparg","u2os"):
        report = load(root/f"review_{slug}.json")
        for direction in ("HepaRG to U-2 OS","U-2 OS to HepaRG"):
            group = report[direction]
            for rule in ("p5_1","rank20_2"):
                m = group["rules"][rule]
                sources.append([direction,group["panel"],"p5" if rule=="p5_1" else "Rank 20",
                                str(m["n"]),fmt(m["direct"]),fmt(m["joint"]),
                                fmt(m["constant_error"]),fmt(m["joint_rank_rho"])])
    well_rows = []
    sensitivity = load(root/"review_wells.json")
    for cell in CELLS:
        for key,label in [("legacy_vs_fixed","p5 / rank 20"),("baseline","Zero / fitted offset"),
                          ("screened_legacy_vs_fixed","p5 / rank 20 + screen"),
                          ("screened_baseline","Zero / fitted offset + screen")]:
            row=sensitivity[cell]["matched"][key]
            estimates=[v for k,v in row.items() if k!="n" and not k.endswith("_ci")] if row else []
            well_rows.append([cell,label,str(row["n"]) if row else "--",
                              *(map(fmt,estimates) if estimates else ["--","--"])])
    for name,text in {
        "review_transfer":table("lllrrrrr",["Direction","Panel","Rule","$n$","Direct","Joint",
                                             "Median","Joint rank"],sources),
        "review_wells":table("llrrr",["Cell","Comparison","$n$","First $\\rho$","Second $\\rho$"],well_rows),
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
