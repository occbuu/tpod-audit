"""Interactive companion for the tPOD endpoint audit."""
import json
from pathlib import Path
from importlib.util import find_spec

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import spearmanr
import streamlit as st
from threadpoolctl import threadpool_limits

if find_spec("demo_app") is not None:
    from demo_app.tpod_engine import compute, parse_profile
else:
    from tpod_engine import compute, parse_profile

ASSETS = Path(__file__).resolve().parent/"assets"
NAMES = {"p5_1":"p5, 1 SD","p5_1349":"p5, 1.349 SD","rank20_1349":"Rank 20, 1.349 SD",
         "rank20_2":"Rank 20, 2 SD","rank20_constant_2":"Rank 20, fitted offset",
         "reactome_1349":"Reactome pathway"}
ANCHORS = {"Filtered Tox21 p5":"specific_p5","Unfiltered Tox21 minimum":"raw_min",
           "Viability/burst p5":"cytotoxicity_p5","Oral rat NOAEL":"oral_rat_noael"}

st.set_page_config(page_title="tPOD Audit",layout="wide")
st.title("tPOD Audit")
st.caption("How endpoint definitions change rankings, recovery and follow-up in HepaRG and U-2 OS")


@st.cache_data
def load_csv(name):
    return pd.read_csv(ASSETS/f"{name}.csv")


@st.cache_data
def load_json(name):
    return json.loads((ASSETS/f"{name}.json").read_text(encoding="utf-8"))


@st.cache_data
def cohort():
    with np.load(ASSETS/"u2os_subset.npz",allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


@st.cache_data
def live(curves, observed, grid, noise, multiplier, method, rank, offset, in_grid):
    with threadpool_limits(limits=3):
        return compute(curves,observed,grid,noise,multiplier,method,rank,offset,in_grid)


def rho(x,y):
    return spearmanr(x,y).statistic if len(x)>=5 and pd.Series(x).nunique()>1 and pd.Series(y).nunique()>1 else None


def lab():
    st.header("Endpoint definition lab")
    with st.expander("How the p5 denominator changes the endpoint",expanded=True):
        later=st.slider("Added later crossings",0,1500,300,10)
        early=np.linspace(-1.48,-1.38,50)
        crossings=np.r_[early,np.linspace(-.5,1.,1500)[:later]]
        a,b=st.columns(2)
        a.metric("p5 (log₁₀ µM)",f"{np.percentile(crossings,5):.3f}")
        b.metric("20th crossing (log₁₀ µM)",f"{early[19]:.3f}")
        st.caption("The 50 illustrative early crossings stay fixed as later crossings are added.")
    controls,view=st.columns([1,2.2])
    data=cohort()
    with controls:
        source=st.radio("Profile source",["30 sampled U-2 OS chemicals","Upload a profile"])
        bmr=st.slider("Benchmark response (SD)",.8,2.5,1.,.05)
        method=st.radio("Aggregation",["Percentile","Rank"],horizontal=True)
        rank=st.selectbox("Percentile",[5,10]) if method=="Percentile" else st.selectbox("Fixed rank",[10,20,50],index=1)
        offset=st.checkbox("Fit a constant offset")
        in_grid=st.checkbox("Restrict crossings to the measured range")
        for label,name in [("Eight-dose sample CSV","profile_example.csv"),("Four-dose sample CSV","profile_four_doses.csv")]:
            st.download_button(label,(ASSETS/name).read_bytes(),name,"text/csv")
        if source.startswith("Upload"):
            upload=st.file_uploader("Preprocessed U-2 OS profile",type=["csv"],max_upload_size=5)
            if upload is None:
                return
            try:
                curves,observed=parse_profile(pd.read_csv(upload),data["grid"],data["probes"])
            except (ValueError,pd.errors.ParserError) as exc:
                view.error(str(exc))
                return
        else:
            curves,observed=data["curves"],np.arange(8)
    with view:
        if offset and len(observed)<=4:
            st.info("The free-offset fit on dose means requires at least five measured concentrations.")
            return
        values,hits=live(curves,observed,data["grid"],data["noise"],bmr,method,rank,offset,in_grid)
        if source.startswith("Upload"):
            st.metric("Profile tPOD (log₁₀ µM)",f"{values[0]:.3f}" if np.isfinite(values[0]) else "Unavailable")
            st.metric("Qualifying probes",int(hits[0]))
            return
        anchor=load_csv("activity_anchors")[["chem","specific_p5"]]
        frame=pd.DataFrame({"chem":data["dtxsid"],"tPOD":values,"Crossings":hits}).merge(anchor,on="chem")
        matched=frame.dropna(subset=["tPOD","specific_p5"])
        recovery=frame.tPOD.dropna()
        correlation=rho(matched.tPOD,matched.specific_p5)
        a,b,c=st.columns(3)
        a.metric("Finite tPOD",f"{len(recovery)} / {len(frame)}")
        b.metric("Near minimum dose",f"{(recovery<=np.log10(data['grid'][0])+.25).mean():.0%}" if len(recovery) else "Unavailable")
        c.metric("Spearman ρ",f"{correlation:+.3f}" if correlation is not None else "Unavailable")
        fig=px.scatter(matched,x="specific_p5",y="tPOD",hover_name="chem",hover_data=["Crossings"],
                       labels={"specific_p5":"Filtered Tox21 p5 (log₁₀ µM)","tPOD":"tPOD (log₁₀ µM)"})
        st.plotly_chart(fig,width="stretch")
        st.caption("This seeded 30-chemical sample illustrates live recomputation. The concordance tab contains the full cohorts.")


def concordance():
    st.header("Bioactivity and in vivo concordance")
    a,b,c=st.columns(3)
    cell=a.selectbox("Cell line",["HepaRG","U-2 OS"],key="concordance")
    name=b.selectbox("Anchor",list(ANCHORS))
    anchor=ANCHORS[name]
    matched=c.checkbox("Use the same chemicals for p5 and rank 20",value=True)
    data=load_csv("endpoint_heparg" if cell=="HepaRG" else "endpoint_u2os")
    values=load_csv("activity_anchors").merge(load_csv("oral_rat_noael"),on="chem",how="outer")
    frame=data.loc[data["mode"].eq("Within")].merge(values,on="chem").dropna(subset=["reference",anchor])
    rules=["p5_1","rank20_2"]
    if matched:
        paired=frame.loc[frame.rule.isin(rules)]
        shared=paired.groupby("chem").rule.nunique().loc[lambda n:n.eq(2)].index
        frame=paired.loc[paired.chem.isin(shared)]
    else:
        rules=st.multiselect("Endpoint rules",list(NAMES),default=rules,format_func=NAMES.get)
        frame=frame.loc[frame.rule.isin(rules)]
    frame=frame.assign(Endpoint=frame.rule.map(NAMES))
    results=[]
    for key,group in frame.groupby("Endpoint"):
        results.append({"Endpoint":key,"Matched chemicals":len(group),
                        "Spearman ρ":rho(group.reference,group[anchor])})
    st.dataframe(pd.DataFrame(results),hide_index=True,width="stretch")
    units="log₁₀ mg/kg/day" if anchor=="oral_rat_noael" else "log₁₀ µM"
    fig=px.scatter(frame,x=anchor,y="reference",color="Endpoint",hover_name="chem",
                   hover_data=["n_active"],labels={anchor:f"{name} ({units})","reference":"tPOD (log₁₀ µM)"})
    st.plotly_chart(fig,width="stretch")


def transfer():
    st.header("Frozen completion and interval calibration")
    cell=st.selectbox("Target cell line",["U-2 OS","HepaRG"],key="transfer")
    stats=load_json("endpoint_u2os" if cell=="U-2 OS" else "endpoint_heparg")
    rows=[]
    for field in ("direct","joint","constant_error"):
        for key in list(NAMES)[:4]:
            info=stats["endpoints"][key]
            for mode in info.keys() & {"Within","Transfer"}:
                rule=info[mode]
                rows.append({"Rule":NAMES[key],"Model":f"{mode} · "+{
                    "direct":"Direct Hill","joint":"Joint ridge","constant_error":"Training median"}[field],
                             "Median absolute error":rule[field],"Paired n":rule["n"]})
    fig=px.scatter(pd.DataFrame(rows),x="Rule",y="Median absolute error",color="Model",hover_data=["Paired n"])
    st.plotly_chart(fig,width="stretch")
    p=st.selectbox("Calibration rule",list(stats["adaptive"]),format_func=lambda x:x.replace(x.split()[-1],NAMES[x.split()[-1]]))
    level=st.slider("Nominal coverage (%)",80,99,95)
    results=stats["adaptive"][p]
    summary=[]
    for key,by_level in results["levels"].items():
        selected=by_level.get(str(level),{})
        summary.append({"Method":key,"Empirical coverage":selected.get("coverage"),
                        "Median width (log₁₀ µM)":selected.get("width")})
    st.dataframe(pd.DataFrame(summary),hide_index=True,width="stretch",
                 column_config={"Empirical coverage":st.column_config.NumberColumn(format="percent")})
    st.caption(f"{results['n_calibration']} calibration chemicals and {results['n']} test chemicals. "
               "A blank result denotes an unbounded interval at this finite calibration size.")
    for file in ("review_heparg","review_u2os"):
        path=ASSETS/f"{file}.json"
        if path.exists():
            module=load_json(file)
            direction="HepaRG to U-2 OS" if cell=="U-2 OS" else "U-2 OS to HepaRG"
            with st.expander(f"{direction} · {module[direction]['panel']} panel"):
                st.dataframe(pd.DataFrame(module[direction]["rules"]).T,width="stretch")


def followup():
    st.header("Measured follow-up replay")
    a,b,c=st.columns(3)
    cell=a.selectbox("Cell line",["HepaRG","U-2 OS"],key="followup")
    rule=b.selectbox("Endpoint",["p5_1","rank20_2"],format_func=NAMES.get)
    count=c.radio("Additional doses",[1,2],horizontal=True)
    policy=load_json("followup_audit")[cell][f"{rule} {count}"]
    budget=st.select_slider("Budget (%)",options=[10,20,30,40,50],value=30)
    data=pd.DataFrame([{"Budget (%)":round(100*r["fraction"]),**r["mean_error"]} for r in policy["budgets"]])
    picked=data.loc[data["Budget (%)"].eq(budget)].iloc[0]
    a,b,c=st.columns(3)
    for widget,key,name in [(a,"initial","Before follow-up"),(b,"triage","Predictive-width selection"),
                            (c,"random_expected","Random selection (expected)")]:
        widget.metric(name,f"{picked[key]:.3f}")
    fig=go.Figure()
    for key,label in [("initial","Before follow-up"),("triage","Predictive width"),("random_expected","Random expected")]:
        fig.add_scatter(x=data["Budget (%)"],y=data[key],mode="lines+markers",name=label)
    fig.add_vline(x=budget,line_dash="dot")
    fig.update_layout(xaxis_title="Follow-up budget (%)",yaxis_title="Mean absolute error (log₁₀ µM)")
    st.plotly_chart(fig,width="stretch")
    st.caption(f"Added concentration levels {policy['additional_levels']} were selected on calibration chemicals.")


for tab,screen in zip(st.tabs(["Definition lab","Concordance","Transfer and calibration","Follow-up"]),
                      (lab,concordance,transfer,followup)):
    with tab:
        screen()
