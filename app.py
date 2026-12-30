"""Credit Decision Classifier • Streamlit application."""
from pathlib import Path
from dataclasses import asdict
import json
import hashlib
import io
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, precision_recall_curve

from src.loan_model import (Config, FEATURES, NUMERIC, CATEGORICAL, LABELS, TARGET, read_dataset,
                   clean_dataset, train_model, notebook_config, evaluate, classification,
                   matrix, coefficients, predict, subgroup_metrics, export_model, read_csv_frame)

BASE = Path(__file__).resolve().parent
TEAL, BLUE, ORANGE, INK = "#087E83", "#426C9E", "#C87948", "#182B3D"
PALETTE = ["#8CB1C6", "#087E83"]
st.set_page_config(page_title="Credit Decision Classifier", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {background: #102B40;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {color: #F1F6FA;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {color:#61D6CF;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding: .35rem 0;}
[data-testid="stMetric"] {background:white; border:1px solid #DCE5ED; border-radius:12px;
padding: 1rem 1.15rem; min-height: 102px;}
[data-testid="stMetricValue"] {font-weight: 650; letter-spacing:-.045em;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#FFFFFF; border-radius:12px;}
h1,h2,h3 {letter-spacing:-.025em;}
.stButton button[kind="primary"] {font-weight:600;}
.stDownloadButton button {border-radius:8px;}
.hero {background: linear-gradient(115deg,#133449,#075D66); color:#E8F5F6;
padding: 22px 28px; border-radius:14px; margin-bottom: 14px;}
.hero h1 {color:white; font-size:2.15rem; margin:0 0 8px; padding:0;}
.hero p {margin:0; font-size:1rem; color:#D5E8EC;}
.kicker {text-transform:uppercase; font-size:.72rem; font-weight:650; letter-spacing:.1em;
color:#7CDBD3; margin-bottom:4px;}
.pill {background:#EDF8F7; color:#08666A; display:inline-block; border-radius:6px;
padding:5px 10px; font-weight:600; font-size:.8rem;}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data(data_bytes):
    return read_dataset(io.BytesIO(data_bytes))

def fmt_pct(n): return f"{n:.1%}"
def fmt_int(n): return f"{n:,.0f}"
def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)
def metrics(items):
    cols = st.columns(len(items))
    for c, (label, val, helptext) in zip(cols, items):
        c.metric(label, val, help=helptext)
def show(chart, height=270):
    st.altair_chart(chart.properties(height=height).configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11,titleFontSize=12,gridColor="#E7EEF3"),
        width="stretch", theme=None)
def label(col): return LABELS.get(col, col)
def table(df, *, hide_index=True, **kwargs):
    st.dataframe(df, hide_index=hide_index, width="stretch", **kwargs)
def download_csv(name, df, key, index=False):
    st.download_button(name, df.to_csv(index=index).encode(), file_name=key+".csv",
                       mime="text/csv", key="download_"+key, on_click="ignore")
def class_bar(df):
    counts = df[TARGET].value_counts().sort_index().rename_axis("Class").reset_index(name="Records")
    counts["Class"] = counts["Class"].astype(str)
    return alt.Chart(counts).mark_bar(cornerRadiusEnd=5, size=35).encode(
        x=alt.X("Records:Q", title="Observations"), y=alt.Y("Class:N", title="Encoded class"),
        color=alt.Color("Class:N", scale=alt.Scale(domain=["0","1"], range=PALETTE), legend=None),
        tooltip=["Class:N",alt.Tooltip("Records:Q",format=",")])
def category_rate(df,col):
    rates=df.groupby(col, observed=True)[TARGET].agg(["size","mean"]).reset_index().rename(
        columns={col:"Group","size":"Count","mean":"Class 1 rate"})
    return alt.Chart(rates).mark_bar(cornerRadiusEnd=4, color=TEAL).encode(
        x=alt.X("Class 1 rate:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0,1])),
        y=alt.Y("Group:N", sort="-x", title=label(col)),
        tooltip=["Group:N","Count:Q",alt.Tooltip("Class 1 rate:Q",format=".1%")])
def hist(df, col):
    # Aggregate in Python to avoid sending large row-level datasets to the browser.
    v=df[col].dropna()
    if v.empty:
        return alt.Chart(pd.DataFrame({"Value":[],"Count":[]})).mark_bar().encode(x="Value:Q",y="Count:Q")
    counts,edges=np.histogram(v,bins=35)
    b=pd.DataFrame({"Start":edges[:-1],"End":edges[1:],"Count":counts})
    return alt.Chart(b).mark_bar(color=TEAL, opacity=.9).encode(
        x=alt.X("Start:Q", title=label(col), bin="binned"),x2="End:Q",
        y=alt.Y("Count:Q",title="Records"),tooltip=[alt.Tooltip("Start:Q",format=".2f"),
        alt.Tooltip("End:Q",format=".2f"),"Count:Q"])
def curve_chart(df, x, y, *, fmt=".2f", baseline=None):
    chart=alt.Chart(df).mark_line(color=TEAL, strokeWidth=3).encode(
        x=alt.X(x+":Q", scale=alt.Scale(domain=[0,1]), axis=alt.Axis(format=fmt)),
        y=alt.Y(y+":Q", scale=alt.Scale(domain=[0,1]), axis=alt.Axis(format=fmt)),
        tooltip=[alt.Tooltip(x+":Q",format=".3f"),alt.Tooltip(y+":Q",format=".3f")])
    if baseline is not None:
        ref=alt.Chart(baseline).mark_line(strokeDash=[5,5],color="#8296AA").encode(
            x=x+":Q", y=y+":Q")
        chart=ref+chart
    return chart

try:
    path = Path(os.environ.get("LOAN_DATA_PATH", str(BASE / "data" / "loan_data.csv")))
    data_bytes = path.read_bytes()
    digest = hashlib.sha256(data_bytes).hexdigest()
    raw = load_data(data_bytes)
    if st.session_state.get("data_digest") != digest or "run" not in st.session_state:
        with st.spinner("Training the default logistic-regression model…"):
            st.session_state.run = train_model(raw)
            st.session_state.data_digest = digest
except FileNotFoundError:
    st.error("Dataset missing. Place your authorized CSV at data/loan_data.csv or set LOAN_DATA_PATH.")
    st.stop()
except (ValueError, OSError) as e:
    st.error(f"Unable to load or train on the dataset: {e}")
    st.stop()
if "threshold" not in st.session_state:
    st.session_state.threshold = .5
run = st.session_state.run
cfg = run["config"]
df = run["df"]

with st.sidebar:
    st.markdown("## Credit Decision Classifier")
    st.caption("LOGISTIC REGRESSION WORKBENCH")
    view = st.radio("Workflow", ["Overview", "Data explorer", "Model training", "Evaluation",
        "Model interpretation", "Scenario lab", "Batch scoring", "Exports & guide"],
        label_visibility="collapsed", key="nav")
    st.divider()
    st.markdown("**Active model**")
    st.markdown(f"{len(run['features'])} features · {len(run['X_train']):,} train rows")
    st.caption("Age and gender excluded" if cfg.exclude_age_gender else "Age and gender included (notebook audit)")
    st.slider("Classification threshold",.01,.99,step=.01,key="threshold",
        help="Controls the encoded class assigned to a score. Does not retrain the model.")
    st.caption("Research & education only. No credit decisions.")

# Slider can change on rerun, so calculate metrics and predictions once from current state.
threshold=st.session_state.threshold
m=evaluate(run,threshold)

if view == "Overview":
    st.markdown("""<div class="hero"><div class="kicker">Loan dataset · Model workbench</div>
    <h1>Explore. Train. Evaluate.</h1>
    <p>Analyze your loan data and inspect the logistic regression pipeline in one interactive workspace.</p></div>""",unsafe_allow_html=True)
    metrics([("Raw records",fmt_int(len(raw)),"Rows in the uploaded CSV"),
        ("Training-ready",fmt_int(len(df)),f"Age ≤ {cfg.max_age}; no other rows removed"),
        ("ROC-AUC",f"{m['ROC-AUC']:.3f}","ROC-AUC on held-out probability scores"),
        ("Accuracy",fmt_pct(m["Accuracy"]),f"At threshold {threshold:.2f}")])
    a,b=st.columns([1,1.15])
    with a.container(border=True):
        st.subheader("Target balance")
        st.caption("Observed distribution after cleaning")
        show(class_bar(df),235)
        st.caption(f"{fmt_pct(df[TARGET].mean())} of records have encoded class 1.")
    with b.container(border=True):
        st.subheader("Class 1 by loan purpose")
        st.caption("Observed proportions, not causal effects")
        show(category_rate(df,"loan_intent"),235)
    a,b=st.columns(2)
    with a.container(border=True):
        st.subheader("Active pipeline")
        st.write("One-hot encoding → standardized numeric features → logistic regression")
        st.write(f"**Split:** {1-cfg.test_size:.0%} train / {cfg.test_size:.0%} test  ·  Seed {cfg.seed}")
        st.write(f"**Features:** {len(run['features'])} of 13  ·  **C:** {cfg.c:g}")
        st.caption("All preprocessing is fitted only on training data.")
    with b.container(border=True):
        st.subheader("Model readiness")
        st.write(f"**{len(run['X_test']):,} held-out rows** · F1 {m['F1 (class 1)']:.3f}")
        st.write(f"**{len(raw)-len(df):,} age records removed** · {int(raw.isna().sum().sum()):,} missing cells in source")
        st.caption("The supplied documentation does not define the business meaning of class 0 or 1; use encoded labels only.")
    st.info("Use the sidebar to move from exploration to training, evaluation, interpretation and experimental scoring.")

elif view == "Data explorer":
    heading("Data explorer","Inspect the original CSV and the records retained by the active cleaning rule.")
    dataset=st.radio("Dataset",["Cleaned","Original"],horizontal=True)
    d=df if dataset=="Cleaned" else raw
    metrics([("Rows",fmt_int(len(d)),"Selected dataset"),("Columns",str(d.shape[1]),"13 input features and target"),
             ("Missing cells",f"{d.isna().sum().sum():,}","All columns"),("Duplicate rows",f"{d.duplicated().sum():,}","Exact duplicates")])
    t1,t2,t3,t4=st.tabs(["Distributions","Relationships","Data quality","Table & export"])
    with t1:
        a,b=st.columns(2)
        with a.container(border=True):
            st.subheader("Numerical distribution")
            num=st.selectbox("Feature",NUMERIC,index=7,format_func=label)
            show(hist(d,num),280)
            st.caption(f"Median: {d[num].median():,.2f} · Range: {d[num].min():,.2f}–{d[num].max():,.2f}")
        with b.container(border=True):
            st.subheader("Categorical profile")
            cat=st.selectbox("Category",CATEGORICAL,index=3,format_func=label)
            show(category_rate(d,cat),280)
    with t2:
        st.subheader("Numeric correlations")
        corr=d[NUMERIC+[TARGET]].corr().rename(index=label,columns=label)
        long=corr.rename_axis("Feature").reset_index().melt(id_vars="Feature",var_name="Other",value_name="Correlation")
        heat=alt.Chart(long).mark_rect().encode(x=alt.X("Other:N",title=None,axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("Feature:N",title=None), color=alt.Color("Correlation:Q",
                scale=alt.Scale(domain=[-1,0,1],range=["#B96B3B","#F4F7FA","#087E83"])),
            tooltip=["Feature:N","Other:N",alt.Tooltip("Correlation:Q",format=".3f")])
        show(heat,380)
        st.caption("Pearson correlations are descriptive and do not establish causation.")
        x,y=st.columns(2)
        with x: xcol=st.selectbox("X axis",NUMERIC,index=1,format_func=label)
        with y: ycol=st.selectbox("Y axis",NUMERIC,index=3,format_func=label)
        sample=d.sample(min(4000,len(d)),random_state=42).copy()
        sample["Class"]=sample[TARGET].astype(str)
        show(alt.Chart(sample).mark_circle(size=22,opacity=.45).encode(
            x=alt.X(xcol+":Q",title=label(xcol)),y=alt.Y(ycol+":Q",title=label(ycol)),
            color=alt.Color("Class:N",scale=alt.Scale(domain=["0","1"],range=PALETTE)),
            tooltip=[xcol,ycol,"Class"]),300)
        st.caption(f"Random sample of {len(sample):,} records for responsiveness.")
    with t3:
        st.subheader("Column profile")
        quality=pd.DataFrame({"Column":d.columns,"Type":d.dtypes.astype(str).values,
            "Missing":d.isna().sum().values,"Distinct":d.nunique().values})
        table(quality)
        st.subheader("Numerical summary")
        table(d[NUMERIC].describe().T.round(3),hide_index=False)
        st.warning(f"Cleaning matches the notebook by default: {len(raw)-len(df):,} records with age > {cfg.max_age} are excluded. No other data repairs are applied.")
    with t4:
        c1,c2=st.columns(2)
        with c1: purposes=st.multiselect("Loan purpose",sorted(d.loan_intent.unique()))
        with c2: classes=st.multiselect("Encoded class",[0,1],default=[0,1])
        filtered=d.loc[d[TARGET].isin(classes)]
        if purposes: filtered=filtered[filtered.loan_intent.isin(purposes)]
        st.caption(f"{len(filtered):,} matching records. Showing up to 1,000.")
        table(filtered.head(1000),height=440)
        download_csv("Download filtered CSV",filtered,"filtered_loan_data")

elif view == "Model training":
    heading("Model training","Configure and retrain a reproducible logistic regression pipeline.")
    st.info("The default research model excludes age and gender. Reproduction mode retains every feature exactly as in the notebook and is for comparative diagnostics only.")
    preset=st.radio("Training preset",["Custom research model","Reproduce source notebook"],horizontal=True)
    if preset=="Reproduce source notebook":
        st.write("Original setup: age ≤ 80 · 60/40 split · seed 42 · unstratified · C=1 · 100 iterations · all 13 features.")
        st.warning("Includes age and gender. Do not use this model for credit decisions.")
        if st.button("Train notebook baseline",type="primary"):
            with st.spinner("Fitting notebook baseline…"):
                try:
                    st.session_state.run=train_model(raw,notebook_config())
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
    else:
        with st.form("train_form",border=True):
            st.subheader("Data & split")
            a,b,c=st.columns(3)
            age=a.number_input("Maximum retained age",min_value=50,max_value=144,value=cfg.max_age,step=1)
            ratio=b.slider("Test fraction",.15,.50,float(cfg.test_size),.05)
            seed=c.number_input("Random seed",min_value=0,max_value=2147483647,value=cfg.seed)
            a,b=st.columns(2)
            strat=a.checkbox("Stratify target",value=cfg.stratify)
            exclude=b.checkbox("Exclude age and gender (recommended)",value=cfg.exclude_age_gender)
            st.subheader("Logistic regression")
            a,b,c=st.columns(3)
            strength=a.select_slider("Regularization C",options=[.001,.01,.1,.5,1.,2.,10.,100.],value=cfg.c)
            iters=b.selectbox("Maximum iterations",[100,250,500,1000,2000],
                index=[100,250,500,1000,2000].index(cfg.max_iter))
            balanced=c.checkbox("Balanced class weights",value=cfg.balanced)
            submitted=st.form_submit_button("Train model",type="primary")
        if submitted:
            new=Config(max_age=int(age),exclude_age_gender=exclude,test_size=ratio,seed=int(seed),
                       stratify=strat,c=strength,balanced=balanced,max_iter=iters)
            try:
                with st.spinner("Training model on the configured split…"):
                    st.session_state.run=train_model(raw,new)
                st.rerun()
            except ValueError as e: st.error(str(e))
    st.subheader("Current trained model")
    metrics([("Train rows",fmt_int(len(run["X_train"])),"Training only"),
        ("Test rows",fmt_int(len(run["X_test"])),"Held-out test data"),
        ("ROC-AUC",f"{m['ROC-AUC']:.3f}","Computed from class 1 probabilities"),
        ("F1",f"{m['F1 (class 1)']:.3f}","At selected threshold")])
    with st.expander("Active configuration",expanded=True):
        st.json(asdict(cfg))
        st.write("Input columns:", ", ".join(run["features"]))
    if run["warnings"]:
        st.warning("Solver convergence warning: "+" ".join(run["warnings"]))
    if not cfg.exclude_age_gender:
        st.warning("Active model includes age and gender; switch to the excluded-feature model before using the scenario or batch research tools.")

elif view == "Evaluation":
    heading("Model evaluation",f"Held-out performance · threshold {threshold:.2f} · {len(run['y_test']):,} test rows")
    metrics([("Accuracy",fmt_pct(m["Accuracy"]),"Overall fraction correctly classified"),
        ("ROC-AUC",f"{m['ROC-AUC']:.3f}","Threshold-independent ranking performance"),
        ("Precision",fmt_pct(m["Precision (class 1)"]),"Among predicted class 1, actual class 1"),
        ("Recall",fmt_pct(m["Recall (class 1)"]),"Among actual class 1, identified class 1"),
        ("F1",f"{m['F1 (class 1)']:.3f}","Harmonic mean of class 1 precision and recall")])
    y,p=run["y_test"],run["probability"]
    t1,t2,t3=st.tabs(["Classification","Ranking & calibration","Threshold analysis"])
    with t1:
        a,b=st.columns([.85,1.15])
        with a.container(border=True):
            st.subheader("Confusion matrix")
            cm=matrix(run,threshold)
            cells=pd.DataFrame([{"Actual":str(i),"Predicted":str(j),"Count":int(cm[i,j])} for i in range(2) for j in range(2)])
            base=alt.Chart(cells).encode(x=alt.X("Predicted:N",title="Predicted class"),y=alt.Y("Actual:N",title="Actual class"))
            chart=base.mark_rect(cornerRadius=5).encode(color=alt.Color("Count:Q",scale=alt.Scale(range=["#ECF3F5",TEAL]),legend=None))
            text=base.mark_text(fontSize=22,fontWeight="bold").encode(text=alt.Text("Count:Q",format=","),
                color=alt.condition(alt.datum.Count>int(cm.max()*.55),alt.value("white"),alt.value(INK)))
            show(chart+text,260)
        with b.container(border=True):
            st.subheader("Classification report")
            report=classification(run,threshold).round(3)
            table(report,hide_index=False)
            st.caption("Support is the number of ground-truth rows in each class.")
            download_csv("Export report",report,"classification_report",index=True)
        st.write(f"**Balanced accuracy:** {m['Balanced accuracy']:.3f} · **Majority-class benchmark:** {run['baseline']['Accuracy']:.3f}")
    with t2:
        a,b=st.columns(2)
        fpr,tpr,_=roc_curve(y,p)
        pre,rec,_=precision_recall_curve(y,p)
        # Sampling very long curves keeps chart payload bounded; endpoints retained.
        idx=np.unique(np.linspace(0,len(fpr)-1,min(len(fpr),3000)).astype(int))
        roc=pd.DataFrame({"False positive rate":fpr[idx],"True positive rate":tpr[idx]})
        idx=np.unique(np.linspace(0,len(rec)-1,min(len(rec),3000)).astype(int))
        pr=pd.DataFrame({"Recall":rec[idx],"Precision":pre[idx]})
        with a.container(border=True):
            st.subheader(f"ROC curve · AUC {m['ROC-AUC']:.3f}")
            show(curve_chart(roc,"False positive rate","True positive rate",baseline=pd.DataFrame(
                {"False positive rate":[0,1],"True positive rate":[0,1]})),280)
        with b.container(border=True):
            st.subheader(f"Precision–recall · AP {m['Average precision']:.3f}")
            show(curve_chart(pr,"Recall","Precision",baseline=pd.DataFrame({"Recall":[0,1],
                "Precision":[float(y.mean())]*2})),280)
        with st.container(border=True):
            st.subheader(f"Calibration · Brier score {m['Brier score']:.3f}")
            fraction,mean=calibration_curve(y,p,n_bins=10,strategy="quantile")
            cal=pd.DataFrame({"Mean predicted probability":mean,"Observed fraction":fraction})
            show(curve_chart(cal,"Mean predicted probability","Observed fraction",baseline=pd.DataFrame(
                {"Mean predicted probability":[0,1],"Observed fraction":[0,1]})),280)
            st.caption("The diagonal is perfect calibration; Brier score is lower-is-better. Scores are not guaranteed to be calibrated outside this dataset.")
    with t3:
        st.subheader("Threshold trade-offs")
        rows=[]
        for t in np.linspace(.01,.99,49):
            s=evaluate(run,float(t))
            rows.append({"Threshold":t,"Precision":s["Precision (class 1)"],"Recall":s["Recall (class 1)"],"F1":s["F1 (class 1)"]})
        sweep=pd.DataFrame(rows)
        long=sweep.melt(id_vars="Threshold",var_name="Metric",value_name="Score")
        c=alt.Chart(long).mark_line(strokeWidth=2.5).encode(x="Threshold:Q",
            y=alt.Y("Score:Q",scale=alt.Scale(domain=[0,1])),color=alt.Color("Metric:N",scale=alt.Scale(range=[TEAL,BLUE,ORANGE])),
            tooltip=["Threshold:Q","Metric:N",alt.Tooltip("Score:Q",format=".3f")])
        rule=alt.Chart(pd.DataFrame({"Threshold":[threshold]})).mark_rule(color=INK,strokeDash=[5,5]).encode(x="Threshold:Q")
        show(c+rule,330)
        st.caption("The sidebar threshold is exploratory. Selecting a threshold on the test set would bias an evaluation; use a separate validation set for production research.")
        download_csv("Download threshold sweep",sweep,"threshold_sweep")

elif view == "Model interpretation":
    heading("Model interpretation","Inspect coefficients and retrospective subgroup metrics.")
    t1,t2=st.tabs(["Feature coefficients","Subgroup diagnostics"])
    with t1:
        coeff=coefficients(run)
        top=coeff.assign(abs_coef=coeff.coefficient.abs()).nlargest(18,"abs_coef").copy()
        top["Direction"]=np.where(top.coefficient>=0,"Toward class 1","Toward class 0")
        st.subheader("Largest absolute logistic coefficients")
        show(alt.Chart(top).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("coefficient:Q",title="Log-odds coefficient"),
            y=alt.Y("term:N",sort=alt.SortField(field="coefficient",order="descending"),title=None),
            color=alt.Color("Direction:N",scale=alt.Scale(domain=["Toward class 0","Toward class 1"],range=[BLUE,TEAL])),
            tooltip=["term:N",alt.Tooltip("coefficient:Q",format=".3f"),alt.Tooltip("odds_ratio:Q",format=".3f")]),460)
        st.caption("Numeric variables are scaled; one-hot category coefficients are relative to the model's parameterization. Coefficients are associations, not causal effects or lending reasons.")
        table(coeff.round(4))
        download_csv("Export coefficients",coeff,"model_coefficients")
    with t2:
        st.warning("Retrospective diagnostic only. Excluding age and gender does not remove proxy effects or establish fairness; small groups can give unstable estimates.")
        group=st.selectbox("Audit attribute",["person_gender","person_age"],format_func=label)
        audit=subgroup_metrics(run,group,threshold)
        settings={col:st.column_config.NumberColumn(format="%.3f") for col in audit.columns if col not in ["Group","n"]}
        table(audit,column_config=settings)
        chart=audit.melt(id_vars=["Group","n"],value_vars=["Observed class 1 rate","Predicted class 1 rate"],
                        var_name="Measure",value_name="Rate")
        show(alt.Chart(chart).mark_bar(cornerRadiusEnd=3).encode(x=alt.X("Rate:Q",axis=alt.Axis(format="%"),scale=alt.Scale(domain=[0,1])),
            y=alt.Y("Group:N",title=None),yOffset="Measure:N",
            color=alt.Color("Measure:N",scale=alt.Scale(range=[BLUE,TEAL])),tooltip=["Group:N","Measure:N","n:Q",alt.Tooltip("Rate:Q",format=".1%")]),280)
        download_csv("Export subgroup metrics",audit,"subgroup_metrics")

elif view == "Scenario lab":
    heading("Scenario lab","Experiment with an anonymous feature vector and examine its encoded model output.")
    st.info("This is a statistical experiment, not a loan approval, rejection, default-risk estimate, or financial recommendation. Use invented or anonymized data only.")
    if not cfg.exclude_age_gender:
        st.warning("Scenario scoring is disabled for the age/gender-inclusive notebook baseline. Retrain with age and gender excluded.")
        st.stop()
    inputs={}
    with st.form("scenario_form",border=True):
        st.subheader("Financial and credit features")
        cols=st.columns(3)
        for i,col in enumerate([c for c in run["features"] if c in NUMERIC and c!="loan_percent_income"]):
            series=run["X_train"][col]
            integer=col in ["credit_score","person_emp_exp","cb_person_cred_hist_length"]
            lo=1 if col in ["person_income", "loan_amnt"] else 0
            default=int(round(series.median())) if integer else float(series.median())
            inputs[col]=cols[i%3].number_input(label(col),min_value=lo if integer else float(lo),
                value=default,step=1 if integer else (100. if col in ["person_income","loan_amnt"] else .1),
                key="scenario_"+col)
        st.caption("Amounts use the same unspecified currency units as the source dataset. Percent income is inferred from loan amount / annual income.")
        st.subheader("Other features")
        cols=st.columns(2)
        for i,col in enumerate([c for c in run["features"] if c in CATEGORICAL]):
            levels=sorted(run["X_train"][col].unique())
            mode=run["X_train"][col].mode().iloc[0]
            inputs[col]=cols[i%2].selectbox(label(col),levels,index=levels.index(mode),key="scenario_"+col)
        override=st.checkbox("Override loan / income ratio (otherwise calculated)")
        ratio=st.number_input("Loan / income ratio override",min_value=0.,value=float(df.loan_percent_income.median()),step=.01)
        submitted=st.form_submit_button("Calculate model output",type="primary")
    inputs["loan_percent_income"]=ratio if override else round(inputs["loan_amnt"]/inputs["person_income"],2)
    if submitted:
        try:
            result, notes=predict(pd.DataFrame([inputs]),run,threshold)
            row=result.iloc[0]
            metrics([("Class 1 probability",fmt_pct(row.probability_class_1),"Model estimate, not actual event risk"),
                ("Class 0 probability",fmt_pct(row.probability_class_0),"Complement"),
                ("Encoded class",str(int(row.predicted_class)),f"Probability ≥ {threshold:.2f} is class 1")])
            st.progress(float(row.probability_class_1),text="Model probability for encoded class 1")
            st.caption(f"Loan / income feature used: {inputs['loan_percent_income']:.2f}")
            for note in notes: st.warning(note)
            download_csv("Export experimental result",pd.concat([pd.DataFrame([inputs]),result],axis=1),"scenario_output")
        except ValueError as e: st.error(str(e))

elif view == "Batch scoring":
    heading("Batch scoring","Upload anonymous experimental feature rows and download class probabilities.")
    st.info("Use synthetic or anonymized feature rows only. Outputs are encoded predictions for research, never credit decisions.")
    if not cfg.exclude_age_gender:
        st.warning("Batch scoring is disabled for the age/gender-inclusive notebook baseline. Retrain with age and gender excluded.")
        st.stop()
    # Use a synthetic template row, not a row copied from the source dataset.
    synthetic={col: float(run["X_train"][col].median()) if col in NUMERIC else run["X_train"][col].mode().iloc[0] for col in run["features"]}
    synthetic["loan_percent_income"]=round(synthetic["loan_amnt"]/synthetic["person_income"],2)
    download_csv("Download example CSV",pd.DataFrame([synthetic]),"batch_template")
    with st.expander("Required input columns"):
        st.code(", ".join(run["features"]),language="text")
        st.caption("Extra columns are ignored by the model and omitted from output. Unseen categories and out-of-range inputs are flagged.")
    upload=st.file_uploader("Upload feature CSV",type=["csv"],help="Maximum 100,000 rows")
    if upload is not None:
        try:
            frame=read_csv_frame(upload,nrows=100001)
            if len(frame)>100000: raise ValueError("Maximum batch size is 100,000 rows.")
            st.caption(f"{len(frame):,} rows uploaded.")
            if st.button("Score batch",type="primary"):
                result,notes=predict(frame,run,threshold)
                metrics([("Rows scored",fmt_int(len(result)),"Input records"),
                    ("Mean class 1 probability",fmt_pct(result.probability_class_1.mean()),"Mean model score"),
                    ("Predicted class 1",fmt_int(result.predicted_class.sum()),"Encoded classification count")])
                for note in notes: st.warning(note)
                out=pd.concat([frame[run["features"]],result],axis=1)
                table(out.head(1000),height=430)
                download_csv("Download batch predictions",out,"batch_predictions")
        except Exception as e: st.error(f"Unable to score CSV: {e}")

else:
    heading("Exports & guide","Download the trained model and evaluation artifacts, or review methodology.")
    a,b=st.columns(2)
    with a.container(border=True):
        st.subheader("Model package")
        st.write("The fitted preprocessing and logistic regression pipeline plus feature schema, threshold, configuration and version.")
        if cfg.exclude_age_gender:
            st.download_button("Download fitted pipeline (.joblib)",export_model(run,threshold),
                file_name="loan_logistic_pipeline.joblib",mime="application/octet-stream",on_click="ignore")
        else:
            st.warning("Pipeline export is disabled for the notebook baseline that includes age and gender.")
        st.caption("Only load joblib files you trust. Use matching scikit-learn versions.")
    with b.container(border=True):
        st.subheader("Evaluation exports")
        download_csv("Download test metrics",pd.DataFrame({"Metric":list(m),"Value":list(m.values())}),"test_metrics")
        download_csv("Download classification report",classification(run,threshold),"full_classification_report",index=True)
        st.download_button("Download training config",json.dumps(asdict(cfg),indent=2).encode(),
            "training_config.json",mime="application/json",on_click="ignore")
    st.subheader("Methodology")
    st.markdown("""
- **Source files:** user-provided CSV and logistic regression notebook; raw inputs are excluded from the release.
- **Cleaning:** remove ages above the configured limit (80 in the notebook).
- **Preprocessing:** categorical columns are one-hot encoded with unknown categories ignored; numerical columns are standardized. Both are fitted on training data only.
- **Model:** L2-regularized logistic regression. In custom mode the data split is stratified by default, and age/gender are excluded.
- **Evaluation:** ROC-AUC is calculated from probabilities, not hard predictions. Classification metrics depend on the selected threshold.
- **Limitations:** no provenance, units, target definition, timestamp, external validation or proof of fairness is supplied. The dataset may include proxies, selection bias, and features measured after the outcome. The app is for learning and research, not loan eligibility, automated underwriting, or real decisions.

**Documentation:** [Streamlit](https://docs.streamlit.io/) · [scikit-learn Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html) · [ROC-AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
""")
