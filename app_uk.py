import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
from pathlib import Path
from html import escape
st.set_page_config(page_title="TrafficGuard | Great Britain", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;800&display=swap');

html, body, .stApp, p, label { font-family: 'Exo 2', sans-serif; }

.stApp { background: #030712; color: #e2e8f0; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0f1e 0%, #050a17 100%);
    border-right: 1px solid #1e3a5f;
}

.metric-card {
    background: linear-gradient(135deg, #0d1b2a 0%, #0a1628 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 22px 24px;
    position: relative;
    overflow: hidden;
    transform-style: preserve-3d;
    perspective: 1000px;
    transition: transform 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275), box-shadow 0.4s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: -10px 15px 30px rgba(56, 189, 248, 0.12);
}

@keyframes glow {
    0% { box-shadow: 0 0 5px #f97316; }
    50% { box-shadow: 0 0 20px #ef4444, 0 0 30px #f97316; }
    100% { box-shadow: 0 0 5px #f97316; }
}
.glow-effect {
    animation: glow 3s infinite alternate;
    border-radius: 12px;
}

@keyframes float {
    0% { transform: translateY(0px); }
    50% { transform: translateY(-10px); }
    100% { transform: translateY(0px); }
}
.float-effect {
    animation: float 4s ease-in-out infinite;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 2px;
    background: linear-gradient(90deg, #38bdf8, #2563eb);
}
.metric-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.15em;
    color: #a8bdd2;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.metric-value {
    font-family: 'Rajdhani', sans-serif;
    font-size: 36px;
    font-weight: 700;
    color: #38bdf8;
    line-height: 1;
}
.metric-sub {
    font-size: 11px;
    color: #9fb4ca;
    margin-top: 6px;
    font-family: 'Share Tech Mono', monospace;
}
.section-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    border-left: 3px solid #38bdf8;
    padding-left: 14px;
    margin: 24px 0 14px 0;
}
.pred-badge {
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    margin: 16px 0;
}
.pred-badge-1 { background: linear-gradient(135deg,#14532d,#166534); border: 1px solid #22c55e; color: #86efac; }
.pred-badge-2 { background: linear-gradient(135deg,#713f12,#78350f); border: 1px solid #f59e0b; color: #fde68a; }
.pred-badge-3 { background: linear-gradient(135deg,#7c2d12,#9a3412); border: 1px solid #f97316; color: #fdba74; }
.pred-badge-4 { background: linear-gradient(135deg,#450a0a,#7f1d1d); border: 1px solid #ef4444; color: #fca5a5; }
.sev-label { font-family:'Share Tech Mono',monospace; font-size:11px; letter-spacing:0.2em; opacity:0.8; margin-bottom:6px; }
.sev-num   { font-family:'Rajdhani',sans-serif; font-size:64px; font-weight:700; line-height:1; }
.sev-desc  { font-family:'Exo 2',sans-serif; font-size:16px; font-weight:600; margin-top:8px; }

.stButton > button {
    background: linear-gradient(135deg,#0369a1,#1d4ed8) !important;
    color: white !important;
    border: none !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    border-radius: 8px !important;
    padding: 12px 28px !important;
    width: 100% !important;
    text-transform: uppercase !important;
}
h1,h2,h3 { font-family:'Rajdhani',sans-serif !important; }
.stTabs [data-baseweb="tab"] {
    font-family:'Rajdhani',sans-serif !important;
    font-size:15px !important;
    font-weight:600 !important;
    color:#64748b !important;
}
.stTabs [aria-selected="true"] { color:#38bdf8 !important; }

[data-testid="stHeader"] { background: #030712 !important; }
[data-testid="stAppViewContainer"] { background: #030712; }
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] span, [data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] h4 { color: #e2e8f0 !important; }
[data-testid="stSidebar"] { width: 260px; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 100%; padding: 2.5rem 2rem 2rem; }
.metric-card { min-height: 116px; }
.metric-value { overflow-wrap: anywhere; }
.stTabs [data-baseweb="tab"] { color: #a8bdd2 !important; }
.stTabs [aria-selected="true"] { color: #38bdf8 !important; }

</style>
""", unsafe_allow_html=True)


CODES = {'day_of_week': {1: 'Sunday', 2: 'Monday', 3: 'Tuesday', 4: 'Wednesday', 5: 'Thursday', 6: 'Friday', 7: 'Saturday'}, 'speed_limit': {99: 'unknown (self reported)'}, 'road_type': {1: 'Roundabout', 2: 'One way street', 3: 'Dual carriageway', 6: 'Single carriageway', 7: 'Slip road', 9: 'Unknown', 12: 'One way street/Slip road'}, 'weather_conditions': {1: 'Fine no high winds', 2: 'Raining no high winds', 3: 'Snowing no high winds', 4: 'Fine + high winds', 5: 'Raining + high winds', 6: 'Snowing + high winds', 7: 'Fog or mist', 8: 'Other', 9: 'Unknown'}, 'light_conditions': {1: 'Daylight', 4: 'Darkness - lights lit', 5: 'Darkness - lights unlit', 6: 'Darkness - no lighting', 7: 'Darkness - lighting unknown'}, 'road_surface_conditions': {1: 'Dry', 2: 'Wet or damp', 3: 'Snow', 4: 'Frost or ice', 5: 'Flood over 3cm. deep', 6: 'Oil or diesel', 7: 'Mud', 9: 'unknown (self reported)'}, 'urban_or_rural_area': {1: 'Urban', 2: 'Rural', 3: 'Unallocated'}, 'junction_detail': {0: 'Not at junction or within 20 metres', 13: 'T or staggered junction', 16: 'Crossroads', 17: 'Junction with more than four arms (not roundabout)', 18: 'Using private drive or entrance', 19: 'Other junction', 99: 'unknown (self reported)'}}

BASE = Path(__file__).resolve().parent
LABELS = {1: "Fatal", 2: "Serious", 3: "Slight"}
COLORS = {"Fatal":"#ef4444", "Serious":"#f59e0b", "Slight":"#22c55e"}
@st.cache_data
def load_data():
    return pd.read_csv(BASE / "data/uk_accidents_cleaned.csv", low_memory=False)
@st.cache_resource
def load_model():
    return joblib.load(BASE / "models/uk_best_model.pkl")
try:
    df = load_data()
    model = load_model()
    meta = json.loads((BASE / "models/uk_best_model_meta.json").read_text())
except Exception as e:
    st.error(f"Unable to load UK files: {e}")
    st.stop()
features = meta["features"]
if list(getattr(model, "feature_names_in_", features)) != features:
    st.error("Model and metadata feature lists do not match.")
    st.stop()
def metric(label, value, sub=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{escape(label)}</div><div class="metric-value">{escape(str(value))}</div><div class="metric-sub">{escape(sub)}</div></div>', unsafe_allow_html=True)
def section(label):
    st.markdown(f'<div class="section-title">{escape(label)}</div>', unsafe_allow_html=True)
def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#030712", plot_bgcolor="#030712", font_color="#e2e8f0", margin=dict(l=15,r=15,t=25,b=15))
    st.plotly_chart(fig, width="stretch")
def decoded(frame, field):
    return frame[field].map(CODES.get(field, {})).fillna(frame[field].astype(str)).replace("nan", "Unknown")
with st.sidebar:
    st.markdown("<h1 style='color:#38bdf8'>TrafficGuard</h1>", unsafe_allow_html=True)
    st.caption("GREAT BRITAIN · TRANSPORT ANALYTICS")
    page = st.radio("Navigation", ["🏠 Dashboard", "🧪 Data Cleaning Lab", "🔮 Predict Severity", "📊 Model Analytics", "📁 Data Explorer"])
    st.divider()
    st.caption(f"{meta['model_name']} · {meta['n_estimators']} trees · {len(features)} features")
    st.caption("DfT STATS19 · 2025")
st.title(page.split(" ",1)[1] if "Dashboard" not in page else "Road Collision Severity Prediction")
st.caption("Great Britain · 2025 police-reported personal injury collisions · Research demonstration, not a safety decision tool.")
if "Dashboard" in page:
    cols = st.columns(4)
    for col, (label,value,sub) in zip(cols, [("Model accuracy",f"{meta['accuracy']:.2%}","Held-out test set"),("Total records",f"{len(df):,}","Cleaned dataset"),("Balanced accuracy",f"{meta['balanced_accuracy']:.2%}","Held-out test set"),("Macro F1",f"{meta['macro_f1']:.4f}","Held-out test set")]):
        with col: metric(label,value,sub)
    a,b=st.columns(2)
    with a:
        section("Severity distribution")
        counts=df.severity_label.value_counts().rename_axis("Severity").reset_index(name="Count")
        chart(px.bar(counts,x="Severity",y="Count",color="Severity",color_discrete_map=COLORS))
    with b:
        section("Collisions by hour of day")
        chart(px.line(df.groupby("hour").size().reset_index(name="Count"),x="hour",y="Count",markers=True))
    section("Monthly trend by severity")
    chart(px.line(df.groupby(["month","severity_label"]).size().reset_index(name="Count"),x="month",y="Count",color="severity_label",color_discrete_map=COLORS,markers=True))
    a,b=st.columns(2)
    for col,field in [(a,"weather_conditions"),(b,"road_type")]:
        with col:
            section(field.replace("_"," "))
            counts=decoded(df,field).value_counts().rename_axis("Category").reset_index(name="Count")
            chart(px.bar(counts,x="Count",y="Category",orientation="h"))
elif "Cleaning Lab" in page:
    section("Data quality and preprocessing")
    raw_path=BASE / "data/uk_collisions_2025.csv"
    raw=pd.read_csv(raw_path,low_memory=False) if raw_path.exists() else df.copy()
    st.caption("Original source data" if raw_path.exists() else "Cleaned data only: raw file unavailable")
    a,b,c=st.columns(3)
    a.metric("Rows",f"{len(raw):,}"); b.metric("Duplicate collision IDs",int(raw.collision_index.duplicated().sum())); c.metric("Cleaned rows",f"{len(df):,}")
    st.dataframe(raw.head(100),width="stretch")
    quality=pd.DataFrame({"Missing":raw[features].isna().sum() if set(features).issubset(raw.columns) else df[features].isna().sum(),"Unknown (-1)":(df[features]==-1).sum()})
    st.caption("Missing values in model features (cleaned dataset when engineered fields are absent from raw data).")
    st.dataframe(quality,width="stretch")
    st.write("Production preprocessing: remove duplicate collision IDs, retain valid severity codes, parse dates and hours, replace -1 with missing, derive time features. Model pipeline imputes missing inputs using training-set modes.")
    st.download_button("Download cleaned dataset",df.to_csv(index=False),"uk_accidents_cleaned.csv","text/csv")
elif "Predict" in page:
    section("Collision severity estimator")
    st.info("Estimates severity conditional on a collision occurring; does not estimate the probability of a collision.")
    with st.form("predict"):
        a,b,c=st.columns(3); values={}
        for i,field in enumerate(features):
            if field in ("is_weekend","is_rush_hour","is_night"): continue
            with [a,b,c][i%3]:
                if field in ("hour","month"):
                    values[field]=st.slider(field.title(),0 if field=="hour" else 1,23 if field=="hour" else 12,12 if field=="hour" else 1)
                else:
                    options=sorted(int(v) for v in df[field].dropna().unique() if v>=0)
                    values[field]=st.selectbox(field.replace("_"," ").title(),options,format_func=lambda v,f=field:CODES.get(f,{}).get(v,str(v)))
        submit=st.form_submit_button("Predict severity")
    if submit:
        h=values["hour"]; values.update(is_weekend=int(values["day_of_week"] in [1,7]),is_rush_hour=int(7<=h<=9 or 16<=h<=18),is_night=int(h<6 or h>=22))
        X=pd.DataFrame([values],columns=features)
        pred=int(model.predict(X)[0]); probs=model.predict_proba(X)[0]
        st.subheader(f"Estimated severity: {LABELS[pred]}")
        st.caption("Model scores are not calibrated real-world probabilities.")
        scores=pd.DataFrame({"Severity":[LABELS[int(v)] for v in model.classes_],"Score":probs})
        chart(px.bar(scores,x="Severity",y="Score",color="Severity",color_discrete_map=COLORS,range_y=[0,1]))
elif "Analytics" in page:
    a,b,c=st.columns(3)
    for col,label,key in [(a,"Accuracy","accuracy"),(b,"Balanced accuracy","balanced_accuracy"),(c,"Macro F1","macro_f1")]:
        with col: metric(label,f"{meta[key]:.4f}" if key == "macro_f1" else f"{meta[key]:.2%}","Held-out test set")
    st.write(f"Training: {meta['train_size']:,} · Testing: {meta['test_size']:,}")
    baseline=df.collision_severity.value_counts(normalize=True).max()
    st.warning(f"Overall dataset majority-class baseline: {baseline:.1%}. Accuracy alone is misleading for imbalanced classes.")
    section("Model comparison")
    comparison = pd.DataFrame(meta["model_comparison"]).sort_values("macro_f1", ascending=False)
    st.caption("Model-selection results as recorded by the training script. These differ from the saved model’s final evaluation above; the comparison protocol has not been independently verified.")
    comparison_long = comparison.melt(id_vars="model", value_vars=["accuracy", "balanced_accuracy", "macro_f1"], var_name="Metric", value_name="Score")
    comparison_long["Metric"] = comparison_long["Metric"].map({"accuracy":"Accuracy", "balanced_accuracy":"Balanced accuracy", "macro_f1":"Macro F1"})
    fig = px.bar(comparison_long, x="model", y="Score", color="Metric", barmode="group", range_y=[0,1], labels={"model":"Model"})
    chart(fig)
    st.dataframe(comparison.style.format({"accuracy":"{:.2%}", "balanced_accuracy":"{:.2%}", "macro_f1":"{:.4f}"}), width="stretch", hide_index=True)
    st.info(f"Selected model: {meta['model_name']}. Selection prioritises Macro F1 rather than overall accuracy. Logistic Regression has the highest balanced accuracy in the comparison.")
    section("Confusion matrix")
    cm=np.array(meta["confusion_matrix"]); names=meta["classes"]
    chart(px.imshow(cm,x=names,y=names,text_auto="d",labels=dict(x="Predicted",y="Actual",color="Count"),color_continuous_scale="Blues"))
    section("Per-class performance")
    tp=np.diag(cm); precision=np.divide(tp,cm.sum(axis=0),out=np.zeros(3),where=cm.sum(axis=0)!=0); recall=np.divide(tp,cm.sum(axis=1),out=np.zeros(3),where=cm.sum(axis=1)!=0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros_like(precision), where=(precision+recall)!=0)
    st.dataframe(pd.DataFrame({"Severity":names,"Precision":precision,"Recall":recall,"F1":f1,"Support":cm.sum(axis=1)}).style.format({"Precision":"{:.2%}","Recall":"{:.2%}","F1":"{:.4f}"}),width="stretch",hide_index=True)
    section("Class imbalance and limitations")
    st.write(f"The majority class accounts for {baseline:.2%} of cleaned records. The final model identifies {recall[0]:.1%} of fatal and {recall[1]:.1%} of serious collisions in its test set. These results indicate substantial limitations in identifying severe collisions.")
    st.write("This model estimates severity only among police-reported injury collisions. It cannot estimate collision occurrence, establish causal relationships, or support operational safety decisions. Scores are not calibrated probabilities.")
    section("Feature importance")
    imp=pd.Series(meta["feature_importances"]).sort_values().rename_axis("Feature").reset_index(name="Importance")
    imp["Feature"] = imp["Feature"].str.replace("_", " ").str.title()
    fig = px.bar(imp,x="Importance",y="Feature",orientation="h",color_discrete_sequence=["#38bdf8"])
    fig.update_xaxes(tickformat=".0%")
    chart(fig)
    st.caption("Random split evaluation; no temporal or external validation. Feature importance is not causal evidence.")
else:
    section("Explore reported collisions")
    a,b=st.columns(2)
    selected=a.multiselect("Severity",list(LABELS.values()),default=list(LABELS.values()))
    months=b.multiselect("Month",list(range(1,13)),default=list(range(1,13)))
    filtered=df[df.severity_label.isin(selected)&df.month.isin(months)]
    st.metric("Matching records",f"{len(filtered):,}")
    st.dataframe(filtered.head(1000),width="stretch")
    st.caption("Showing first 1,000 matching records; download includes all matches.")
    st.download_button("Download filtered data",filtered.to_csv(index=False),"filtered_collisions.csv","text/csv")
    coords=filtered.dropna(subset=["latitude","longitude"])
    if len(coords):
        st.map(coords.sample(min(5000,len(coords)),random_state=42),latitude="latitude",longitude="longitude")
        st.caption("Map shows up to 5,000 sampled collisions with coordinates.")
st.caption("Source: Department for Transport, Road Safety Open Data 2025 · STATS19 · Open Government Licence v3.0")
