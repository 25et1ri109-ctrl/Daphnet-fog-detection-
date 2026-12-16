from pathlib import Path
import gzip
import io

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------- Page configuration ----------------------------
st.set_page_config(
    page_title="StrideSense | FoG Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "gait_model_bundle.pkl.gz"
WINDOW_SIZE = 128
STEP_SIZE = 64
DAPHNET_COLUMNS = [
    "Time", "Ankle_X", "Ankle_Y", "Ankle_Z",
    "Thigh_X", "Thigh_Y", "Thigh_Z",
    "Trunk_X", "Trunk_Y", "Trunk_Z", "Label",
]
SENSOR_COLUMNS = DAPHNET_COLUMNS[1:10]

# ------------------------------- Visual theme -------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#17233b; --muted:#718096; --line:#e7edf4; --teal:#0e9f9a; --navy:#13233f; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#f5f8fc; }
.block-container { max-width:1400px; padding-top:1.4rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#101d35; }
[data-testid="stSidebar"] * { color:#eaf0f8 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#bdc9d9 !important; }
[data-testid="stSidebar"] hr { border-color:#2b3b57; }
.hero { background:linear-gradient(115deg,#12213c 0%,#173c58 58%,#087f83 100%); padding:30px 34px; border-radius:22px; color:white; margin-bottom:22px; box-shadow:0 12px 32px rgba(17,40,69,.12); }
.hero-kicker { color:#a9e4df; font-size:12px; letter-spacing:2px; font-weight:700; text-transform:uppercase; margin-bottom:9px; }
.hero h1 { font-family:'Manrope',sans-serif; font-size:32px; line-height:1.2; font-weight:800; color:white; margin:0 0 10px 0; }
.hero p { color:#d5e5ef; font-size:15px; margin:0; max-width:760px; }
.hero-chip { display:inline-block; margin-top:18px; margin-right:8px; padding:6px 11px; border:1px solid rgba(255,255,255,.22); border-radius:30px; color:#e7f5f7; font-size:12px; }
.section-title { font-family:'Manrope',sans-serif; color:var(--ink); font-size:21px; font-weight:800; margin:8px 0 3px 0; }
.section-sub { color:var(--muted); font-size:13px; margin-bottom:15px; }
.panel { background:white; border:1px solid var(--line); border-radius:17px; padding:20px 22px; box-shadow:0 4px 16px rgba(23,43,77,.035); }
.metric-card { background:white; border:1px solid var(--line); border-radius:16px; padding:17px 18px; min-height:112px; box-shadow:0 4px 16px rgba(23,43,77,.035); }
.metric-label { color:#718096; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.7px; }
.metric-value { color:#17233b; font-family:'Manrope',sans-serif; font-size:29px; font-weight:800; margin-top:6px; }
.metric-foot { color:#8a97a8; font-size:12px; margin-top:2px; }
div[data-testid="stFileUploader"] { background:#f8fbff; border:1.5px dashed #b9cbdc; border-radius:14px; padding:12px; }
.stButton button, .stDownloadButton button { border-radius:10px; font-weight:700; }
.stTabs [data-baseweb="tab-list"] { gap:8px; background:#eaf0f6; padding:6px; border-radius:12px; }
.stTabs [data-baseweb="tab"] { border-radius:9px; padding:8px 16px; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
.footer { text-align:center; color:#8a97a8; font-size:12px; padding:24px 0 4px; }
.note { color:#718096; font-size:12px; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="hero-kicker">Wearable intelligence · Academic prototype</div>
  <h1>StrideSense — Freezing of Gait Analytics</h1>
  <p>Explore gait-sensor recordings and review machine-learning predictions for Freezing of Gait using the Daphnet dataset.</p>
  <span class="hero-chip">● Daphnet dataset</span>
  <span class="hero-chip">Random Forest</span>
  <span class="hero-chip">9 accelerometer channels</span>
</div>
""", unsafe_allow_html=True)

# ------------------------------- Model loading ------------------------------
@st.cache_resource(show_spinner="Loading the trained detection model…")
def load_model_bundle(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    with gzip.open(path, "rb") as f:
        return joblib.load(f)

bundle = None
model_error = None
try:
    bundle = load_model_bundle(str(MODEL_PATH))
except Exception as exc:
    model_error = str(exc)

model = bundle.get("model") if isinstance(bundle, dict) else None
feature_names = bundle.get("feature_names") if isinstance(bundle, dict) else None

# ------------------------------- Data helpers -------------------------------
def read_recording(uploaded_file):
    uploaded_file.seek(0)
    if uploaded_file.name.lower().endswith(".csv"):
        raw = pd.read_csv(uploaded_file, header=None, comment="#", sep=None, engine="python")
    else:
        raw = pd.read_csv(uploaded_file, header=None, comment="#", sep=r"\s+", engine="python")
    if raw.shape[1] == 11:
        raw.columns = DAPHNET_COLUMNS
    elif raw.shape[1] == 10:
        raw.columns = ["Time"] + SENSOR_COLUMNS
    else:
        raise ValueError(f"Expected 10 or 11 columns; found {raw.shape[1]}.")
    for col in raw.columns:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=SENSOR_COLUMNS).reset_index(drop=True)
    if len(raw) < WINDOW_SIZE:
        raise ValueError(f"Only {len(raw)} usable rows found. At least {WINDOW_SIZE} are required.")
    return raw


def make_features(df, expected_feature_names):
    rows = []
    for start in range(0, len(df) - WINDOW_SIZE + 1, STEP_SIZE):
        window = df.iloc[start:start + WINDOW_SIZE]
        row = {}
        for col in SENSOR_COLUMNS:
            values = window[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(np.mean(values))
            row[f"{col}_std"] = float(np.std(values, ddof=1))
            row[f"{col}_min"] = float(np.min(values))
            row[f"{col}_max"] = float(np.max(values))
        rows.append(row)
    features = pd.DataFrame(rows).reindex(columns=expected_feature_names)
    if features.empty:
        raise ValueError("No complete analysis windows could be created.")
    if features.isna().any().any():
        missing = features.columns[features.isna().any()].tolist()
        raise ValueError(f"Feature mismatch with model. Missing features: {missing}")
    return features


def class_label(value):
    # Current project mapping: class 2 = FoG; all other classes = Normal.
    return "FoG" if int(value) == 2 else "Normal"


def metric_card(label, value, foot=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>',
        unsafe_allow_html=True,
    )

# --------------------------------- Sidebar -----------------------------------
with st.sidebar:
    st.markdown("## 🧠 StrideSense")
    st.caption("FoG detection workspace")
    st.divider()
    st.markdown("**PROJECT CONFIGURATION**")
    st.write("Dataset  ·  Daphnet FoG")
    st.write("Model  ·  Random Forest")
    st.write("Sensors  ·  Ankle / Thigh / Trunk")
    st.write("Channels  ·  9 axes")
    st.write("Window  ·  128 samples")
    st.write("Step  ·  64 samples")
    st.divider()
    if model is not None:
        st.success("Trained model loaded")
    elif model_error:
        st.error("Model could not be loaded")
    else:
        st.warning("Model file not found")
    st.markdown("---")
    st.caption("Academic prototype only. Not intended for medical diagnosis or treatment decisions.")

# --------------------------------- Dashboard ---------------------------------
tab_overview, tab_analysis, tab_about = st.tabs(["⌂  Overview", "▥  Analyse recording", "ⓘ  About project"])

with tab_overview:
    st.markdown('<div class="section-title">Project overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">A quick view of the analysis pipeline and model readiness.</div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    with a: metric_card("Sensor locations", "03", "Ankle · Thigh · Trunk")
    with b: metric_card("Input channels", "09", "3 axes per sensor")
    with c: metric_card("Window length", "2 sec", "128 samples")
    with d: metric_card("Window overlap", "50%", "64-sample step")
    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="panel"><div class="section-title">How the system works</div><div class="section-sub">From raw wearable signals to window-level predictions.</div>', unsafe_allow_html=True)
        steps = [
            ("01", "Upload recording", "Provide a Daphnet TXT or CSV sensor recording."),
            ("02", "Prepare signal windows", "The recording is split into 128-sample windows with a 64-sample step."),
            ("03", "Extract features", "Mean, standard deviation, minimum and maximum are calculated for each sensor axis."),
            ("04", "Predict gait state", "The trained Random Forest model classifies each window."),
        ]
        for num, title, desc in steps:
            st.markdown(f"**{num}  {title}**  \n<span class='note'>{desc}</span>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><div class="section-title">Model status</div><div class="section-sub">Runtime availability on this deployment.</div>', unsafe_allow_html=True)
        if model is not None:
            st.success("Model bundle loaded successfully.")
            st.write(f"Feature count: **{len(feature_names)}**" if feature_names is not None else "Feature list unavailable.")
        elif model_error:
            st.error("The model file exists but could not be opened.")
            st.caption(model_error)
        else:
            st.warning("The model file is not present yet.")
            st.write("Upload `gait_model_bundle.pkl.gz` beside `app.py` in the GitHub repository.")
        st.markdown('</div>', unsafe_allow_html=True)

with tab_analysis:
    st.markdown('<div class="section-title">Recording analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Upload a wearable-sensor recording to generate window-by-window predictions.</div>', unsafe_allow_html=True)
    if model is None:
        if model_error:
            st.error("The model could not be loaded. Check that the uploaded file is the compressed original model and that the filename is exactly `gait_model_bundle.pkl.gz`.")
        else:
            st.info("The dashboard is ready. To enable predictions, add `gait_model_bundle.pkl.gz` to the same GitHub folder as `app.py`.")
    uploaded_file = st.file_uploader("Choose a Daphnet recording", type=["txt", "csv"], help="Expected: time + 9 sensor axes, optionally followed by the ground-truth label.", disabled=(model is None))

    if uploaded_file is not None and model is not None:
        try:
            with st.spinner("Reading sensor data and running predictions…"):
                recording = read_recording(uploaded_file)
                X_features = make_features(recording, feature_names)
                predictions = model.predict(X_features)
                results = pd.DataFrame({
                    "Window": np.arange(1, len(predictions) + 1),
                    "Start sample": np.arange(len(predictions)) * STEP_SIZE,
                    "Prediction": [class_label(x) for x in predictions],
                    "Model class": predictions,
                })
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(X_features)
                    classes = list(model.classes_)
                    if 2 in classes:
                        results["FoG probability (%)"] = probabilities[:, classes.index(2)] * 100

            fog_count = int((results["Prediction"] == "FoG").sum())
            normal_count = int((results["Prediction"] == "Normal").sum())
            total = len(results)
            fog_pct = fog_count / total * 100 if total else 0
            st.success(f"Analysis complete · {total} windows evaluated")
            m1, m2, m3 = st.columns(3)
            with m1: metric_card("Total windows", f"{total}", "Windows evaluated")
            with m2: metric_card("FoG windows", f"{fog_count}", f"{fog_pct:.1f}% of all windows")
            with m3: metric_card("Normal windows", f"{normal_count}", "Predicted normal gait")

            st.write("")
            chart_left, chart_right = st.columns([1, 1.25])
            with chart_left:
                st.markdown('<div class="section-title">Prediction distribution</div>', unsafe_allow_html=True)
                chart_data = pd.DataFrame({"Class": ["Normal", "FoG"], "Windows": [normal_count, fog_count]})
                fig = px.pie(chart_data, names="Class", values="Windows", hole=0.68,
                             color="Class", color_discrete_map={"Normal":"#0e9f9a", "FoG":"#ef8b61"})
                fig.update_layout(margin=dict(t=10,b=10,l=10,r=10), legend_title_text="", height=320,
                                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                fig.add_annotation(text=f"{total}<br><span style='font-size:12px'>windows</span>",
                                   x=0.5,y=0.5,showarrow=False,font=dict(size=24,color="#17233b"))
                st.plotly_chart(fig, use_container_width=True)
            with chart_right:
                st.markdown('<div class="section-title">Prediction timeline</div>', unsafe_allow_html=True)
                timeline = results.copy()
                timeline["FoG flag"] = (timeline["Prediction"] == "FoG").astype(int)
                fig2 = px.scatter(timeline, x="Window", y="FoG flag", color="Prediction",
                                  color_discrete_map={"Normal":"#0e9f9a", "FoG":"#ef8b61"})
                fig2.update_yaxes(tickvals=[0,1], ticktext=["Normal","FoG"], title="Predicted class")
                fig2.update_layout(height=320, margin=dict(t=10,b=10,l=10,r=10),
                                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   legend_title_text="")
                st.plotly_chart(fig2, use_container_width=True)

            if "FoG probability (%)" in results.columns:
                st.markdown('<div class="section-title">FoG probability trend</div>', unsafe_allow_html=True)
                prob_fig = px.area(results, x="Window", y="FoG probability (%)")
                prob_fig.update_traces(line_color="#0e9f9a", fillcolor="rgba(14,159,154,.15)")
                prob_fig.update_yaxes(range=[0,100])
                prob_fig.update_layout(height=280, margin=dict(t=15,b=10,l=10,r=10),
                                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(prob_fig, use_container_width=True)

            st.markdown('<div class="section-title">Window-level results</div>', unsafe_allow_html=True)
            st.dataframe(results, use_container_width=True, hide_index=True)
            st.download_button("⬇  Download results as CSV", data=results.to_csv(index=False).encode("utf-8"),
                               file_name="stridesense_fog_results.csv", mime="text/csv", type="primary")
            st.caption("Each window contains 128 samples. Consecutive windows start 64 samples apart. Predictions are experimental model outputs, not clinical conclusions.")
        except Exception as exc:
            st.error(f"Could not analyse this recording: {exc}")
            st.caption("Check that the file is a Daphnet recording with 10 or 11 numeric columns and that its feature format matches the model training pipeline.")

with tab_about:
    st.markdown('<div class="section-title">About the project</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Development of a wearable-sensor machine-learning prototype for Freezing of Gait analysis.</div>', unsafe_allow_html=True)
    x, y = st.columns(2)
    with x:
        st.markdown('<div class="panel"><div class="section-title">Objective</div><p class="note">To demonstrate how accelerometer signals collected from the ankle, thigh and trunk can be processed into features and analysed by a trained machine-learning classifier.</p><div class="section-title">Technology stack</div><p class="note">Python · Streamlit · Pandas · NumPy · Plotly · Joblib · Random Forest</p></div>', unsafe_allow_html=True)
    with y:
        st.markdown('<div class="panel"><div class="section-title">Processing configuration</div><p class="note">Sampling frequency: 64 Hz<br>Window length: 128 samples (2 seconds)<br>Step size: 64 samples (1 second)<br>Feature extraction: mean, standard deviation, minimum and maximum across 9 channels (36 features).</p></div>', unsafe_allow_html=True)
    st.warning("This is an academic demonstration that analyses uploaded recordings. It does not provide live monitoring, diagnosis, or treatment recommendations.")

st.markdown('<div class="footer">STRIDESENSE · DAPHNET FREEZING OF GAIT ANALYTICS · ACADEMIC PROJECT</div>', unsafe_allow_html=True)
