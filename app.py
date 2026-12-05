# Streamlit app — Airline Passenger Satisfaction (3-page design)

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.preprocessing import (
    CAT_COLS,
    FLAG_MAP,
    RATING_COLS,
    prepare,
    prepare_inference_frame,
)

DATA_DIR      = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "models"
MODEL_PATH    = ARTIFACTS_DIR / "rf_tuned_pipeline.joblib"
METRICS_PATH  = ARTIFACTS_DIR / "model_metrics.json"

NAVY  = "#0F4C81"
TEAL  = "#0D9488"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#475569"

MODEL_COLORS = {
    "Logistic Regression":   "#64748B",
    "Decision Tree":         "#F59E0B",
    "Decision Tree (Tuned)": "#EA580C",
    "Random Forest":         "#0284C7",
    "Random Forest (Tuned)": "#0F4C81",
}

CLUSTER_FEATURES = [
    "Age", "Flight Distance", "Arrival Delay in Minutes",
    "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink",
    "Online boarding", "Seat comfort", "Inflight entertainment",
    "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Inflight service", "Cleanliness",
]

PRESET_PROFILES = {
    "Business Frequent Flyer": {
        "Gender": "Female", "Customer Type": "Loyal Customer", "Age": 42,
        "Type of Travel": "Business travel", "Class": "Business",
        "Flight Distance": 2150, "Arrival Delay in Minutes": 0,
        "Inflight wifi service": 4, "Departure/Arrival time convenient": 4,
        "Ease of Online booking": 4, "Gate location": 4, "Food and drink": 4,
        "Online boarding": 5, "Seat comfort": 5, "Inflight entertainment": 5,
        "On-board service": 4, "Leg room service": 5, "Baggage handling": 4,
        "Checkin service": 4, "Inflight service": 5, "Cleanliness": 5,
    },
    "Delayed Economy Leisure": {
        "Gender": "Male", "Customer Type": "disloyal Customer", "Age": 29,
        "Type of Travel": "Personal Travel", "Class": "Eco",
        "Flight Distance": 620, "Arrival Delay in Minutes": 65,
        "Inflight wifi service": 2, "Departure/Arrival time convenient": 2,
        "Ease of Online booking": 2, "Gate location": 3, "Food and drink": 2,
        "Online boarding": 2, "Seat comfort": 2, "Inflight entertainment": 2,
        "On-board service": 3, "Leg room service": 2, "Baggage handling": 3,
        "Checkin service": 2, "Inflight service": 3, "Cleanliness": 2,
    },
    "Borderline Eco Plus": {
        "Gender": "Female", "Customer Type": "Loyal Customer", "Age": 37,
        "Type of Travel": "Business travel", "Class": "Eco Plus",
        "Flight Distance": 1100, "Arrival Delay in Minutes": 12,
        "Inflight wifi service": 3, "Departure/Arrival time convenient": 3,
        "Ease of Online booking": 3, "Gate location": 3, "Food and drink": 3,
        "Online boarding": 4, "Seat comfort": 3, "Inflight entertainment": 4,
        "On-board service": 4, "Leg room service": 3, "Baggage handling": 4,
        "Checkin service": 3, "Inflight service": 4, "Cleanliness": 4,
    },
}

# ─────────────────────────── global chart theme ───────────────────────────────

plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "axes.facecolor":     "#FAFBFC",
    "figure.facecolor":   "#FAFBFC",
    "grid.color":         "#E2E8F0",
    "grid.linewidth":     0.7,
    "text.color":         "#0F172A",
    "axes.labelcolor":    "#334155",
    "xtick.color":        "#475569",
    "ytick.color":        "#475569",
})

# ─────────────────────────── page config & CSS ────────────────────────────────

st.set_page_config(
    page_title="Airline Passenger Satisfaction",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* ── layout ── */
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .stApp { background: #F7F9FC; }

    /* ── sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(175deg, #0F4C81 0%, #083460 100%);
    }
    [data-testid="stSidebar"] * { color: #F1F5F9 !important; }
    [data-testid="stSidebar"] code {
        background: rgba(255,255,255,0.14) !important;
        color: #fff !important; border-radius: 5px; padding: 0.1rem 0.4rem;
    }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.14); }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        font-size: 0.95rem !important; font-weight: 500 !important;
        padding: 0.35rem 0 !important;
    }

    /* ── page hero banner ── */
    .page-hero {
        background: linear-gradient(135deg, #0F4C81 0%, #1565C0 55%, #0D9488 100%);
        border-radius: 14px;
        padding: 1.7rem 2rem 1.5rem;
        margin-bottom: 1.4rem;
        position: relative; overflow: hidden;
    }
    .page-hero::before {
        content: '';
        position: absolute; top: -40px; right: -40px;
        width: 180px; height: 180px;
        background: rgba(255,255,255,0.06); border-radius: 50%;
    }
    .page-hero::after {
        content: '';
        position: absolute; bottom: -20px; right: 60px;
        width: 100px; height: 100px;
        background: rgba(255,255,255,0.04); border-radius: 50%;
    }
    .page-hero h1 {
        color: #fff !important; margin: 0 0 0.3rem;
        font-size: 1.75rem; font-weight: 800;
    }
    .page-hero p { color: rgba(255,255,255,0.78); margin: 0; font-size: 0.93rem; }

    /* ── KPI metric cards ── */
    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.9rem 1rem !important;
        box-shadow: 0 1px 4px rgba(15,76,129,0.06);
    }
    [data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
        font-weight: 800 !important;
        color: #0F4C81 !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.72rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.07em !important;
        color: #64748B !important;
        font-weight: 600 !important;
    }

    /* ── section heading ── */
    .sec-head {
        display: flex; align-items: center; gap: 0.65rem;
        margin: 1.6rem 0 0.75rem;
    }
    .sec-head .bar {
        width: 4px; height: 1.3rem;
        background: linear-gradient(180deg, #0D9488, #0F4C81);
        border-radius: 3px; flex-shrink: 0;
    }
    .sec-head h3 { margin: 0; font-size: 1.08rem; font-weight: 700; color: #0F172A; }

    /* ── section badge ── */
    .section-label {
        display: inline-block;
        background: #EFF6FF; color: #1D4ED8;
        font-size: 0.72rem; font-weight: 600;
        padding: 0.14rem 0.6rem; border-radius: 20px;
        margin-bottom: 0.4rem; text-transform: uppercase; letter-spacing: 0.06em;
    }

    /* ── verdict card ── */
    .verdict-card {
        padding: 1.4rem 1.6rem;
        border-radius: 12px;
        border: 1px solid rgba(15,23,42,0.07);
        margin-bottom: 1rem;
    }
    .verdict-satisfied {
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDFA 100%);
        border-left: 5px solid #0D9488;
    }
    .verdict-dissatisfied {
        background: linear-gradient(135deg, #FEF2F2 0%, #FFF7ED 100%);
        border-left: 5px solid #DC2626;
    }
    .verdict-title { font-size: 1.3rem; font-weight: 700; margin: 0 0 0.25rem; color: #0F172A; }
    .verdict-sub   { font-size: 0.9rem; color: #334155; margin: 0; }

    /* ── form expanders ── */
    [data-testid="stExpander"] {
        border: 1px solid #E2E8F0 !important;
        border-radius: 10px !important;
        background: #fff !important;
        margin-bottom: 0.6rem !important;
        box-shadow: 0 1px 3px rgba(15,76,129,0.05);
    }
    [data-testid="stExpander"] summary {
        background: #F8FAFC !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
    }

    /* ── preset buttons ── */
    [data-testid="stButton"] > button {
        background: #fff !important;
        border: 1.5px solid #CBD5E1 !important;
        color: #334155 !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        font-size: 0.84rem !important;
        transition: all 0.15s !important;
    }
    [data-testid="stButton"] > button:hover {
        border-color: #0F4C81 !important;
        color: #0F4C81 !important;
        background: #EFF6FF !important;
        box-shadow: 0 2px 6px rgba(15,76,129,0.12) !important;
    }

    /* ── tabs ── */
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.3rem; border-bottom: 2px solid #E2E8F0;
    }
    [data-testid="stTabs"] [role="tab"] {
        border-radius: 8px 8px 0 0 !important;
        font-weight: 500 !important; font-size: 0.88rem !important;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background: #EFF6FF !important; color: #0F4C81 !important;
        border-bottom: 2px solid #0F4C81 !important;
    }

    /* ── dataframe ── */
    [data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────── UI helpers ───────────────────────────────────────

def _hero(title: str, caption: str) -> None:
    st.markdown(
        f'<div class="page-hero"><h1>{title}</h1><p>{caption}</p></div>',
        unsafe_allow_html=True,
    )


def _sec_head(text: str) -> None:
    st.markdown(
        f'<div class="sec-head"><div class="bar"></div><h3>{text}</h3></div>',
        unsafe_allow_html=True,
    )


def _prob_gauge(prob: float, is_satisfied: bool) -> None:
    pct    = int(round(prob * 100))
    color  = TEAL if is_satisfied else CORAL
    label  = "Satisfied" if is_satisfied else "Dissatisfied"
    track  = "#DCF5F2" if is_satisfied else "#FEE2E2"
    st.markdown(
        f"""
        <div style="display:flex;justify-content:center;align-items:center;
                    padding:0.8rem 0 1.1rem;gap:1.4rem;">
            <div style="
                width:148px;height:148px;border-radius:50%;
                background:conic-gradient({color} {pct}%,{track} 0);
                display:flex;align-items:center;justify-content:center;
                box-shadow:0 6px 20px rgba(15,76,129,0.14);">
                <div style="
                    width:112px;height:112px;background:#fff;border-radius:50%;
                    display:flex;flex-direction:column;align-items:center;
                    justify-content:center;box-shadow:inset 0 2px 6px rgba(0,0,0,0.05);">
                    <span style="font-size:2.1rem;font-weight:800;
                                 color:#0F172A;line-height:1;">{pct}%</span>
                    <span style="font-size:0.65rem;color:#64748B;
                                 text-transform:uppercase;letter-spacing:0.08em;
                                 margin-top:3px;">{label}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────── cached loaders ───────────────────────────────────

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if MODEL_PATH.exists():
        try:
            pipe = joblib.load(MODEL_PATH)
            sample = prepare_inference_frame(
                pd.DataFrame([PRESET_PROFILES["Business Frequent Flyer"]])
            )
            pipe.predict_proba(sample)
            return pipe, "artifact"
        except Exception:
            pass
    from train_model import train_rf_only
    return train_rf_only(save_path=None, n_jobs=-1), "trained_live"


@st.cache_data(show_spinner=False)
def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner="Loading dataset...")
def load_train_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "train.csv")
    df = prepare(df)
    df["satisfied_flag"] = (df["satisfaction"] == "satisfied").astype(int)
    return df


@st.cache_data(show_spinner=False)
def compute_baseline_passenger() -> dict:
    df = load_train_data()
    baseline: dict = {}
    for col in CAT_COLS:
        baseline[col] = str(df[col].mode().iloc[0])
    for col in ["Age", "Flight Distance", "Arrival Delay in Minutes", *RATING_COLS]:
        baseline[col] = float(df[col].median())
    return baseline


@st.cache_data(show_spinner="Running K-Means analysis (first run only)...")
def compute_clusters(n_clusters: int):
    df = load_train_data()
    X = df[CLUSTER_FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    ks = list(range(2, 8))
    inertias, sil_scores = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=200)
        labels_tmp = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(
            silhouette_score(X_scaled, labels_tmp, sample_size=5000, random_state=42)
        )

    best_k = ks[sil_scores.index(max(sil_scores))]

    km_final = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    labels   = km_final.fit_predict(X_scaled)

    pca    = PCA(n_components=2, random_state=42)
    X_pca  = pca.fit_transform(X_scaled)

    result_df            = df.copy()
    result_df["Cluster"] = [f"Cluster {i}" for i in labels]
    result_df["PC1"]     = X_pca[:, 0]
    result_df["PC2"]     = X_pca[:, 1]

    final_sil = silhouette_score(X_scaled, labels, sample_size=5000, random_state=42)
    return result_df, ks, inertias, sil_scores, best_k, pca, final_sil


# ─────────────────────────── helper functions ─────────────────────────────────

def compute_local_drivers(pipeline, passenger: dict, baseline: dict):
    features = list(passenger.keys())
    rows     = [passenger] + [{**passenger, feat: baseline[feat]} for feat in features]
    X_batch  = prepare_inference_frame(pd.DataFrame(rows))
    probas   = pipeline.predict_proba(X_batch)[:, 1]
    base_prob = float(probas[0])
    impacts   = [
        {
            "Feature":         feat,
            "Passenger Value": passenger[feat],
            "Dataset Typical": baseline[feat],
            "Impact (pp)":     (base_prob - float(probas[i + 1])) * 100.0,
        }
        for i, feat in enumerate(features)
    ]
    impact_df = pd.DataFrame(impacts)
    impact_df["Abs Impact"] = impact_df["Impact (pp)"].abs()
    return base_prob, impact_df.sort_values("Abs Impact", ascending=False).reset_index(drop=True)


def compute_improvement_suggestions(pipeline, passenger: dict, current_prob: float) -> pd.DataFrame:
    candidates = [c for c in RATING_COLS if 1 <= int(passenger[c]) <= 3]
    if not candidates:
        return pd.DataFrame()
    rows       = [{**passenger, col: 5} for col in candidates]
    X_batch    = prepare_inference_frame(pd.DataFrame(rows))
    new_probas = pipeline.predict_proba(X_batch)[:, 1]
    suggestions = [
        {
            "Service Factor":   col,
            "Current Rating":   int(passenger[col]),
            "If Improved to 5": f"{p * 100:.1f}%",
            "Estimated Gain":   f"+{(float(p) - current_prob) * 100:.1f} pp",
            "_gain":            float(p) - current_prob,
        }
        for col, p in zip(candidates, new_probas)
        if (float(p) - current_prob) * 100 > 0.5
    ]
    if not suggestions:
        return pd.DataFrame()
    return (
        pd.DataFrame(suggestions)
        .sort_values("_gain", ascending=False)
        .drop(columns=["_gain"])
        .head(5)
        .reset_index(drop=True)
    )


def _style_ax(ax, x_grid: bool = True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#E2E8F0")
    ax.spines["bottom"].set_color("#E2E8F0")
    if x_grid:
        ax.grid(axis="x", linestyle="--", alpha=0.5, color="#E2E8F0")
    ax.set_axisbelow(True)


# ─────────────────────────── page: Predictor ──────────────────────────────────

def _apply_preset(preset_name: str) -> None:
    for key, val in PRESET_PROFILES[preset_name].items():
        st.session_state[f"p_{key}"] = val


def _init_prediction_state() -> None:
    for key, val in PRESET_PROFILES["Business Frequent Flyer"].items():
        st.session_state.setdefault(f"p_{key}", val)


def render_predictor_page() -> None:
    _hero(
        "Satisfaction Predictor",
        "Build a passenger profile and get a live prediction from the tuned Random Forest. "
        "The key-driver chart shows what moves the probability for this specific passenger.",
    )

    _init_prediction_state()
    pipeline, load_mode = load_model()
    baseline = compute_baseline_passenger()

    # preset quick-fill buttons
    _sec_head("Quick-fill example profiles")
    p_cols = st.columns(len(PRESET_PROFILES))
    for col_ui, name in zip(p_cols, PRESET_PROFILES):
        with col_ui:
            st.button(name, key=f"btn_{name}", on_click=_apply_preset, args=(name,))

    st.markdown("<div style='margin-top:0.6rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.3, 1.0], gap="large")

    with left_col:
        with st.expander("Passenger & Flight", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                st.selectbox("Travel Class", ["Business", "Eco Plus", "Eco"], key="p_Class")
                st.selectbox("Type of Travel", ["Business travel", "Personal Travel"], key="p_Type of Travel")
                st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"], key="p_Customer Type")
                st.selectbox("Gender", ["Female", "Male"], key="p_Gender")
            with c2:
                st.slider("Age", 7, 85, key="p_Age")
                st.slider("Flight Distance (miles)", 31, 5000, step=10, key="p_Flight Distance")
                st.number_input("Arrival Delay (minutes)", 0, 1600, step=5, key="p_Arrival Delay in Minutes")

        with st.expander("Digital Services & Check-in", expanded=True):
            st.caption("1 = Very Poor · 5 = Excellent · 0 = Not Applicable")
            d1, d2 = st.columns(2)
            digital_cols = [
                "Online boarding", "Inflight wifi service",
                "Ease of Online booking", "Departure/Arrival time convenient",
                "Gate location", "Checkin service",
            ]
            for i, col in enumerate(digital_cols):
                min_v = 0 if col in FLAG_MAP else 1
                label = col + (" (0=N/A)" if col in FLAG_MAP else "")
                (d1 if i % 2 == 0 else d2).slider(label, min_value=min_v, max_value=5, key=f"p_{col}")

        with st.expander("On-Board Experience", expanded=True):
            st.caption("1 = Very Poor · 5 = Excellent · 0 = Not Applicable")
            o1, o2 = st.columns(2)
            onboard_cols = [
                "Inflight entertainment", "Seat comfort", "On-board service",
                "Leg room service", "Cleanliness", "Food and drink",
                "Inflight service", "Baggage handling",
            ]
            for i, col in enumerate(onboard_cols):
                min_v = 0 if col in FLAG_MAP else 1
                label = col + (" (0=N/A)" if col in FLAG_MAP else "")
                (o1 if i % 2 == 0 else o2).slider(label, min_value=min_v, max_value=5, key=f"p_{col}")

    passenger = {
        "Gender":                   st.session_state["p_Gender"],
        "Customer Type":            st.session_state["p_Customer Type"],
        "Age":                      int(st.session_state["p_Age"]),
        "Type of Travel":           st.session_state["p_Type of Travel"],
        "Class":                    st.session_state["p_Class"],
        "Flight Distance":          int(st.session_state["p_Flight Distance"]),
        "Arrival Delay in Minutes": float(st.session_state.get("p_Arrival Delay in Minutes") or 0),
        **{col: int(st.session_state[f"p_{col}"]) for col in RATING_COLS},
    }

    prob_satisfied, drivers_df = compute_local_drivers(pipeline, passenger, baseline)
    is_satisfied = prob_satisfied >= 0.5
    confidence   = prob_satisfied if is_satisfied else (1.0 - prob_satisfied)

    with right_col:
        # verdict card
        card_cls    = "verdict-satisfied" if is_satisfied else "verdict-dissatisfied"
        verdict_txt = "Satisfied" if is_satisfied else "Neutral or Dissatisfied"
        st.markdown(
            f"""
            <div class="verdict-card {card_cls}">
                <p class="verdict-title">{verdict_txt}</p>
                <p class="verdict-sub">
                    Model confidence: <strong>{confidence*100:.1f}%</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # circular gauge
        _prob_gauge(prob_satisfied, is_satisfied)

        # three mini metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Satisfied",    f"{prob_satisfied*100:.1f}%")
        m2.metric("Dissatisfied", f"{(1-prob_satisfied)*100:.1f}%")
        active = [passenger[c] for c in RATING_COLS if passenger[c] > 0]
        m3.metric("Avg. Rating",  f"{np.mean(active):.2f}/5" if active else "—")

        if passenger["Inflight wifi service"] == 0:
            st.info(
                "Wifi N/A flag active. 99.7% of passengers who marked wifi as N/A "
                "were satisfied — this flag is a strong positive signal."
            )

        # key drivers chart
        _sec_head("Key Drivers for This Passenger")
        st.caption("Impact on satisfaction probability vs. a typical passenger.")

        top = drivers_df.head(8).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        bar_colors = [TEAL if v >= 0 else CORAL for v in top["Impact (pp)"]]
        labels = [f"{r['Feature']}  ({r['Passenger Value']})" for _, r in top.iterrows()]
        bars   = ax.barh(labels, top["Impact (pp)"], color=bar_colors, height=0.60)
        ax.axvline(0, color="#94A3B8", linewidth=1.1)
        ax.set_xlabel("Impact on satisfaction probability (pp)")
        _style_ax(ax)
        for bar, val in zip(bars, top["Impact (pp)"]):
            offset = 0.4 if val >= 0 else -0.4
            ax.text(val + offset, bar.get_y() + bar.get_height() / 2,
                    f"{val:+.1f}", va="center",
                    ha="left" if val >= 0 else "right",
                    fontsize=8.5, color="#1E293B", fontweight="600")
        max_abs = max(float(top["Impact (pp)"].abs().max()), 5.0)
        ax.set_xlim(-max_abs * 1.3, max_abs * 1.3)
        fig.tight_layout()
        st.pyplot(fig, width='stretch')
        plt.close(fig)

        # improvement suggestions
        if prob_satisfied < 0.90:
            suggestions = compute_improvement_suggestions(pipeline, passenger, prob_satisfied)
            if not suggestions.empty:
                _sec_head("Highest-Leverage Service Improvements")
                st.dataframe(suggestions, width='stretch', hide_index=True)

        if load_mode == "trained_live":
            st.caption("Model trained live in-session for environment compatibility.")


# ─────────────────────────── page: Performance ────────────────────────────────

def render_performance_page() -> None:
    _hero(
        "Model Performance",
        "Five pipelines evaluated with 5-fold Stratified Cross-Validation "
        "and a held-out test set of 25,976 passengers.",
    )

    metrics = load_metrics()
    if metrics is None:
        st.error("Run `python train_model.py` to generate `models/model_metrics.json`.")
        return

    meta        = metrics["metadata"]
    models_data = metrics["models"]
    best_name   = meta["best_model"]
    best        = models_data[best_name]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Best Model",    "RF (Tuned)")
    k2.metric("Test Accuracy", f"{best['test_accuracy']*100:.2f}%")
    k3.metric("Test F1",       f"{best['test_f1']:.4f}")
    k4.metric("Test ROC-AUC",  f"{best['test_roc_auc']:.4f}")
    k5.metric("OOB Accuracy",  f"{best.get('oob_score', 0)*100:.2f}%")

    st.markdown("<div style='margin-top:0.6rem;'></div>", unsafe_allow_html=True)

    # ── section 1: comparison table + bar ──
    st.markdown('<span class="section-label">1 / 3 — Metrics</span>', unsafe_allow_html=True)
    _sec_head("Model Comparison")

    rows = [
        {
            "Model":        name,
            "Train Acc":    m.get("train_accuracy"),
            "CV Acc":       m.get("cv_accuracy"),
            "CV F1":        m.get("cv_f1"),
            "CV ROC-AUC":   m.get("cv_roc_auc"),
            "Test Acc":     m["test_accuracy"],
            "Test F1":      m["test_f1"],
            "Test ROC-AUC": m["test_roc_auc"],
            "Test PR-AUC":  m["test_pr_auc"],
            "Train-CV Gap": m.get("train_cv_gap"),
        }
        for name, m in models_data.items()
    ]
    comp_df = pd.DataFrame(rows)
    st.dataframe(
        comp_df.style
        .format({col: "{:.4f}" for col in comp_df.columns if col != "Model"}, na_rep="—")
        .highlight_max(
            subset=["CV Acc", "CV F1", "CV ROC-AUC", "Test Acc", "Test F1", "Test ROC-AUC", "Test PR-AUC"],
            color="#DCFCE7",
        )
        .highlight_min(subset=["Train-CV Gap"], color="#DCFCE7"),
        width='stretch',
        hide_index=True,
    )

    col_bar, col_notes = st.columns([1.4, 1.0], gap="large")
    with col_bar:
        metric_choice = st.selectbox(
            "Compare models by:",
            ["Test ROC-AUC", "Test Acc", "Test F1", "Test PR-AUC", "CV ROC-AUC", "Train-CV Gap"],
        )
        plot_df = (
            comp_df[["Model", metric_choice]]
            .dropna()
            .sort_values(metric_choice, ascending=(metric_choice == "Train-CV Gap"))
        )
        fig, ax = plt.subplots(figsize=(7, 3.4))
        colors  = [MODEL_COLORS.get(m, NAVY) for m in plot_df["Model"]]
        bars    = ax.barh(plot_df["Model"], plot_df[metric_choice], color=colors, height=0.56)
        _style_ax(ax)
        ax.set_xlabel(metric_choice)
        if metric_choice != "Train-CV Gap":
            ax.set_xlim(
                max(0.0, float(plot_df[metric_choice].min()) - 0.04),
                min(1.015, float(plot_df[metric_choice].max()) + 0.02),
            )
        for bar, val in zip(bars, plot_df[metric_choice]):
            ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9, fontweight="bold", color="#0F172A")
        fig.tight_layout()
        st.pyplot(fig, width='stretch')
        plt.close(fig)

    with col_notes:
        _sec_head("Key Takeaways")
        dt_def = models_data["Decision Tree"]
        dt_tun = models_data["Decision Tree (Tuned)"]
        st.markdown(
            f"""
            - **Logistic Regression** plateaus at **90.2% accuracy** — the data has
              non-linear interactions that a single hyperplane cannot capture.
            - **Decision Tree pruning** cut the tree from
              **{dt_def.get('tree_leaves', 3982):,} leaves** down to
              **{dt_tun.get('tree_leaves', 417):,}**, reducing the Train-CV gap from
              **{dt_def.get('train_cv_gap', 0.055):.4f}** to
              **{dt_tun.get('train_cv_gap', 0.004):.4f}**.
            - **Random Forest (Tuned)** achieves
              **{best['test_accuracy']*100:.2f}% accuracy**,
              **{best['test_roc_auc']:.4f} ROC-AUC**,
              **{best['test_pr_auc']:.4f} PR-AUC**.
            """
        )

    st.divider()

    # ── section 2: ROC & PR curves ──
    st.markdown('<span class="section-label">2 / 3 — Curves</span>', unsafe_allow_html=True)
    _sec_head("ROC & Precision-Recall Curves")

    selected_models = st.multiselect(
        "Select models to overlay:",
        list(models_data.keys()),
        default=list(models_data.keys()),
    )

    if selected_models:
        c_roc, c_pr = st.columns(2, gap="large")
        for ax_col, curve_key, x_key, y_key, x_label, y_label, title, legend_loc, auc_key, baseline_args in [
            (c_roc, "roc_curve", "fpr", "tpr",
             "False Positive Rate", "True Positive Rate",
             "ROC Curve (Test Set)", "lower right", "test_roc_auc",
             ([0, 1], [0, 1], "k:", 0.4, "Random Classifier")),
            (c_pr, "pr_curve", "recall", "precision",
             "Recall", "Precision",
             "Precision-Recall Curve (Test Set)", "lower left", "test_pr_auc",
             None),
        ]:
            with ax_col:
                fig, ax = plt.subplots(figsize=(6, 4.5))
                for name in selected_models:
                    m  = models_data[name]
                    lw = 2.5 if name == best_name else 1.7
                    ls = "-" if ("Tuned" in name or name == "Logistic Regression") else "--"
                    ax.plot(
                        m[curve_key][x_key], m[curve_key][y_key],
                        label=f"{name} ({auc_key.split('_')[-1].upper()} = {m[auc_key]:.4f})",
                        color=MODEL_COLORS.get(name, NAVY), linewidth=lw, linestyle=ls,
                    )
                if baseline_args:
                    xs, ys, style, alpha, label = baseline_args
                    ax.plot(xs, ys, style, alpha=alpha, label=label)
                else:
                    ax.axhline(
                        meta["positive_rate_test"], color="black", linestyle=":",
                        alpha=0.4, label=f"Baseline ({meta['positive_rate_test']:.2f})",
                    )
                    ax.set_ylim(0.4, 1.02)
                ax.set_title(title, fontweight="bold", pad=10)
                ax.set_xlabel(x_label)
                ax.set_ylabel(y_label)
                ax.grid(True, linestyle="--", alpha=0.4, color="#E2E8F0")
                ax.legend(loc=legend_loc, fontsize=8, frameon=True, framealpha=0.9)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_color("#E2E8F0")
                ax.spines["bottom"].set_color("#E2E8F0")
                fig.tight_layout()
                st.pyplot(fig, width='stretch')
                plt.close(fig)

    st.divider()

    # ── section 3: confusion matrix + feature importance ──
    st.markdown('<span class="section-label">3 / 3 — Confusion Matrix & Feature Importance</span>', unsafe_allow_html=True)
    _sec_head("Confusion Matrix & Feature Importance")

    cm_col, fi_col = st.columns([1.0, 1.3], gap="large")

    with cm_col:
        cm_model = st.selectbox(
            "Show confusion matrix for:",
            list(models_data.keys()),
            index=list(models_data.keys()).index(best_name),
        )
        cm     = np.array(models_data[cm_model]["confusion_matrix"])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        annot  = np.array([[f"{cm[r,c]:,}\n({cm_pct[r,c]:.1f}%)" for c in range(2)] for r in range(2)])

        fig, ax = plt.subplots(figsize=(5, 4.0))
        sns.heatmap(
            cm, annot=annot, fmt="", cmap="Blues", cbar=False,
            xticklabels=["Neutral/Dissatisfied", "Satisfied"],
            yticklabels=["Neutral/Dissatisfied", "Satisfied"],
            linewidths=1.5, linecolor="#E2E8F0", ax=ax,
        )
        ax.set_xlabel("Predicted", fontweight="bold")
        ax.set_ylabel("Actual",    fontweight="bold")
        ax.set_title(cm_model, fontweight="bold", pad=10)
        fig.tight_layout()
        st.pyplot(fig, width='stretch')
        plt.close(fig)

        tn, fp, fn, tp = cm.ravel()
        st.caption(f"TN: **{tn:,}** · FP: **{fp:,}** · FN: **{fn:,}** · TP: **{tp:,}**")

    with fi_col:
        fc1, fc2 = st.columns([1.5, 1.0])
        with fc1:
            imp_type = st.radio(
                "Importance method:",
                ["Permutation (Test ROC-AUC)", "Impurity (MDI)"],
                horizontal=True,
            )
        with fc2:
            top_n = st.slider("Top N features", 5, 20, 12)

        if imp_type.startswith("Permutation"):
            fi_df = pd.DataFrame(metrics["feature_importance_permutation"]).head(top_n).iloc[::-1]
            fig, ax = plt.subplots(figsize=(6.6, 4.4))
            ax.barh(fi_df["feature"], fi_df["importance_mean"],
                    xerr=fi_df["importance_std"], color=TEAL,
                    ecolor="#334155", capsize=3, height=0.62)
            ax.set_xlabel("Mean ROC-AUC drop when shuffled")
            ax.set_title("Permutation Feature Importance", fontweight="bold", pad=10)
        else:
            fi_df = pd.DataFrame(metrics["feature_importance_mdi"]).head(top_n).iloc[::-1]
            fig, ax = plt.subplots(figsize=(6.6, 4.4))
            ax.barh(fi_df["feature"], fi_df["importance"], color=NAVY, height=0.62)
            ax.set_xlabel("Mean Decrease in Impurity (normalised)")
            ax.set_title("MDI Feature Importance (Random Forest)", fontweight="bold", pad=10)

        _style_ax(ax)
        fig.tight_layout()
        st.pyplot(fig, width='stretch')
        plt.close(fig)


# ─────────────────────────── page: Insights ───────────────────────────────────

def render_insights_page() -> None:
    _hero(
        "Passenger Insights",
        "Satisfaction patterns across segments, service rating analysis, "
        "and unsupervised K-Means clustering of 103,904 passengers.",
    )

    df = load_train_data()

    # ── section 1: by segment ──
    st.markdown('<span class="section-label">1 / 3 — By Segment</span>', unsafe_allow_html=True)
    _sec_head("Satisfaction Rate by Passenger Segment")

    seg_cols = st.columns(2, gap="large")
    for idx, seg in enumerate(["Class", "Type of Travel", "Customer Type", "Gender"]):
        with seg_cols[idx % 2]:
            summary = (
                df.groupby(seg)["satisfied_flag"]
                .agg(["mean", "count"])
                .reset_index()
                .sort_values("mean", ascending=True)
            )
            summary["pct"] = summary["mean"] * 100
            fig, ax = plt.subplots(figsize=(6, 2.8))
            bars = ax.barh(summary[seg], summary["pct"], color=NAVY, height=0.52)
            ax.set_xlim(0, 110)
            ax.set_xlabel("% Satisfied")
            ax.set_title(f"by {seg}", fontweight="bold", pad=8)
            _style_ax(ax)
            for bar, (_, r) in zip(bars, summary.iterrows()):
                ax.text(r["pct"] + 1.2, bar.get_y() + bar.get_height() / 2,
                        f"{r['pct']:.1f}%  (n={int(r['count']):,})",
                        va="center", fontsize=8.5, color="#334155")
            fig.tight_layout()
            st.pyplot(fig, width='stretch')
            plt.close(fig)

    st.divider()

    # ── section 2: service ratings ──
    st.markdown('<span class="section-label">2 / 3 — Service Ratings</span>', unsafe_allow_html=True)
    _sec_head("Service Rating Patterns")

    col_gap, col_drill = st.columns([1.3, 1.0], gap="large")

    with col_gap:
        means = df.groupby("satisfaction")[RATING_COLS].mean().T
        if "satisfied" in means.columns and "neutral or dissatisfied" in means.columns:
            means["gap"] = means["satisfied"] - means["neutral or dissatisfied"]
            means = means.sort_values("gap", ascending=True)
            fig, ax = plt.subplots(figsize=(7, 5.4))
            y, h = np.arange(len(means)), 0.36
            ax.barh(y + h / 2, means["satisfied"],               height=h, label="Satisfied",            color=TEAL,     alpha=0.9)
            ax.barh(y - h / 2, means["neutral or dissatisfied"], height=h, label="Neutral/Dissatisfied", color="#94A3B8", alpha=0.9)
            ax.set_yticks(y)
            ax.set_yticklabels(means.index)
            ax.set_xlim(0, 5.5)
            ax.set_xlabel("Average Rating (0–5)")
            ax.set_title("Service Ratings by Satisfaction — sorted by gap", fontweight="bold", pad=10)
            ax.legend(loc="lower right", framealpha=0.9)
            _style_ax(ax)
            fig.tight_layout()
            st.pyplot(fig, width='stretch')
            plt.close(fig)

    with col_drill:
        chosen = st.selectbox(
            "Drill into one service feature:", RATING_COLS,
            index=RATING_COLS.index("Online boarding"),
        )
        by_score = df.groupby(chosen)["satisfied_flag"].agg(["mean", "count"]).reset_index()
        by_score["pct"] = by_score["mean"] * 100
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        colors = [AMBER if s == 0 else NAVY for s in by_score[chosen]]
        bars = ax.bar(by_score[chosen].astype(str), by_score["pct"], color=colors, width=0.6)
        ax.set_ylim(0, 118)
        ax.set_xlabel("Rating  (0 = Not Applicable)")
        ax.set_ylabel("% Satisfied")
        ax.set_title(f"{chosen}", fontweight="bold", pad=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#E2E8F0")
        ax.spines["bottom"].set_color("#E2E8F0")
        ax.grid(axis="y", linestyle="--", alpha=0.5, color="#E2E8F0")
        ax.set_axisbelow(True)
        for bar, (_, r) in zip(bars, by_score.iterrows()):
            ax.text(bar.get_x() + bar.get_width() / 2, r["pct"] + 2,
                    f"{r['pct']:.1f}%\n(n={int(r['count']):,})",
                    ha="center", va="bottom", fontsize=8, color="#334155")
        fig.tight_layout()
        st.pyplot(fig, width='stretch')
        plt.close(fig)
        if chosen in FLAG_MAP:
            st.caption(f"Amber bar = N/A responses, captured by the `{FLAG_MAP[chosen]}` flag.")

    st.divider()

    # ── section 3: clustering ──
    st.markdown('<span class="section-label">3 / 3 — Passenger Clusters</span>', unsafe_allow_html=True)
    _sec_head("K-Means Clustering")
    st.markdown(
        "K-Means groups passengers by service ratings and travel characteristics "
        "without using the satisfaction label. The silhouette score measures how well "
        "each passenger fits its cluster — values above 0.50 are strong; "
        "most real-world datasets land in the 0.20–0.45 range."
    )

    k_choice = st.slider("Number of clusters (k)", min_value=2, max_value=7, value=4)

    with st.spinner("Running K-Means analysis..."):
        result_df, ks, inertias, sil_scores, best_k, pca, final_sil = compute_clusters(k_choice)

    cluster_names  = sorted(result_df["Cluster"].unique())
    n_clusters     = len(cluster_names)
    palette        = sns.color_palette("tab10", n_clusters)
    cluster_colors = {c: palette[i] for i, c in enumerate(cluster_names)}

    ki1, ki2, ki3, ki4 = st.columns(4)
    ki1.metric("Clusters (k)",         n_clusters)
    ki2.metric("Silhouette Score",     f"{final_sil:.4f}")
    ki3.metric("Best k (silhouette)",  best_k)
    ki4.metric("Passengers analysed",  f"{len(result_df):,}")

    st.markdown("<div style='margin-top:0.6rem;'></div>", unsafe_allow_html=True)

    tab_sel, tab_prof, tab_pca = st.tabs(["Cluster Selection", "Cluster Profiles", "2D Projection (PCA)"])

    with tab_sel:
        el_col, sil_col = st.columns(2, gap="large")
        with el_col:
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            ax.plot(ks, inertias, marker="o", color=NAVY, linewidth=2.2,
                    markerfacecolor=TEAL, markersize=7)
            ax.set_xlabel("Number of clusters (k)")
            ax.set_ylabel("Inertia (WCSS)")
            ax.set_title("Elbow Method", fontweight="bold", pad=10)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#E2E8F0")
            ax.spines["bottom"].set_color("#E2E8F0")
            ax.grid(linestyle="--", alpha=0.5, color="#E2E8F0")
            fig.tight_layout()
            st.pyplot(fig, width='stretch')
            plt.close(fig)

        with sil_col:
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            bar_colors = [TEAL if k == best_k else "#CBD5E1" for k in ks]
            ax.bar(ks, sil_scores, color=bar_colors, width=0.6)
            ax.set_xlabel("Number of clusters (k)")
            ax.set_ylabel("Silhouette Score")
            ax.set_title(f"Silhouette Scores  (best = k={best_k})", fontweight="bold", pad=10)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#E2E8F0")
            ax.spines["bottom"].set_color("#E2E8F0")
            ax.grid(axis="y", linestyle="--", alpha=0.5, color="#E2E8F0")
            ax.set_axisbelow(True)
            for x, y in zip(ks, sil_scores):
                ax.text(x, y + 0.002, f"{y:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="600")
            fig.tight_layout()
            st.pyplot(fig, width='stretch')
            plt.close(fig)

        st.info(
            f"Silhouette analysis suggests k = {best_k} as the best number of clusters "
            f"(score: {max(sil_scores):.3f}). Use the slider above to explore other values."
        )

    with tab_prof:
        sat_rate = (
            result_df.groupby("Cluster")["satisfied_flag"]
            .mean().mul(100).rename("% Satisfied")
        )
        avg_stats   = result_df.groupby("Cluster")[["Age", "Flight Distance", "Arrival Delay in Minutes"]].mean().round(1)
        class_mode  = result_df.groupby("Cluster")["Class"].agg(lambda x: x.value_counts().index[0]).rename("Dominant Class")
        travel_mode = result_df.groupby("Cluster")["Type of Travel"].agg(lambda x: x.value_counts().index[0]).rename("Dominant Travel")
        counts      = result_df["Cluster"].value_counts().rename("N")

        profile = pd.concat([counts, sat_rate, avg_stats, class_mode, travel_mode], axis=1).reset_index()
        st.dataframe(
            profile.style.background_gradient(subset=["% Satisfied"], cmap="RdYlGn", vmin=0, vmax=100),
            width='stretch', hide_index=True,
        )

        p1, p2 = st.columns(2, gap="large")
        with p1:
            sat_df = sat_rate.reset_index().sort_values("% Satisfied")
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            bars = ax.barh(
                sat_df["Cluster"], sat_df["% Satisfied"],
                color=[cluster_colors[c] for c in sat_df["Cluster"]], height=0.55,
            )
            ax.set_xlim(0, 110)
            ax.set_xlabel("% Satisfied")
            ax.set_title("Satisfaction Rate by Cluster", fontweight="bold", pad=10)
            _style_ax(ax)
            for bar, val in zip(bars, sat_df["% Satisfied"]):
                ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1f}%", va="center", fontsize=9, fontweight="600")
            fig.tight_layout()
            st.pyplot(fig, width='stretch')
            plt.close(fig)

        with p2:
            top_services = [
                "Online boarding", "Inflight wifi service", "Seat comfort",
                "Inflight entertainment", "On-board service", "Leg room service",
                "Food and drink", "Cleanliness",
            ]
            avg_svc = result_df.groupby("Cluster")[top_services].mean()
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            x     = np.arange(len(top_services))
            width = 0.8 / n_clusters
            for i, cluster in enumerate(cluster_names):
                offset = (i - n_clusters / 2 + 0.5) * width
                ax.bar(x + offset, avg_svc.loc[cluster], width=width * 0.9,
                       label=cluster, color=cluster_colors[cluster], alpha=0.9)
            ax.set_xticks(x)
            ax.set_xticklabels(top_services, rotation=35, ha="right", fontsize=7.5)
            ax.set_ylabel("Avg Rating (0–5)")
            ax.set_title("Service Ratings per Cluster", fontweight="bold", pad=10)
            ax.set_ylim(0, 5.6)
            ax.legend(title="Cluster", fontsize=8, framealpha=0.9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#E2E8F0")
            ax.spines["bottom"].set_color("#E2E8F0")
            ax.grid(axis="y", linestyle="--", alpha=0.5, color="#E2E8F0")
            ax.set_axisbelow(True)
            fig.tight_layout()
            st.pyplot(fig, width='stretch')
            plt.close(fig)

    with tab_pca:
        pca_var = pca.explained_variance_ratio_
        st.markdown(
            f"Each point is one passenger projected onto 2 principal components. "
            f"PC1 explains **{pca_var[0]*100:.1f}%** of variance, "
            f"PC2 explains **{pca_var[1]*100:.1f}%** (total: {sum(pca_var)*100:.1f}%). "
            "PCA is used only for visualisation — clustering was done in the full 17-dimensional space."
        )
        sample = result_df.sample(min(8000, len(result_df)), random_state=42)
        fig, ax = plt.subplots(figsize=(9, 6))
        for cluster in cluster_names:
            sub = sample[sample["Cluster"] == cluster]
            ax.scatter(sub["PC1"], sub["PC2"], label=cluster,
                       color=cluster_colors[cluster], alpha=0.28, s=7)
        ax.set_xlabel(f"PC1 ({pca_var[0]*100:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({pca_var[1]*100:.1f}% variance)")
        ax.set_title(f"K-Means Clusters — PCA 2D Projection (k = {n_clusters})", fontweight="bold", pad=10)
        ax.legend(markerscale=4, fontsize=9, frameon=True, framealpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#E2E8F0")
        ax.spines["bottom"].set_color("#E2E8F0")
        fig.tight_layout()
        st.pyplot(fig, width='stretch')
        plt.close(fig)


# ─────────────────────────── sidebar & routing ────────────────────────────────

def main() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center;padding:1rem 0 1.2rem;">
                <div style="font-size:2.6rem;line-height:1;margin-bottom:0.5rem;">✈</div>
                <div style="font-size:1.1rem;font-weight:700;color:#fff;letter-spacing:0.01em;">
                    Airline Satisfaction
                </div>
                <div style="font-size:0.73rem;color:rgba(255,255,255,0.55);margin-top:0.25rem;">
                    ML Project · DHBW Mosbach
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        page = st.radio(
            "Navigation",
            ["Satisfaction Predictor", "Model Performance", "Passenger Insights"],
            label_visibility="collapsed",
        )

        metrics = load_metrics()
        if metrics:
            meta = metrics["metadata"]
            best = metrics["models"][meta["best_model"]]
            st.divider()
            st.markdown(
                f"**Best model**  \n`Random Forest (Tuned)`  \n"
                f"Accuracy: **{best['test_accuracy']*100:.2f}%**  \n"
                f"ROC-AUC: **{best['test_roc_auc']:.4f}**  \n"
                f"Train: `{meta['train_rows']:,}` · Test: `{meta['test_rows']:,}`"
            )

        st.divider()
        st.markdown(
            "<p style='font-size:0.72rem;opacity:0.5;text-align:center;'>"
            "scikit-learn · pandas · matplotlib<br>seaborn · Streamlit</p>",
            unsafe_allow_html=True,
        )

    if page == "Satisfaction Predictor":
        render_predictor_page()
    elif page == "Model Performance":
        render_performance_page()
    else:
        render_insights_page()


if __name__ == "__main__":
    main()
