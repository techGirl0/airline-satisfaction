"""Airline Passenger Satisfaction — Interactive Streamlit Application.

Provides three views:
  1. Interactive Prediction Form (live satisfaction probability + local key drivers)
  2. Model Performance & Comparison Dashboard (LR, DT, RF default & tuned)
  3. EDA / Dataset Explorer (interactive filtering across segments & service ratings)
"""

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

from src.preprocessing import (
    CAT_COLS,
    FLAG_MAP,
    RATING_COLS,
    prepare,
    prepare_inference_frame,
)

DATA_DIR = REPO_ROOT / "datasets"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "rf_tuned_pipeline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"

# Color palette (aviation navy, teal, coral)
NAVY = "#0F4C81"
TEAL = "#0D9488"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"

MODEL_COLORS = {
    "Logistic Regression": "#64748B",
    "Decision Tree": "#F59E0B",
    "Decision Tree (Tuned)": "#EA580C",
    "Random Forest": "#0284C7",
    "Random Forest (Tuned)": "#0F4C81",
}

PRESET_PROFILES = {
    "Business Frequent Flyer": {
        "Gender": "Female",
        "Customer Type": "Loyal Customer",
        "Age": 42,
        "Type of Travel": "Business travel",
        "Class": "Business",
        "Flight Distance": 2150,
        "Arrival Delay in Minutes": 0,
        "Inflight wifi service": 4,
        "Departure/Arrival time convenient": 4,
        "Ease of Online booking": 4,
        "Gate location": 4,
        "Food and drink": 4,
        "Online boarding": 5,
        "Seat comfort": 5,
        "Inflight entertainment": 5,
        "On-board service": 4,
        "Leg room service": 5,
        "Baggage handling": 4,
        "Checkin service": 4,
        "Inflight service": 5,
        "Cleanliness": 5,
    },
    "Delayed Economy Leisure": {
        "Gender": "Male",
        "Customer Type": "disloyal Customer",
        "Age": 29,
        "Type of Travel": "Personal Travel",
        "Class": "Eco",
        "Flight Distance": 620,
        "Arrival Delay in Minutes": 65,
        "Inflight wifi service": 2,
        "Departure/Arrival time convenient": 2,
        "Ease of Online booking": 2,
        "Gate location": 3,
        "Food and drink": 2,
        "Online boarding": 2,
        "Seat comfort": 2,
        "Inflight entertainment": 2,
        "On-board service": 3,
        "Leg room service": 2,
        "Baggage handling": 3,
        "Checkin service": 2,
        "Inflight service": 3,
        "Cleanliness": 2,
    },
    "Borderline Eco Plus": {
        "Gender": "Female",
        "Customer Type": "Loyal Customer",
        "Age": 37,
        "Type of Travel": "Business travel",
        "Class": "Eco Plus",
        "Flight Distance": 1100,
        "Arrival Delay in Minutes": 12,
        "Inflight wifi service": 3,
        "Departure/Arrival time convenient": 3,
        "Ease of Online booking": 3,
        "Gate location": 3,
        "Food and drink": 3,
        "Online boarding": 4,
        "Seat comfort": 3,
        "Inflight entertainment": 4,
        "On-board service": 4,
        "Leg room service": 3,
        "Baggage handling": 4,
        "Checkin service": 3,
        "Inflight service": 4,
        "Cleanliness": 4,
    },
}

st.set_page_config(
    page_title="Airline Passenger Satisfaction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling refinements
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .verdict-card {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(15, 23, 42, 0.08);
        margin-bottom: 1rem;
    }
    .verdict-satisfied {
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDFA 100%);
        border-left: 6px solid #0D9488;
    }
    .verdict-dissatisfied {
        background: linear-gradient(135deg, #FEF2F2 0%, #FFF7ED 100%);
        border-left: 6px solid #DC2626;
    }
    .verdict-title {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        color: #0F172A;
    }
    .verdict-sub {
        font-size: 0.95rem;
        color: #334155;
        margin: 0;
    }
    .kpi-note {
        font-size: 0.85rem;
        color: #64748B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading prediction model...")
def load_model():
    """Load exported tuned Random Forest pipeline, retraining gracefully if needed."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH), "artifact"
        except Exception as exc:  # pragma: no cover - cross-version fallback
            st.warning(
                f"Saved model could not be loaded ({exc.__class__.__name__}); "
                "retraining tuned Random Forest in-session..."
            )

    from train_model import train_rf_only

    pipe = train_rf_only(save_path=None)
    return pipe, "trained_live"


@st.cache_data(show_spinner="Loading evaluation metrics...")
def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner="Loading training dataset...")
def load_train_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "train.csv")
    df = prepare(df)
    df["satisfied_flag"] = (df["satisfaction"] == "satisfied").astype(int)
    return df


@st.cache_data(show_spinner=False)
def compute_baseline_passenger() -> dict:
    """Dataset median/mode passenger profile used as reference for local explanations."""
    df = load_train_data()
    baseline = {}
    for col in CAT_COLS:
        baseline[col] = str(df[col].mode().iloc[0])
    for col in ["Age", "Flight Distance", "Arrival Delay in Minutes", *RATING_COLS]:
        baseline[col] = float(df[col].median())
    return baseline


def compute_local_drivers(
    pipeline, passenger: dict, baseline: dict
) -> tuple[float, pd.DataFrame]:
    """Measure each feature's local impact on predicted satisfaction probability.

    Computes p(current) - p(feature replaced with dataset median/mode) in a single
    batched predict_proba call (~20 rows), giving an exact, fast per-passenger driver view.
    """
    features = list(passenger.keys())
    rows = [passenger]
    for feat in features:
        perturbed = dict(passenger)
        perturbed[feat] = baseline[feat]
        rows.append(perturbed)

    X_batch = prepare_inference_frame(pd.DataFrame(rows))
    probas = pipeline.predict_proba(X_batch)[:, 1]
    base_prob = float(probas[0])

    impacts = []
    for idx, feat in enumerate(features, start=1):
        delta = base_prob - float(probas[idx])
        impacts.append(
            {
                "Feature": feat,
                "Passenger Value": passenger[feat],
                "Dataset Typical": baseline[feat],
                "Impact (pp)": delta * 100.0,
            }
        )

    impact_df = pd.DataFrame(impacts)
    impact_df["Abs Impact"] = impact_df["Impact (pp)"].abs()
    impact_df = impact_df.sort_values("Abs Impact", ascending=False).reset_index(
        drop=True
    )
    return base_prob, impact_df


def compute_improvement_suggestions(
    pipeline, passenger: dict, current_prob: float
) -> pd.DataFrame:
    """Identify which low service ratings (<=3) would most boost satisfaction if raised to 5."""
    candidates = [
        col for col in RATING_COLS if 1 <= int(passenger[col]) <= 3
    ]
    if not candidates:
        return pd.DataFrame()

    rows = []
    for col in candidates:
        mod = dict(passenger)
        mod[col] = 5
        rows.append(mod)

    X_batch = prepare_inference_frame(pd.DataFrame(rows))
    new_probas = pipeline.predict_proba(X_batch)[:, 1]

    suggestions = []
    for col, new_p in zip(candidates, new_probas):
        gain = (float(new_p) - current_prob) * 100.0
        if gain > 0.5:
            suggestions.append(
                {
                    "Service Factor": col,
                    "Current Rating": int(passenger[col]),
                    "If Improved to 5": f"{new_p * 100:.1f}%",
                    "Estimated Gain": f"+{gain:.1f} pp",
                    "_gain": gain,
                }
            )
    if not suggestions:
        return pd.DataFrame()
    return (
        pd.DataFrame(suggestions)
        .sort_values("_gain", ascending=False)
        .drop(columns=["_gain"])
        .head(5)
        .reset_index(drop=True)
    )


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# View 1: Interactive Prediction Form
# ---------------------------------------------------------------------------
def _apply_preset(preset_name: str) -> None:
    preset = PRESET_PROFILES[preset_name]
    for key, val in preset.items():
        st.session_state[f"pred_{key}"] = val


def _init_prediction_state() -> None:
    default = PRESET_PROFILES["Business Frequent Flyer"]
    for key, val in default.items():
        st.session_state.setdefault(f"pred_{key}", val)


def render_predictor_page() -> None:
    st.title("✈️ Interactive Satisfaction Predictor")
    st.caption(
        "Configure a passenger's profile and service ratings to predict satisfaction "
        "probability with the tuned Random Forest pipeline and inspect what drives the prediction."
    )

    _init_prediction_state()
    pipeline, load_mode = load_model()
    baseline = compute_baseline_passenger()

    # Preset buttons
    st.markdown("**Quick-fill example profiles:**")
    p_cols = st.columns(len(PRESET_PROFILES))
    for col_ui, name in zip(p_cols, PRESET_PROFILES):
        with col_ui:
            st.button(
                name,
                key=f"btn_{name}",
                width="stretch",
                on_click=_apply_preset,
                args=(name,),
            )

    st.divider()

    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        tab_trip, tab_digital, tab_onboard = st.tabs(
            ["🧳 Passenger & Flight", "📱 Pre-Flight & Digital", "💺 On-Board Experience"]
        )

        with tab_trip:
            c1, c2 = st.columns(2)
            with c1:
                st.selectbox("Class", ["Business", "Eco Plus", "Eco"], key="pred_Class")
                st.selectbox(
                    "Type of Travel",
                    ["Business travel", "Personal Travel"],
                    key="pred_Type of Travel",
                )
                st.selectbox(
                    "Customer Type",
                    ["Loyal Customer", "disloyal Customer"],
                    key="pred_Customer Type",
                )
                st.selectbox("Gender", ["Female", "Male"], key="pred_Gender")
            with c2:
                st.slider("Age", min_value=7, max_value=85, key="pred_Age")
                st.slider(
                    "Flight Distance (miles)",
                    min_value=31,
                    max_value=5000,
                    step=10,
                    key="pred_Flight Distance",
                )
                st.number_input(
                    "Arrival Delay (minutes)",
                    min_value=0,
                    max_value=1600,
                    step=5,
                    key="pred_Arrival Delay in Minutes",
                )

        with tab_digital:
            st.caption("Scale: **1** (Very Poor) to **5** (Excellent). **0** = Not Applicable (N/A).")
            d1, d2 = st.columns(2)
            digital_cols = [
                "Online boarding",
                "Inflight wifi service",
                "Ease of Online booking",
                "Departure/Arrival time convenient",
                "Gate location",
                "Checkin service",
            ]
            for i, col in enumerate(digital_cols):
                target = d1 if i % 2 == 0 else d2
                min_v = 0 if col in FLAG_MAP or col != "Baggage handling" else 1
                label = f"{col} {'(0 = N/A)' if col in FLAG_MAP else ''}".strip()
                with target:
                    st.slider(label, min_value=min_v, max_value=5, key=f"pred_{col}")

        with tab_onboard:
            st.caption("Scale: **1** (Very Poor) to **5** (Excellent). Ratings marked *(0 = N/A)* support 0.")
            o1, o2 = st.columns(2)
            onboard_cols = [
                "Inflight entertainment",
                "Seat comfort",
                "On-board service",
                "Leg room service",
                "Cleanliness",
                "Food and drink",
                "Inflight service",
                "Baggage handling",
            ]
            for i, col in enumerate(onboard_cols):
                target = o1 if i % 2 == 0 else o2
                min_v = 0 if col in FLAG_MAP else 1
                label = f"{col} {'(0 = N/A)' if col in FLAG_MAP else ''}".strip()
                with target:
                    st.slider(label, min_value=min_v, max_value=5, key=f"pred_{col}")

    passenger = {
        "Gender": st.session_state["pred_Gender"],
        "Customer Type": st.session_state["pred_Customer Type"],
        "Age": int(st.session_state["pred_Age"]),
        "Type of Travel": st.session_state["pred_Type of Travel"],
        "Class": st.session_state["pred_Class"],
        "Flight Distance": int(st.session_state["pred_Flight Distance"]),
        "Arrival Delay in Minutes": float(st.session_state["pred_Arrival Delay in Minutes"]),
        **{col: int(st.session_state[f"pred_{col}"]) for col in RATING_COLS},
    }

    prob_satisfied, drivers_df = compute_local_drivers(pipeline, passenger, baseline)
    is_satisfied = prob_satisfied >= 0.5
    confidence = prob_satisfied if is_satisfied else (1.0 - prob_satisfied)

    with right_col:
        st.subheader("Prediction Result")
        card_cls = "verdict-satisfied" if is_satisfied else "verdict-dissatisfied"
        verdict_txt = "Satisfied" if is_satisfied else "Neutral or Dissatisfied"
        verdict_icon = "✅" if is_satisfied else "⚠️"
        st.markdown(
            f"""
            <div class="verdict-card {card_cls}">
                <p class="verdict-title">{verdict_icon} {verdict_txt}</p>
                <p class="verdict-sub">
                    Predicted probability of satisfaction: <strong>{prob_satisfied * 100:.1f}%</strong>
                    &nbsp;·&nbsp; Model confidence: <strong>{confidence * 100:.1f}%</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(float(np.clip(prob_satisfied, 0.0, 1.0)))

        m1, m2, m3 = st.columns(3)
        m1.metric("Satisfied Prob.", f"{prob_satisfied * 100:.1f}%")
        m2.metric("Dissatisfied Prob.", f"{(1 - prob_satisfied) * 100:.1f}%")
        active_ratings = [passenger[c] for c in RATING_COLS if passenger[c] > 0]
        avg_r = float(np.mean(active_ratings)) if active_ratings else 0.0
        m3.metric("Avg. Service Rating", f"{avg_r:.2f} / 5")

        if passenger["Inflight wifi service"] == 0:
            st.info(
                "Note: **Inflight wifi service = 0 (N/A)** triggers the `wifi_na` flag. "
                "In the training survey, 99.7% of passengers who marked wifi as N/A were satisfied."
            )

        st.markdown("#### Key Drivers for This Passenger")
        st.caption(
            "Probability shift (percentage points) attributable to each feature relative to a typical passenger."
        )

        top_drivers = drivers_df.head(8).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        bar_colors = [TEAL if v >= 0 else CORAL for v in top_drivers["Impact (pp)"]]
        labels = [
            f"{row['Feature']} ({row['Passenger Value']})"
            for _, row in top_drivers.iterrows()
        ]
        bars = ax.barh(labels, top_drivers["Impact (pp)"], color=bar_colors, height=0.65)
        ax.axvline(0, color="#334155", linewidth=1.0)
        ax.set_xlabel("Impact on Satisfaction Probability (percentage points)")
        style_axes(ax)
        for bar, val in zip(bars, top_drivers["Impact (pp)"]):
            offset = 0.6 if val >= 0 else -0.6
            ha = "left" if val >= 0 else "right"
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.1f} pp",
                va="center",
                ha=ha,
                fontsize=8.5,
                color="#1E293B",
            )
        max_abs = max(float(top_drivers["Impact (pp)"].abs().max()), 5.0)
        ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        # Actionable counterfactual tips when probability isn't already near ceiling
        if prob_satisfied < 0.90:
            suggestions = compute_improvement_suggestions(
                pipeline, passenger, prob_satisfied
            )
            if not suggestions.empty:
                st.markdown("#### Highest-Leverage Service Improvements")
                st.dataframe(suggestions, width="stretch", hide_index=True)

        if load_mode == "trained_live":
            st.caption("Model trained live in-session as a version-compatibility fallback.")


# ---------------------------------------------------------------------------
# View 2: Model Performance & Comparison Dashboard
# ---------------------------------------------------------------------------
def render_performance_page() -> None:
    st.title("📊 Model Performance & Comparison Dashboard")
    st.caption(
        "Side-by-side comparison of all five classification pipelines evaluated with "
        "5-fold Stratified Cross-Validation and held-out test data (25,976 passengers)."
    )

    metrics = load_metrics()
    if metrics is None:
        st.error(
            "Evaluation artifact `artifacts/model_metrics.json` not found. "
            "Run `python train_model.py` to generate model metrics."
        )
        return

    meta = metrics["metadata"]
    models_data = metrics["models"]
    best_name = meta["best_model"]
    best = models_data[best_name]

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Best Model", "RF (Tuned)")
    k2.metric("Test Accuracy", f"{best['test_accuracy'] * 100:.2f}%")
    k3.metric("Test F1 Score", f"{best['test_f1']:.4f}")
    k4.metric("Test ROC-AUC", f"{best['test_roc_auc']:.4f}")
    k5.metric("OOB Accuracy", f"{best.get('oob_score', 0) * 100:.2f}%")

    st.divider()

    # Build summary table
    rows = []
    for name, m in models_data.items():
        rows.append(
            {
                "Model": name,
                "Train Acc": m.get("train_accuracy"),
                "CV Acc": m.get("cv_accuracy"),
                "CV F1": m.get("cv_f1"),
                "CV ROC-AUC": m.get("cv_roc_auc"),
                "Test Acc": m["test_accuracy"],
                "Test Precision": m["test_precision"],
                "Test Recall": m["test_recall"],
                "Test F1": m["test_f1"],
                "Test ROC-AUC": m["test_roc_auc"],
                "Test PR-AUC": m["test_pr_auc"],
                "Train–CV Gap": m.get("train_cv_gap"),
            }
        )
    comp_df = pd.DataFrame(rows)

    st.subheader("1. Default vs. Tuned Model Comparison")
    st.dataframe(
        comp_df.style.format(
            {col: "{:.4f}" for col in comp_df.columns if col != "Model"},
            na_rep="—",
        ).highlight_max(
            subset=["CV Acc", "CV F1", "CV ROC-AUC", "Test Acc", "Test F1", "Test ROC-AUC", "Test PR-AUC"],
            color="#DCFCE7",
        ),
        width="stretch",
        hide_index=True,
    )

    col_bar, col_notes = st.columns([1.4, 1.0], gap="large")
    with col_bar:
        metric_choice = st.selectbox(
            "Compare models by metric:",
            ["Test ROC-AUC", "Test Acc", "Test F1", "Test PR-AUC", "CV ROC-AUC", "Train–CV Gap"],
            index=0,
        )
        plot_df = comp_df[["Model", metric_choice]].dropna().sort_values(
            metric_choice, ascending=(metric_choice == "Train–CV Gap")
        )
        fig, ax = plt.subplots(figsize=(7, 3.6))
        colors = [MODEL_COLORS.get(m, NAVY) for m in plot_df["Model"]]
        bars = ax.barh(plot_df["Model"], plot_df[metric_choice], color=colors, height=0.58)
        style_axes(ax)
        ax.set_xlabel(metric_choice)
        if metric_choice != "Train–CV Gap":
            min_v = max(0.0, float(plot_df[metric_choice].min()) - 0.04)
            ax.set_xlim(min_v, min(1.015, float(plot_df[metric_choice].max()) + 0.02))
        else:
            ax.axvline(0, color="#334155", linewidth=0.8)
            ax.set_xlim(
                min(-0.005, float(plot_df[metric_choice].min()) - 0.005),
                float(plot_df[metric_choice].max()) + 0.012,
            )
        for bar, val in zip(bars, plot_df[metric_choice]):
            ax.text(
                val + 0.0015,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#0F172A",
            )
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with col_notes:
        st.markdown("#### Key Takeaways")
        dt_def = models_data["Decision Tree"]
        dt_tun = models_data["Decision Tree (Tuned)"]
        st.markdown(
            f"""
            - **Linear Baseline Plateau:** Logistic Regression reaches **90.2% test accuracy**
              with near-zero Train–CV gap, confirming high bias (non-linear interactions in
              service ratings & class cannot be separated by a single hyperplane).
            - **Pruning Impact on Decision Tree:** Tuning cut tree complexity from
              **{dt_def.get('tree_leaves', 3982):,} leaves (depth {dt_def.get('tree_depth', 35)})**
              down to **{dt_tun.get('tree_leaves', 417):,} leaves (depth {dt_tun.get('tree_depth', 18)})**,
              reducing the Train–CV gap from **{dt_def.get('train_cv_gap', 0.055):.4f}**
              to **{dt_tun.get('train_cv_gap', 0.004):.4f}** and boosting Test ROC-AUC from
              **{dt_def['test_roc_auc']:.4f}** to **{dt_tun['test_roc_auc']:.4f}**.
            - **Winning Model:** Random Forest (Tuned) achieves the strongest test performance
              across every metric (**{best['test_accuracy']*100:.2f}% accuracy**,
              **{best['test_roc_auc']:.4f} ROC-AUC**, **{best['test_pr_auc']:.4f} PR-AUC**).
            """
        )

    st.divider()

    # Combined ROC & Precision-Recall Curves
    st.subheader("2. Combined ROC & Precision–Recall Curves")
    selected_models = st.multiselect(
        "Models to overlay:",
        list(models_data.keys()),
        default=list(models_data.keys()),
    )

    if selected_models:
        c_roc, c_pr = st.columns(2, gap="large")
        with c_roc:
            fig, ax = plt.subplots(figsize=(6.2, 4.5))
            for name in selected_models:
                m = models_data[name]
                lw = 2.6 if name == best_name else 1.7
                ls = "-" if "Tuned" in name or name == "Logistic Regression" else "--"
                ax.plot(
                    m["roc_curve"]["fpr"],
                    m["roc_curve"]["tpr"],
                    label=f"{name} (AUC = {m['test_roc_auc']:.4f})",
                    color=MODEL_COLORS.get(name, NAVY),
                    linewidth=lw,
                    linestyle=ls,
                )
            ax.plot([0, 1], [0, 1], "k:", alpha=0.45, label="Random Classifier")
            ax.set_title("ROC Curve (Test Set)", fontweight="bold")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.grid(True, linestyle="--", alpha=0.25)
            ax.legend(loc="lower right", fontsize=8.5, frameon=True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with c_pr:
            fig, ax = plt.subplots(figsize=(6.2, 4.5))
            for name in selected_models:
                m = models_data[name]
                lw = 2.6 if name == best_name else 1.7
                ls = "-" if "Tuned" in name or name == "Logistic Regression" else "--"
                ax.plot(
                    m["pr_curve"]["recall"],
                    m["pr_curve"]["precision"],
                    label=f"{name} (AP = {m['test_pr_auc']:.4f})",
                    color=MODEL_COLORS.get(name, NAVY),
                    linewidth=lw,
                    linestyle=ls,
                )
            pos_rate = meta["positive_rate_test"]
            ax.axhline(
                pos_rate,
                color="black",
                linestyle=":",
                alpha=0.45,
                label=f"Baseline Positive Rate ({pos_rate:.2f})",
            )
            ax.set_title("Precision–Recall Curve (Test Set)", fontweight="bold")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_ylim(0.4, 1.02)
            ax.grid(True, linestyle="--", alpha=0.25)
            ax.legend(loc="lower left", fontsize=8.5, frameon=True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    st.divider()

    # Confusion Matrix + Feature Importance
    st.subheader("3. Confusion Matrix & Global Feature Importance")
    cm_col, fi_col = st.columns([1.0, 1.25], gap="large")

    with cm_col:
        cm_model = st.selectbox(
            "Inspect confusion matrix for:",
            list(models_data.keys()),
            index=list(models_data.keys()).index(best_name),
        )
        cm = np.array(models_data[cm_model]["confusion_matrix"])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.array(
            [
                [f"{cm[r, c]:,}\n({cm_pct[r, c]:.1f}%)" for c in range(2)]
                for r in range(2)
            ]
        )

        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Neutral / Dissatisfied", "Satisfied"],
            yticklabels=["Neutral / Dissatisfied", "Satisfied"],
            linewidths=1.0,
            ax=ax,
        )
        ax.set_xlabel("Predicted Label", fontweight="bold")
        ax.set_ylabel("True Label", fontweight="bold")
        ax.set_title(f"{cm_model} — Test Set", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        tn, fp, fn, tp = cm.ravel()
        st.caption(
            f"True Negatives: **{tn:,}** · False Positives: **{fp:,}** · "
            f"False Negatives: **{fn:,}** · True Positives: **{tp:,}**"
        )

    with fi_col:
        fc1, fc2 = st.columns([1.4, 1.0])
        with fc1:
            imp_type = st.radio(
                "Importance method (Random Forest Tuned):",
                ["Permutation Importance (Test ROC-AUC)", "Impurity Importance (MDI)"],
                horizontal=True,
            )
        with fc2:
            top_n = st.slider("Top features", min_value=5, max_value=20, value=12)

        if imp_type.startswith("Permutation"):
            fi_df = pd.DataFrame(metrics["feature_importance_permutation"]).head(top_n).iloc[::-1]
            fig, ax = plt.subplots(figsize=(6.8, 4.6))
            ax.barh(
                fi_df["feature"],
                fi_df["importance_mean"],
                xerr=fi_df["importance_std"],
                color=TEAL,
                ecolor="#334155",
                capsize=3,
                height=0.65,
            )
            ax.set_xlabel("Mean ROC-AUC Decrease When Shuffled")
            ax.set_title("Permutation Feature Importance (Held-Out Test Set)", fontweight="bold")
        else:
            fi_df = pd.DataFrame(metrics["feature_importance_mdi"]).head(top_n).iloc[::-1]
            fig, ax = plt.subplots(figsize=(6.8, 4.6))
            ax.barh(fi_df["feature"], fi_df["importance"], color=NAVY, height=0.65)
            ax.set_xlabel("Mean Decrease in Impurity (Normalized)")
            ax.set_title("Random Forest Feature Importance (MDI)", fontweight="bold")

        style_axes(ax)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)


# ---------------------------------------------------------------------------
# View 3: EDA / Dataset Explorer
# ---------------------------------------------------------------------------
def render_eda_page() -> None:
    st.title("🧭 EDA & Dataset Explorer")
    st.caption(
        "Interactively explore passenger segments, service ratings, distributions, "
        "and correlations on the cleaned Airline Passenger Satisfaction training set."
    )

    df = load_train_data()

    # Global Filter Bar
    with st.expander("🔍 Filter Dataset", expanded=True):
        f1, f2, f3, f4, f5 = st.columns([1.1, 1.1, 1.1, 0.9, 1.3])
        with f1:
            sel_class = st.multiselect(
                "Class",
                sorted(df["Class"].unique()),
                default=sorted(df["Class"].unique()),
            )
        with f2:
            sel_travel = st.multiselect(
                "Type of Travel",
                sorted(df["Type of Travel"].unique()),
                default=sorted(df["Type of Travel"].unique()),
            )
        with f3:
            sel_cust = st.multiselect(
                "Customer Type",
                sorted(df["Customer Type"].unique()),
                default=sorted(df["Customer Type"].unique()),
            )
        with f4:
            sel_gender = st.multiselect(
                "Gender",
                sorted(df["Gender"].unique()),
                default=sorted(df["Gender"].unique()),
            )
        with f5:
            age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
            sel_age = st.slider("Age Range", age_min, age_max, (age_min, age_max))

    filtered = df[
        df["Class"].isin(sel_class)
        & df["Type of Travel"].isin(sel_travel)
        & df["Customer Type"].isin(sel_cust)
        & df["Gender"].isin(sel_gender)
        & df["Age"].between(sel_age[0], sel_age[1])
    ]

    if filtered.empty:
        st.warning("No passengers match the selected filters. Broaden at least one filter.")
        return

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Passengers", f"{len(filtered):,}", f"{len(filtered)/len(df)*100:.1f}% of train")
    sat_rate = filtered["satisfied_flag"].mean() * 100
    k2.metric("Satisfaction Rate", f"{sat_rate:.1f}%")
    k3.metric("Median Distance", f"{filtered['Flight Distance'].median():,.0f} mi")
    k4.metric("Median Arrival Delay", f"{filtered['Arrival Delay in Minutes'].median():.0f} min")
    k5.metric("Avg. Service Score", f"{filtered[RATING_COLS].mean().mean():.2f} / 5")

    tab_seg, tab_rate, tab_dist, tab_raw = st.tabs(
        [
            "👥 Segments & Demographics",
            "⭐ Service Ratings Impact",
            "📈 Distributions & Correlations",
            "📋 Sample Data",
        ]
    )

    with tab_seg:
        c1, c2 = st.columns(2, gap="large")
        seg_cols = [
            ("Class", c1),
            ("Type of Travel", c2),
            ("Customer Type", c1),
            ("Gender", c2),
        ]
        for col, target_col in seg_cols:
            with target_col:
                summary = (
                    filtered.groupby(col)["satisfied_flag"]
                    .agg(["mean", "count"])
                    .reset_index()
                    .sort_values("mean", ascending=True)
                )
                summary["pct"] = summary["mean"] * 100
                fig, ax = plt.subplots(figsize=(6, 3.0))
                bars = ax.barh(summary[col], summary["pct"], color=NAVY, height=0.55)
                ax.set_xlim(0, 105)
                ax.set_xlabel("% Satisfied")
                ax.set_title(f"Satisfaction Rate by {col}", fontweight="bold")
                style_axes(ax)
                for bar, (_, r) in zip(bars, summary.iterrows()):
                    ax.text(
                        r["pct"] + 1.5,
                        bar.get_y() + bar.get_height() / 2,
                        f"{r['pct']:.1f}% (n={int(r['count']):,})",
                        va="center",
                        fontsize=8.5,
                    )
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    with tab_rate:
        col_gap, col_drill = st.columns([1.3, 1.0], gap="large")
        with col_gap:
            means = filtered.groupby("satisfaction")[RATING_COLS].mean().T
            if "satisfied" in means.columns and "neutral or dissatisfied" in means.columns:
                means["gap"] = means["satisfied"] - means["neutral or dissatisfied"]
                means = means.sort_values("gap", ascending=True)

                fig, ax = plt.subplots(figsize=(7, 5.6))
                y = np.arange(len(means))
                h = 0.36
                ax.barh(
                    y + h / 2,
                    means["satisfied"],
                    height=h,
                    label="Satisfied",
                    color=TEAL,
                )
                ax.barh(
                    y - h / 2,
                    means["neutral or dissatisfied"],
                    height=h,
                    label="Neutral / Dissatisfied",
                    color="#94A3B8",
                )
                ax.set_yticks(y)
                ax.set_yticklabels(means.index)
                ax.set_xlim(0, 5.3)
                ax.set_xlabel("Average Rating (0–5)")
                ax.set_title("Average Service Ratings by Satisfaction (Sorted by Gap)", fontweight="bold")
                ax.legend(loc="lower right", frameon=True)
                style_axes(ax)
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)
            else:
                st.info("Current filter contains only one satisfaction class.")

        with col_drill:
            chosen_rating = st.selectbox(
                "Inspect satisfaction rate by rating value:",
                RATING_COLS,
                index=RATING_COLS.index("Online boarding"),
            )
            by_score = (
                filtered.groupby(chosen_rating)["satisfied_flag"]
                .agg(["mean", "count"])
                .reset_index()
            )
            by_score["pct"] = by_score["mean"] * 100

            fig, ax = plt.subplots(figsize=(5.5, 4.0))
            colors = [AMBER if s == 0 else NAVY for s in by_score[chosen_rating]]
            bars = ax.bar(
                by_score[chosen_rating].astype(str),
                by_score["pct"],
                color=colors,
                width=0.6,
            )
            ax.set_ylim(0, 112)
            ax.set_xlabel("Rating (0 = Not Applicable)")
            ax.set_ylabel("% Satisfied")
            ax.set_title(f"{chosen_rating}: % Satisfied per Score", fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            ax.set_axisbelow(True)
            for bar, (_, r) in zip(bars, by_score.iterrows()):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    r["pct"] + 2,
                    f"{r['pct']:.1f}%\n({int(r['count']):,})",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            if chosen_rating in FLAG_MAP:
                st.caption(
                    f"Amber bar (`0`) represents *Not Applicable* responses, captured by the "
                    f"`{FLAG_MAP[chosen_rating]}` indicator flag in preprocessing."
                )

    with tab_dist:
        d1, d2 = st.columns([1.0, 1.2], gap="large")
        with d1:
            num_choice = st.selectbox(
                "Numerical feature distribution:",
                ["Age", "Flight Distance", "Arrival Delay in Minutes"],
            )
            plot_data = filtered[[num_choice, "satisfaction"]].copy()
            if num_choice == "Arrival Delay in Minutes":
                cap = float(plot_data[num_choice].quantile(0.97))
                plot_data = plot_data[plot_data[num_choice] <= max(cap, 60)]
                st.caption(f"Trimmed at 97th percentile (≤ {max(cap, 60):.0f} min) for readability.")

            fig, ax = plt.subplots(figsize=(6.0, 4.3))
            sns.histplot(
                data=plot_data,
                x=num_choice,
                hue="satisfaction",
                bins=30,
                stat="density",
                common_norm=False,
                alpha=0.45,
                palette={"satisfied": TEAL, "neutral or dissatisfied": CORAL},
                ax=ax,
            )
            ax.set_title(f"{num_choice} Distribution by Satisfaction", fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with d2:
            corr_cols = [
                "satisfied_flag",
                "Online boarding",
                "Inflight entertainment",
                "Seat comfort",
                "On-board service",
                "Leg room service",
                "Cleanliness",
                "Inflight wifi service",
                "Flight Distance",
                "Age",
                "Arrival Delay in Minutes",
            ]
            corr = filtered[corr_cols].corr()
            corr = corr.rename(
                index={"satisfied_flag": "Satisfied (target)"},
                columns={"satisfied_flag": "Satisfied (target)"},
            )
            fig, ax = plt.subplots(figsize=(7.0, 5.2))
            sns.heatmap(
                corr,
                annot=True,
                fmt=".2f",
                cmap="RdBu_r",
                center=0,
                vmin=-1,
                vmax=1,
                annot_kws={"size": 7.5},
                linewidths=0.4,
                ax=ax,
            )
            ax.set_title("Correlation Matrix (Key Features & Target)", fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with tab_raw:
        st.markdown(f"Showing first 200 of **{len(filtered):,}** filtered rows:")
        display_cols = [
            "Gender",
            "Customer Type",
            "Age",
            "Type of Travel",
            "Class",
            "Flight Distance",
            "Online boarding",
            "Inflight wifi service",
            "Seat comfort",
            "Inflight entertainment",
            "Arrival Delay in Minutes",
            "satisfaction",
        ]
        st.dataframe(filtered[display_cols].head(200), width="stretch")


# ---------------------------------------------------------------------------
# Sidebar & Router
# ---------------------------------------------------------------------------
def main() -> None:
    with st.sidebar:
        st.markdown("## ✈️ Airline Satisfaction")
        st.caption("DHBW Mosbach · Machine Learning Project")
        st.divider()

        page = st.radio(
            "Navigation",
            [
                "🔮 Satisfaction Predictor",
                "📊 Model Performance",
                "🧭 EDA Explorer",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        metrics = load_metrics()
        if metrics:
            meta = metrics["metadata"]
            best = metrics["models"][meta["best_model"]]
            st.markdown("**Production Model**")
            st.markdown(
                f"- `{meta['best_model']}`\n"
                f"- Test Accuracy: **{best['test_accuracy'] * 100:.2f}%**\n"
                f"- Test ROC-AUC: **{best['test_roc_auc']:.4f}**\n"
                f"- Train / Test: `{meta['train_rows']:,}` / `{meta['test_rows']:,}`"
            )

    if page == "🔮 Satisfaction Predictor":
        render_predictor_page()
    elif page == "📊 Model Performance":
        render_performance_page()
    else:
        render_eda_page()


if __name__ == "__main__":
    main()
