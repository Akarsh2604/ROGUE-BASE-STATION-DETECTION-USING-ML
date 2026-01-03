import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc,
)

# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Rogue Base IDS Detection",
    layout="wide",
)

st.title("📡 Rogue Base IDS Detection (MMDS Project)")


# ---------------------------------------------------------
# Load dataset
# ---------------------------------------------------------
@st.cache_data(show_spinner=True)
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Ensure ground-truth column is boolean, even if saved as "TRUE"/"FALSE" strings
    if "is_rogue_ground_truth" in df.columns:
        if df["is_rogue_ground_truth"].dtype == object:
            df["is_rogue_ground_truth"] = (
                df["is_rogue_ground_truth"]
                .astype(str)
                .str.lower()
                .map({"true": True, "false": False})
            )
        df["is_rogue_ground_truth"] = df["is_rogue_ground_truth"].astype(bool)
    else:
        st.warning(
            "Column 'is_rogue_ground_truth' not found in dataset. "
            "Metrics vs ground truth will be disabled."
        )

    return df


# Sidebar: dataset path
st.sidebar.header("📁 Dataset")
data_path = st.sidebar.text_input(
    "CSV file path",
    value="mobile_towers_500k.csv",
    help="Path to your dataset CSV (relative to this script).",
)

try:
    df = load_data(data_path)
except FileNotFoundError:
    st.error(f"❌ Could not find dataset at: {data_path}")
    st.stop()

st.success(f"✅ Loaded dataset with **{len(df):,}** rows")

# ---------------------------------------------------------
# Sidebar: Isolation Forest & train/test controls
# ---------------------------------------------------------
st.sidebar.header("⚙️ Isolation Forest Settings")

test_size = st.sidebar.slider(
    "Test size (fraction of dataset)",
    min_value=0.1,
    max_value=0.5,
    value=0.3,
    step=0.05,
    help="Fraction of data reserved for testing/evaluation.",
)

contamination = st.sidebar.slider(
    "contamination (expected anomaly rate)",
    min_value=0.001,
    max_value=0.05,
    value=0.01,
    step=0.001,
    format="%.3f",
    help="Approximate proportion of towers to flag as anomalous.",
)

n_estimators = st.sidebar.slider(
    "n_estimators (number of trees)",
    min_value=50,
    max_value=500,
    value=200,
    step=50,
)

max_samples_frac = st.sidebar.slider(
    "max_samples (fraction of dataset per tree)",
    min_value=0.1,
    max_value=1.0,
    value=0.3,
    step=0.05,
    help="Fraction of dataset to use to train each tree.",
)

max_features_frac = st.sidebar.slider(
    "max_features (fraction of features per split)",
    min_value=0.2,
    max_value=1.0,
    value=1.0,
    step=0.1,
)

bootstrap = st.sidebar.checkbox(
    "bootstrap (sample with replacement)",
    value=False,
)

random_state = st.sidebar.number_input(
    "random_state",
    min_value=0,
    max_value=10_000,
    value=42,
    step=1,
)

st.sidebar.header("🗺 Map Controls")
max_points_on_map = st.sidebar.slider(
    "Max towers to plot on map",
    min_value=1_000,
    max_value=50_000,
    value=10_000,
    step=1_000,
    help="For performance, only a sample of towers is shown on the map.",
)

show_only_suspicious_on_map = st.sidebar.checkbox(
    "Show only suspicious towers on map",
    value=False,
)

# ---------------------------------------------------------
# Prepare features and train/test split
# ---------------------------------------------------------
feature_cols = [
    "signal_strength_dbm",
    "traffic_load_mbps",
    "handover_fail_rate",
    "dropped_call_rate",
    "avg_latency_ms",
    "roaming_ratio",
]

missing_cols = [c for c in feature_cols if c not in df.columns]
if missing_cols:
    st.error(f"❌ Missing required feature columns: {missing_cols}")
    st.stop()

X = df[feature_cols].copy()

has_ground_truth = "is_rogue_ground_truth" in df.columns
y_true = df["is_rogue_ground_truth"].astype(int) if has_ground_truth else None

if has_ground_truth:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_true,
        test_size=test_size,
        random_state=random_state,
        stratify=y_true,
    )
else:
    X_train, X_test, y_train, y_test = X, None, None, None

# ---------------------------------------------------------
# Train Isolation Forest
# ---------------------------------------------------------
with st.spinner("Training Isolation Forest..."):
    model = IsolationForest(
        n_estimators=int(n_estimators),
        max_samples=max_samples_frac,
        contamination=contamination,
        max_features=max_features_frac,
        bootstrap=bootstrap,
        random_state=int(random_state),
        n_jobs=-1,
    )
    model.fit(X_train)

    # Predict on full dataset for visualization
    preds_all = model.predict(X)
    scores_all = -model.decision_function(X)  # higher = more anomalous

df["anomaly_score"] = scores_all
df["is_suspicious"] = preds_all == -1

# ---------------------------------------------------------
# Top-level metrics
# ---------------------------------------------------------
st.markdown("## 📊 Summary Metrics")

col1, col2, col3, col4 = st.columns(4)

total_towers = len(df)
total_suspicious = int(df["is_suspicious"].sum())
total_ground_truth_rogue = int(df["is_rogue_ground_truth"].sum()) if has_ground_truth else 0
detected_true_rogue = int(((df["is_suspicious"]) & (df["is_rogue_ground_truth"])).sum()) if has_ground_truth else 0

with col1:
    st.metric("Total towers", f"{total_towers:,}")

with col2:
    st.metric(
        "Flagged as suspicious",
        f"{total_suspicious:,}",
        f"{(total_suspicious / total_towers) * 100:.2f}%",
    )

if has_ground_truth:
    with col3:
        st.metric(
            "Ground-truth rogue towers",
            f"{total_ground_truth_rogue:,}",
            f"{(total_ground_truth_rogue / total_towers) * 100:.2f}%",
        )

    recall_all = (detected_true_rogue / total_ground_truth_rogue * 100) if total_ground_truth_rogue > 0 else 0.0
    with col4:
        st.metric("Overall Recall (rogues)", f"{recall_all:.2f}%")
else:
    with col3:
        st.write("Ground truth not available")
    with col4:
        st.write("—")

# ---------------------------------------------------------
# Tabs for visual sections
# ---------------------------------------------------------
tab_eval, tab_map, tab_dist, tab_scatter = st.tabs(
    ["📈 Evaluation & Curves", "🗺 Map", "📊 Distributions", "🧩 Feature Relationships"]
)

# ---------------------------------------------------------
# Evaluation & Curves tab
# ---------------------------------------------------------
with tab_eval:
    st.subheader("Model Evaluation (Test Set)")

    if has_ground_truth:
        preds_test = model.predict(X_test)
        y_pred_test = (preds_test == -1).astype(int)

        precision = precision_score(y_test, y_pred_test, zero_division=0)
        recall = recall_score(y_test, y_pred_test, zero_division=0)
        f1 = f1_score(y_test, y_pred_test, zero_division=0)

        cm = confusion_matrix(y_test, y_pred_test, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Precision (Rogue)", f"{precision:.3f}")
        with c2:
            st.metric("Recall (Rogue)", f"{recall:.3f}")
        with c3:
            st.metric("F1-score (Rogue)", f"{f1:.3f}")

        st.markdown("#### Confusion Matrix (Test Set)")

        # Confusion matrix heatmap
        fig_cm, ax_cm = plt.subplots()
        im = ax_cm.imshow(cm)
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred Normal (0)", "Pred Rogue (1)"], rotation=45, ha="right")
        ax_cm.set_yticklabels(["Actual Normal (0)", "Actual Rogue (1)"])
        for (i, j), v in np.ndenumerate(cm):
            ax_cm.text(j, i, f"{v}", ha="center", va="center")
        ax_cm.set_title("Confusion Matrix Heatmap")
        fig_cm.colorbar(im)
        st.pyplot(fig_cm)

        # ROC and PR curves on test set
        st.markdown("#### ROC & Precision–Recall Curves (Test Set)")
        # Decision function scores for ROC/PR
        scores_test = -model.decision_function(X_test)

        fpr, tpr, _ = roc_curve(y_test, scores_test)
        precs, recs, _ = precision_recall_curve(y_test, scores_test)
        roc_auc = auc(fpr, tpr)
        pr_auc = auc(recs, precs)

        c_roc, c_pr = st.columns(2)

        with c_roc:
            fig_roc, ax_roc = plt.subplots()
            ax_roc.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
            ax_roc.plot([0, 1], [0, 1], linestyle="--")
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.set_title("ROC Curve (Rogue class)")
            ax_roc.legend()
            st.pyplot(fig_roc)

        with c_pr:
            fig_pr, ax_pr = plt.subplots()
            ax_pr.plot(recs, precs, label=f"AUC = {pr_auc:.3f}")
            ax_pr.set_xlabel("Recall")
            ax_pr.set_ylabel("Precision")
            ax_pr.set_title("Precision–Recall Curve (Rogue class)")
            ax_pr.legend()
            st.pyplot(fig_pr)

    else:
        st.info("Ground-truth labels not found. Evaluation metrics and curves are disabled.")

    st.markdown("#### Anomaly Score Distribution")
    fig_sc, ax_sc = plt.subplots()
    ax_sc.hist(
        df.loc[~df["is_suspicious"], "anomaly_score"],
        bins=50,
        alpha=0.7,
        label="Normal",
    )
    ax_sc.hist(
        df.loc[df["is_suspicious"], "anomaly_score"],
        bins=50,
        alpha=0.7,
        label="Suspicious",
    )
    ax_sc.set_xlabel("Anomaly score (higher = more suspicious)")
    ax_sc.set_ylabel("Count")
    ax_sc.legend()
    st.pyplot(fig_sc)

# ---------------------------------------------------------
# Map tab
# ---------------------------------------------------------
with tab_map:
    st.subheader("Rogue / Suspicious Towers Map")

    if show_only_suspicious_on_map:
        df_map = df[df["is_suspicious"]].copy()
    else:
        df_map = df.copy()

    if len(df_map) > max_points_on_map:
        df_map = df_map.sample(max_points_on_map, random_state=random_state)

    st.caption(
        f"Showing **{len(df_map):,}** towers on the map "
        f"(sampled from full dataset for visualization)."
    )

    df_normals = df_map[~df_map["is_suspicious"]].copy()
    df_suspicious = df_map[df_map["is_suspicious"]].copy()

    if not df_map.empty:
        mid_lat = df_map["latitude"].mean()
        mid_lon = df_map["longitude"].mean()
    else:
        mid_lat, mid_lon = 0.0, 0.0

    layers = []

    # Blue = normal towers
    if not df_normals.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=df_normals,
                get_position="[longitude, latitude]",
                get_radius=30,
                get_fill_color=[0, 0, 255, 160],  # blue
                pickable=True,
            )
        )

    # Red = suspicious towers
    if not df_suspicious.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=df_suspicious,
                get_position="[longitude, latitude]",
                get_radius=60,
                get_fill_color=[255, 0, 0, 200],  # red
                pickable=True,
            )
        )

    deck = pdk.Deck(
        map_style=None,
        initial_view_state=pdk.ViewState(
            latitude=mid_lat,
            longitude=mid_lon,
            zoom=9,
            pitch=40,
        ),
        layers=layers,
        tooltip={
            "html": (
                "<b>Tower ID:</b> {tower_id}<br/>"
                "<b>Suspicious:</b> {is_suspicious}<br/>"
                "<b>Signal (dBm):</b> {signal_strength_dbm}<br/>"
                "<b>Traffic (Mbps):</b> {traffic_load_mbps}<br/>"
                "<b>Rogue Truth:</b> {is_rogue_ground_truth}"
            ),
            "style": {"backgroundColor": "black", "color": "white"},
        },
    )

    st.pydeck_chart(deck)

# ---------------------------------------------------------
# Distributions tab
# ---------------------------------------------------------
with tab_dist:
    st.subheader("Feature Distributions")

    feature = st.selectbox("Select feature to explore", feature_cols)
    c_all, c_split = st.columns(2)

    with c_all:
        st.markdown(f"**Overall distribution of `{feature}`**")
        fig, ax = plt.subplots()
        ax.hist(df[feature], bins=50)
        ax.set_xlabel(feature)
        ax.set_ylabel("Count")
        st.pyplot(fig)

    with c_split:
        st.markdown(f"**`{feature}`: Normal vs Suspicious**")
        fig2, ax2 = plt.subplots()
        ax2.hist(
            df.loc[~df["is_suspicious"], feature],
            bins=50,
            alpha=0.7,
            label="Normal",
        )
        ax2.hist(
            df.loc[df["is_suspicious"], feature],
            bins=50,
            alpha=0.7,
            label="Suspicious",
        )
        ax2.set_xlabel(feature)
        ax2.set_ylabel("Count")
        ax2.legend()
        st.pyplot(fig2)

# ---------------------------------------------------------
# Feature relationships tab
# ---------------------------------------------------------
with tab_scatter:
    st.subheader("Feature Relationships (2D Scatter)")

    x_feat = st.selectbox("X-axis feature", feature_cols, index=1)
    y_feat = st.selectbox("Y-axis feature", feature_cols, index=3)

    # For speed, sample a subset
    scatter_sample = df.sample(
        min(20_000, len(df)), random_state=random_state
    ).copy()

    fig_rel, ax_rel = plt.subplots()
    ax_rel.scatter(
        scatter_sample.loc[~scatter_sample["is_suspicious"], x_feat],
        scatter_sample.loc[~scatter_sample["is_suspicious"], y_feat],
        s=5,
        alpha=0.4,
        label="Normal",
    )
    ax_rel.scatter(
        scatter_sample.loc[scatter_sample["is_suspicious"], x_feat],
        scatter_sample.loc[scatter_sample["is_suspicious"], y_feat],
        s=5,
        alpha=0.9,
        label="Suspicious",
    )
    ax_rel.set_xlabel(x_feat)
    ax_rel.set_ylabel(y_feat)
    ax_rel.legend()
    st.pyplot(fig_rel)

# ---------------------------------------------------------
# Top suspicious towers & download
# ---------------------------------------------------------
st.markdown("## 🔎 Top Most Suspicious Towers")

top_k = st.slider("Number of top suspicious towers to show", 10, 200, 50, 10)

top_suspicious = (
    df.sort_values("anomaly_score", ascending=False)
    .head(top_k)
    .reset_index(drop=True)
)

st.dataframe(
    top_suspicious[
        [
            "tower_id",
            "latitude",
            "longitude",
            "anomaly_score",
            "is_suspicious",
            "is_rogue_ground_truth",
            "signal_strength_dbm",
            "traffic_load_mbps",
            "handover_fail_rate",
            "dropped_call_rate",
            "avg_latency_ms",
            "roaming_ratio",
        ]
    ],
    use_container_width=True,
)

st.markdown("## ⬇️ Download Labeled Dataset")
csv_out = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download CSV with anomaly scores & flags",
    data=csv_out,
    file_name="rogue_ids_labeled_output.csv",
    mime="text/csv",
)
