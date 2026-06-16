# ─────────────────────────────────────────────────────────────────────────────
# Mountain Ecosystem Health Classifier — SDG 15.4.2
# PES University | SRN: PES1PG25CA034 | Ayush Singh
# Streamlit app — loads saved K-Means model and scaler, predicts health label
# ─────────────────────────────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mountain Ecosystem Health — SDG 15.4.2",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS styling ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title { font-size:2.2rem; font-weight:700; color:#1a6b3c; margin-bottom:0.2rem; }
    .subtitle   { font-size:1rem; color:#555; margin-bottom:1.5rem; }
    .sdg-badge  { background:#2d7d46; color:white; padding:4px 10px; border-radius:12px;
                  font-size:0.85rem; font-weight:600; display:inline-block; margin-bottom:1rem; }
    .metric-card { background:#f0f7f4; border-left:4px solid #2d7d46; padding:12px 16px;
                   border-radius:6px; margin-bottom:10px; }
    .label-healthy    { background:#27ae60; color:white; padding:6px 14px; border-radius:20px;
                        font-weight:700; font-size:1.1rem; display:inline-block; }
    .label-moderate   { background:#2980b9; color:white; padding:6px 14px; border-radius:20px;
                        font-weight:700; font-size:1.1rem; display:inline-block; }
    .label-vulnerable { background:#e67e22; color:white; padding:6px 14px; border-radius:20px;
                        font-weight:700; font-size:1.1rem; display:inline-block; }
    .label-critical   { background:#c0392b; color:white; padding:6px 14px; border-radius:20px;
                        font-weight:700; font-size:1.1rem; display:inline-block; }
    .action-item { padding:6px 0; border-bottom:1px solid #eee; font-size:0.95rem; }
</style>
""", unsafe_allow_html=True)

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    kmeans = joblib.load('models/kmeans_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return kmeans, scaler

@st.cache_data
def load_data():
    return pd.read_csv('models/final_clustered_data.csv')

try:
    kmeans, scaler = load_model()
    df = load_data()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Could not load model files. Make sure you run the notebook first to generate models/. Error: {e}")

# ── Recommended actions dictionary ─────────────────────────────────────────────
ACTIONS = {
    'Healthy': {
        'emoji': '✅', 'color': '#27ae60',
        'actions': [
            'Continue and expand existing conservation policies.',
            'Monitor MGCI trend annually — alert if decline exceeds 0.5%.',
            'Share best practices with neighbouring countries.',
            'Increase protected mountain area coverage.'
        ]
    },
    'Moderate': {
        'emoji': '🔵', 'color': '#2980b9',
        'actions': [
            'Investigate degradation hotspots using GIS and remote sensing.',
            'Implement targeted reforestation in declining bioclimatic belts.',
            'Strengthen land-use policies near mountain borders.',
            'Engage local communities in sustainable land management.'
        ]
    },
    'Vulnerable': {
        'emoji': '⚠️', 'color': '#e67e22',
        'actions': [
            'Declare mountain degradation a national SDG 15 priority.',
            'Restore degraded land — target reducing DGRD_PCT by 1% in 5 years.',
            'Apply green infrastructure solutions (bioengineering, terracing).',
            'Secure international funding (GEF, UNCCD, GCF) for restoration.'
        ]
    },
    'Critical': {
        'emoji': '🚨', 'color': '#c0392b',
        'actions': [
            'Immediate intervention required — escalate to national policy level.',
            'Set MGCI recovery target: +2% minimum within 5 years.',
            'Halt all non-essential land conversion in mountain zones.',
            'Deploy monthly satellite monitoring (NDVI updates).',
            'Apply for UN Mountain Partnership emergency support.'
        ]
    }
}

def get_label(cluster_id, df):
    """Get health label for a cluster id"""
    row = df[df['KMeans_Cluster'] == cluster_id]
    if not row.empty:
        return row['Health_Label'].iloc[0]
    return 'Unknown'

def predict_health(mgci, dgrd_pct, mtn_area, mgci_trend, kmeans, scaler, df):
    """Predict health label from raw feature values"""
    X = np.array([[mgci, dgrd_pct, mtn_area, mgci_trend]])
    X_scaled = scaler.transform(X)
    cluster = kmeans.predict(X_scaled)[0]
    label = get_label(cluster, df)
    return cluster, label

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏔️ About this App")
    st.markdown("""
This tool classifies countries by **mountain ecosystem health** 
based on SDG 15.4.2 indicators using K-Means clustering.

**Features used:**
- MGCI — Mountain Green Cover Index
- DGRD_PCT — Degraded mountain area (%)
- MTN_AREA — Total mountain area (km²)
- MGCI_TREND — MGCI change rate (2000–2021)

**Data source:** UN SDG Global Database / FAO
    """)
    st.divider()
    st.markdown("**Model Info**")
    if model_loaded:
        st.success("✅ K-Means (k=4) loaded")
        st.info(f"Trained on {len(df)} countries")
    st.divider()
    st.markdown("**SDG 15.4.2 Indicators**")
    st.caption("Mountain Green Cover Index (MGCI) measures the proportion of mountain area covered by green vegetation — a key indicator of mountain ecosystem health under SDG 15 Life on Land.")

# ── MAIN CONTENT ───────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🏔️ Mountain Ecosystem Health Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sdg-badge">SDG 15 — Life on Land</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">PES University · MCA Semester 2 · SRN: PES1PG25CA034 · Ayush Singh</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Predict Health Label", "🌍 Explore Country Data", "📊 Cluster Overview"])

# ─── TAB 1: PREDICT ───────────────────────────────────────────────────────────
with tab1:
    st.subheader("Classify Mountain Ecosystem Health")
    st.markdown("Enter environmental indicators for a country to predict its ecosystem health classification and get recommended actions.")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("**Enter Country Indicators**")
        country_name = st.text_input("Country Name (for reference)", placeholder="e.g. Nepal")
        mgci_input = st.slider("MGCI — Mountain Green Cover Index (%)",
                                min_value=0.0, max_value=100.0, value=77.0, step=0.5,
                                help="Proportion of mountain area covered by green vegetation")
        dgrd_pct_input = st.slider("Degraded Mountain Area (%)",
                                    min_value=0.0, max_value=15.0, value=3.5, step=0.1,
                                    help="Percentage of total mountain area that is degraded")
        mtn_area_input = st.number_input("Total Mountain Area (km²)",
                                          min_value=1.0, max_value=500000.0, value=50000.0, step=100.0,
                                          help="Total mountain area of the country in km²")
        mgci_trend_input = st.slider("MGCI Trend (annual change rate)",
                                      min_value=-5.0, max_value=2.0, value=-0.5, step=0.05,
                                      help="Annual rate of change in MGCI (negative = declining)")

        predict_btn = st.button("🔮 Predict Health Label", type="primary", use_container_width=True)

    with col2:
        if predict_btn and model_loaded:
            cluster_id, label = predict_health(
                mgci_input, dgrd_pct_input, mtn_area_input, mgci_trend_input,
                kmeans, scaler, df
            )
            action_data = ACTIONS.get(label, ACTIONS['Moderate'])
            css_class = f"label-{label.lower()}"

            st.markdown(f"**Prediction for: {country_name or 'Unnamed Country'}**")
            st.markdown(f'<div class="{css_class}">{action_data["emoji"]} {label}</div><br>', unsafe_allow_html=True)

            # Feature gauge metrics
            st.markdown("**Input Feature Summary:**")
            m1, m2 = st.columns(2)
            m1.metric("MGCI", f"{mgci_input:.1f}%", delta=f"{mgci_trend_input:+.2f}/yr")
            m2.metric("Degraded Area", f"{dgrd_pct_input:.1f}%")
            m1.metric("Mountain Area", f"{mtn_area_input:,.0f} km²")
            m2.metric("Cluster ID", f"#{cluster_id}")

            st.markdown("**Recommended Actions:**")
            for i, action in enumerate(action_data['actions'], 1):
                st.markdown(f'<div class="action-item">**{i}.** {action}</div>', unsafe_allow_html=True)
        elif predict_btn and not model_loaded:
            st.error("Model not loaded. Please run the notebook first.")
        else:
            st.info("👈 Adjust the sliders on the left and click **Predict Health Label** to classify.")

            if model_loaded:
                st.markdown("**Quick Reference — Cluster Centroids:**")
                centroid_display = df.groupby('Health_Label')[['MGCI','DGRD_PCT','MTN_AREA','MGCI_TREND']].mean().round(2)
                st.dataframe(centroid_display, use_container_width=True)

# ─── TAB 2: EXPLORE COUNTRIES ─────────────────────────────────────────────────
with tab2:
    if not model_loaded:
        st.error("Data not loaded.")
    else:
        st.subheader("Explore Country Ecosystem Health Data")
        col1, col2 = st.columns([1, 2])
        with col1:
            filter_label = st.multiselect("Filter by Health Label",
                                           options=['Healthy','Moderate','Vulnerable','Critical'],
                                           default=['Healthy','Moderate','Vulnerable','Critical'])
        with col2:
            search = st.text_input("Search country", placeholder="Type country name...")

        filtered = df[df['Health_Label'].isin(filter_label)]
        if search:
            filtered = filtered[filtered['AREA'].str.contains(search, case=False, na=False)]

        display_cols = ['AREA','MGCI','DGRD_PCT','MTN_AREA','MGCI_TREND','Health_Label']
        st.dataframe(
            filtered[display_cols].sort_values('MGCI').rename(columns={'AREA':'Country'}),
            use_container_width=True,
            height=400
        )
        st.caption(f"Showing {len(filtered)} countries")

        # Bar chart: top at-risk countries
        st.markdown("**Top 15 Countries by MGCI Decline Rate**")
        top_decline = df.nsmallest(15, 'MGCI_TREND')[['AREA','MGCI_TREND','Health_Label']]
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = {'Healthy':'#27ae60','Moderate':'#2980b9','Vulnerable':'#e67e22','Critical':'#c0392b'}
        bar_colors = [colors.get(lbl, '#999') for lbl in top_decline['Health_Label']]
        ax.barh(top_decline['AREA'], top_decline['MGCI_TREND'], color=bar_colors)
        ax.set_xlabel('MGCI Annual Trend')
        ax.set_title('Countries with the Fastest Declining Mountain Green Cover')
        ax.axvline(0, color='black', linewidth=0.8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ─── TAB 3: CLUSTER OVERVIEW ──────────────────────────────────────────────────
with tab3:
    if not model_loaded:
        st.error("Data not loaded.")
    else:
        st.subheader("Cluster Distribution & Health Overview")
        col1, col2 = st.columns(2)

        with col1:
            # Pie chart
            label_counts = df['Health_Label'].value_counts()
            fig, ax = plt.subplots(figsize=(6, 6))
            pie_colors = ['#27ae60','#2980b9','#e67e22','#c0392b']
            wedges, texts, autotexts = ax.pie(
                label_counts.values, labels=label_counts.index,
                colors=[colors.get(l,'#999') for l in label_counts.index],
                autopct='%1.1f%%', startangle=140, pctdistance=0.82
            )
            for t in autotexts: t.set_fontsize(11); t.set_fontweight('bold')
            ax.set_title('Countries by Health Label', fontweight='bold', fontsize=13)
            st.pyplot(fig)
            plt.close()

        with col2:
            # Scatter: MGCI vs DGRD_PCT
            fig, ax = plt.subplots(figsize=(7, 6))
            for lbl, clr in colors.items():
                subset = df[df['Health_Label'] == lbl]
                ax.scatter(subset['MGCI'], subset['DGRD_PCT'], c=clr,
                           label=lbl, alpha=0.7, s=50, edgecolors='white', linewidths=0.4)
            ax.set_xlabel('MGCI (%)')
            ax.set_ylabel('Degraded Area (%)')
            ax.set_title('MGCI vs Degraded Mountain Area\n(by Health Label)', fontweight='bold')
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Summary metrics
        st.markdown("**Cluster Summary Statistics**")
        summary = df.groupby('Health_Label')[['MGCI','DGRD_PCT','MTN_AREA','MGCI_TREND']].agg(['mean','min','max']).round(2)
        st.dataframe(summary, use_container_width=True)

