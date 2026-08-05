import streamlit as st
import pandas as pd
import pickle
from credit_pipeline import EnterpriseCreditPipeline

# Page Config
st.set_page_config(page_title="Vanguard Credit Analytics", layout="wide")

# Custom CSS for Dark Enterprise Theme & KPI Cards
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stApp { background-color: #0e1117; }
    
    /* KPI Card Containers */
    .kpi-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .kpi-title { color: #8b949e; font-size: 14px; font-weight: 600; margin-bottom: 8px; }
    .kpi-value { color: #58a6ff; font-size: 28px; font-weight: 700; }
    
    /* Success Banner */
    .success-banner {
        background-color: #0d3822;
        border: 1px solid #238636;
        color: #3fb950;
        padding: 12px 20px;
        border-radius: 6px;
        font-weight: 600;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Load optional binary assets
@st.cache_resource
def load_assets():
    try:
        with open('rf_model.pkl', 'rb') as f1, open('scaler.pkl', 'rb') as f2:
            return pickle.load(f1), pickle.load(f2)
    except:
        return None, None

model, scaler = load_assets()

# Header
st.title("🏦 Enterprise Bank Personal Loan Analytics Dashboard")
st.markdown("---")

# Sidebar
st.sidebar.markdown("### Data Ingestion Panel")
uploaded_file = st.sidebar.file_uploader("Upload Target Customer File (CSV)", type=["csv"])

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        
        # Pipeline execution
        pipeline = EnterpriseCreditPipeline(risk_threshold=0.4)
        cleaned_df, stats = pipeline.clean_and_preprocess(raw_df)
        final_df = pipeline.generate_predictions(cleaned_df, model, scaler)

        # 1. Executive Analytics KPIs
        st.markdown("### Operational Visual Analytics")
        col1, col2, col3, col4 = st.columns(4)
        
        total_users = stats['final_rows']
        approved_count = int((final_df['Loan_Prediction'] == "Approved/Accept").sum())
        rejected_count = total_users - approved_count
        conversion_rate = (approved_count / total_users * 100) if total_users > 0 else 0

        with col1:
            st.markdown(f'<div class="kpi-card"><div class="kpi-title">Total Profiles Analyzed</div><div class="kpi-value">{total_users:,} users</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="kpi-card"><div class="kpi-title">Predicted Approvals</div><div class="kpi-value">{approved_count:,} accounts</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="kpi-card"><div class="kpi-title">Predicted Rejections</div><div class="kpi-value">{rejected_count:,} accounts</div></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="kpi-card"><div class="kpi-title">Target Conversion Rate</div><div class="kpi-value">{conversion_rate:.1f}%</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 2. Success Banner
        st.markdown('<div class="success-banner">⚡ Processing complete! Predictions and deduplication generated successfully.</div>', unsafe_allow_html=True)

        # 3. Data Cleaning Metrics
        with st.expander("📊 View Pipeline Data Cleaning Log", expanded=False):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Original Rows", stats['initial_rows'])
            m2.metric("Final Rows", stats['final_rows'])
            m3.metric("Duplicates Removed", stats['duplicates_removed'])
            m4.metric("Missing Values Imputed", stats['missing_filled'])

        # 4. Final Prediction Results Table
        st.markdown("### 🎯 Final Prediction Results")
        st.dataframe(final_df, use_container_width=True, height=400)

        # 5. Download Button
        csv_bytes = final_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Exported Prediction Sheet",
            data=csv_bytes,
            file_name=f"processed_{uploaded_file.name}",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Execution Error: {e}")
else:
    st.info("👈 Upload your dataset CSV file in the sidebar panel to begin analytics.")
