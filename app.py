
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# =============== PAGE CONFIG ===============
st.set_page_config(
    page_title="SpamShield AI | Security Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path("models/spam_classifier.pkl")
COMPARISON_PATH = Path("reports/model_comparison.csv")
REPORT_PATH = Path("reports/classification_report.txt")

# =============== PREMIUM CSS ===============
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080d19;
    color: #e5e7eb;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #10182a;
    border-right: 1px solid #26334c;
}

[data-testid="stSidebar"] * {
    color: #dbeafe;
}

.hero {
    background: linear-gradient(120deg, #172554, #312e81, #164e63);
    padding: 35px;
    border-radius: 22px;
    border: 1px solid #38476b;
    margin-bottom: 28px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #cbd5e1;
    font-size: 15px;
}

.eyebrow {
    color: #93c5fd;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.section-title {
    color: #f8fafc;
    font-size: 23px;
    font-weight: 700;
    margin: 18px 0;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172238, #111c30);
    border: 1px solid #293b59;
    padding: 22px;
    border-radius: 16px;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

div[data-testid="stMetricValue"] {
    color: #f8fafc;
    font-weight: 800;
}

.stTextArea textarea {
    background: #111c30 !important;
    color: white !important;
    border: 1px solid #344563 !important;
    border-radius: 12px !important;
}

.stTextArea textarea:focus {
    border-color: #818cf8 !important;
}

.stButton button, .stDownloadButton button {
    background: linear-gradient(100deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 44px;
    font-weight: 700;
}

.stButton button:hover, .stDownloadButton button:hover {
    border: 1px solid #a5b4fc;
    color: white;
}

.stTabs [data-baseweb="tab"] {
    color: #cbd5e1;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #a5b4fc !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #293b59;
    border-radius: 12px;
}

.result-card {
    padding: 22px;
    border-radius: 15px;
    margin: 16px 0;
}

.spam-card {
    background: #3b1725;
    border: 1px solid #ef4444;
}

.ham-card {
    background: #102f2a;
    border: 1px solid #10b981;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 25px;
}
</style>
""", unsafe_allow_html=True)

# =============== LOAD MODEL ===============
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model not found. Please train your model first.")
    st.stop()

model = load_model()

# =============== SESSION STATE ===============
if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# =============== SIDEBAR ===============
with st.sidebar:
    st.markdown("# 🛡️ SpamShield AI")
    st.caption("INTELLIGENT EMAIL SECURITY")
    st.divider()

    st.markdown("### ⚙️ System Information")
    st.success("AI Model Loaded")

    st.write("🤖 Linear SVM")
    st.write("🧠 TF-IDF Vectorizer")
    st.write("📧 Enron Email Dataset")

    st.divider()

    st.markdown("### 📊 Project Modules")
    st.write("✉️ Email Analysis")
    st.write("📂 Bulk Detection")
    st.write("📈 Model Analytics")
    st.write("🕘 Detection History")

    st.divider()

    st.caption("SESSION CONTROLS")

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_result = None
        st.rerun()

    st.caption("SpamShield AI v2.0")

# =============== HERO ===============
st.markdown("""
<div class="hero">
    <div class="eyebrow">AI POWERED CYBERSECURITY PLATFORM</div>
    <h1>🛡️ SpamShield AI</h1>
    <p>Advanced Email Threat Detection & Intelligence Center</p>
    <p>Protect your inbox with intelligent machine learning technology.</p>
</div>
""", unsafe_allow_html=True)

# =============== TOP METRICS ===============
history_df = pd.DataFrame(st.session_state.history)

total = len(history_df)

if total:
    spam_total = int((history_df["Prediction"] == "SPAM").sum())
    ham_total = int((history_df["Prediction"] == "HAM").sum())
else:
    spam_total = 0
    ham_total = 0

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Analyzed", total)
c2.metric("Spam Detected", spam_total)
c3.metric("Legitimate Emails", ham_total)
c4.metric("Model Status", "ACTIVE")

st.markdown('<div class="section-title">Security Operations Center</div>',
            unsafe_allow_html=True)

# =============== MAIN TABS ===============
tab1, tab2, tab3, tab4 = st.tabs([
    "✉️ Email Analyzer",
    "📂 Bulk Detection",
    "📈 Model Analytics",
    "🕘 History"
])

# =============== TAB 1 ===============
with tab1:
    st.subheader("Intelligent Email Analysis")
    st.caption("Analyze suspicious emails using your trained machine learning model.")

    email_text = st.text_area(
        "EMAIL CONTENT",
        placeholder="Paste the email subject and message here...",
        height=220,
        key="email_input"
    )

    if st.button("🔍 ANALYZE EMAIL", key="single", use_container_width=True):
        if email_text.strip():
            prediction = str(model.predict([email_text])[0]).strip().lower()

            if prediction not in ["spam", "ham"]:
                st.error(f"Unexpected model output: {prediction}")
            else:
                label = prediction.upper()

                st.session_state.history.append({
                    "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Email Preview": email_text[:100],
                    "Prediction": label
                })

                st.session_state.last_result = {
                    "prediction": label,
                    "email": email_text
                }

                st.rerun()
        else:
            st.warning("Please enter an email before analysis.")

    result = st.session_state.last_result

    if result:
        st.markdown("### Analysis Result")

        if result["prediction"] == "SPAM":
            st.markdown("""
            <div class="result-card spam-card">
                <h2>🚨 SPAM EMAIL DETECTED</h2>
                <p>This email has been classified as potentially unwanted or suspicious.</p>
                <b>Security Recommendation:</b> Avoid clicking unknown links or opening attachments.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-card ham-card">
                <h2>✅ LEGITIMATE EMAIL</h2>
                <p>The model classified this email as legitimate (HAM).</p>
                <b>Security Recommendation:</b> Continue to exercise normal email safety precautions.
            </div>
            """, unsafe_allow_html=True)

        st.metric("Predicted Category", result["prediction"])

# =============== TAB 2 ===============
with tab2:
    st.subheader("Bulk Email Intelligence")
    st.caption("Analyze multiple emails together using a CSV file.")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            bulk_data = pd.read_csv(uploaded_file)

            if "email_text" in bulk_data.columns:
                email_column = bulk_data["email_text"].fillna("").astype(str)

            elif "Message" in bulk_data.columns:
                if "Subject" in bulk_data.columns:
                    email_column = (
                        bulk_data["Subject"].fillna("").astype(str)
                        + " "
                        + bulk_data["Message"].fillna("").astype(str)
                    )
                else:
                    email_column = bulk_data["Message"].fillna("").astype(str)
            else:
                email_column = None
                st.error("CSV must contain email_text or Message column.")

            if email_column is not None:
                if st.button("🚀 START BULK ANALYSIS"):
                    valid_mask = email_column.str.strip().ne("")

                    if valid_mask.any():
                        predictions = model.predict(
                            email_column[valid_mask].tolist()
                        )

                        output = bulk_data.loc[valid_mask].copy()
                        output["Prediction"] = [
                            str(p).upper() for p in predictions
                        ]

                        st.session_state.bulk_output = output

                    else:
                        st.warning("No valid email messages found.")

                if "bulk_output" in st.session_state:
                    output = st.session_state.bulk_output

                    spam_count = int((output["Prediction"] == "SPAM").sum())
                    ham_count = int((output["Prediction"] == "HAM").sum())

                    st.success("Bulk analysis completed!")

                    a, b, c = st.columns(3)
                    a.metric("Analyzed", len(output))
                    b.metric("Spam", spam_count)
                    c.metric("Legitimate", ham_count)

                    st.dataframe(output, use_container_width=True,
                                 hide_index=True)

                    csv_data = output.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Analysis Report",
                        data=csv_data,
                        file_name="spamshield_results.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"CSV processing error: {error}")

# =============== TAB 3 ===============
with tab3:
    st.subheader("Machine Learning Performance")
    st.caption("Compare model performance using training evaluation reports.")

    if COMPARISON_PATH.exists():
        results = pd.read_csv(COMPARISON_PATH)

        st.markdown("### Model Comparison")

        st.dataframe(
            results.style.format({
                col: "{:.2%}"
                for col in ["Accuracy", "Precision", "Recall", "F1-score"]
                if col in results.columns
            }),
            use_container_width=True,
            hide_index=True
        )

        if "Model" in results.columns:
            if "Accuracy" in results.columns:
                st.markdown("### Accuracy Comparison")
                st.bar_chart(results.set_index("Model")[["Accuracy"]])

            if "F1-score" in results.columns:
                st.markdown("### F1-score Comparison")
                st.bar_chart(results.set_index("Model")[["F1-score"]])

    else:
        st.info("Model comparison report not available yet.")

    if REPORT_PATH.exists():
        with st.expander("📄 View Classification Report"):
            st.code(REPORT_PATH.read_text(encoding="utf-8"))

# =============== TAB 4 ===============
with tab4:
    st.subheader("Email Detection History")

    if st.session_state.history:
        history_data = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_data,
            use_container_width=True,
            hide_index=True
        )

        history_csv = history_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History CSV",
            data=history_csv,
            file_name="spamshield_history.csv",
            mime="text/csv"
        )

    else:
        st.info("No detection history available. Analyze an email first.")

# =============== FOOTER ===============
st.markdown("""
<div class="footer">
    🛡️ <b>SpamShield AI</b><br>
    Intelligent Email Security | Python • Scikit-learn • Streamlit<br>
    Advanced Machine Learning Portfolio Project
</div>
""", unsafe_allow_html=True)
