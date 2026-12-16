
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="SpamShield AI",
    page_icon="🛡️",
    layout="wide"
)

MODEL_PATH = Path("models/spam_classifier.pkl")
COMPARISON_PATH = Path("reports/model_comparison.csv")
REPORT_PATH = Path("reports/classification_report.txt")

# ---------------- DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #f8fafc;
}
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}
.hero {
    padding: 32px;
    border-radius: 20px;
    background: linear-gradient(120deg,#172554,#312e81,#164e63);
    border: 1px solid #475569;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 40px;
    font-weight: 800;
}
.hero p {
    color: #cbd5e1;
    font-size: 17px;
}
div[data-testid="stMetric"] {
    background: #172238;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #334155;
}
.stButton button {
    background: linear-gradient(90deg,#2563eb,#7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: bold;
}
.stTextArea textarea {
    background: #111c30;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model not found. Run python train_email_models.py first.")
    st.stop()

model = load_model()

# ---------------- SESSION HISTORY ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🛡️ SpamShield AI</h1>
    <p>Advanced Email Spam Detection Platform</p>
    <p>Machine Learning powered email security using Linear SVM.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🛡️ SpamShield AI")
    st.caption("Email Security Dashboard")
    st.divider()

    st.markdown("### Model Information")
    st.write("🤖 Linear Support Vector Machine")
    st.write("🧠 TF-IDF Vectorization")
    st.write("📧 Enron Email Dataset")

    st.divider()
    st.markdown("### Dataset")
    st.write("30,137 cleaned emails")
    st.write("14,547 Spam")
    st.write("15,590 Ham")

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

# ---------------- DASHBOARD TABS ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "✉️ Email Analyzer",
    "📂 Bulk Detection",
    "📊 Model Analytics",
    "🕘 History"
])

# ================= TAB 1 =================
with tab1:
    st.subheader("Analyze an Email")
    st.write("Paste an email subject or message to detect spam.")

    email_text = st.text_area(
        "Email content",
        placeholder="Paste your email subject and body here...",
        height=220
    )

    if st.button("🔍 ANALYZE EMAIL", key="single"):
        if email_text.strip():
            prediction = model.predict([email_text])[0]

            st.session_state.history.append({
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Email Preview": email_text[:100],
                "Prediction": prediction.upper()
            })

            st.markdown("### Analysis Result")

            if prediction == "spam":
                st.error("🚨 SPAM EMAIL DETECTED")
                st.write("The model classified this email as spam.")
            else:
                st.success("✅ LEGITIMATE EMAIL")
                st.write("The model classified this email as ham.")

            st.metric("Predicted Category", prediction.upper())
        else:
            st.warning("Please enter an email first.")

# ================= TAB 2 =================
with tab2:
    st.subheader("Bulk Email Detection")
    st.write(
        "Upload a CSV file containing an email_text column, "
        "or Subject and Message columns."
    )

    uploaded_file = st.file_uploader(
        "Upload email CSV",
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
                st.error(
                    "CSV must contain email_text or Message column."
                )
                email_column = None

            if email_column is not None:
                if st.button("🚀 DETECT ALL EMAILS"):
                    valid_mask = email_column.str.strip().ne("")

                    if not valid_mask.any():
                        st.warning("No valid email messages found.")
                    else:
                        predictions = model.predict(
                            email_column[valid_mask].tolist()
                        )

                        output = bulk_data.loc[valid_mask].copy()
                        output["Prediction"] = predictions

                        st.success("Bulk analysis completed!")

                        spam_count = int((predictions == "spam").sum())
                        ham_count = int((predictions == "ham").sum())

                        col1, col2, col3 = st.columns(3)
                        col1.metric("Analyzed", len(predictions))
                        col2.metric("Spam", spam_count)
                        col3.metric("Legitimate", ham_count)

                        st.dataframe(
                            output,
                            use_container_width=True
                        )

                        csv_data = output.to_csv(index=False).encode("utf-8")

                        st.download_button(
                            "⬇️ Download Results CSV",
                            data=csv_data,
                            file_name="spamshield_results.csv",
                            mime="text/csv"
                        )

        except Exception as error:
            st.error(f"Could not process CSV: {error}")

# ================= TAB 3 =================
with tab3:
    st.subheader("Machine Learning Model Analytics")

    if COMPARISON_PATH.exists():
        results = pd.read_csv(COMPARISON_PATH)

        st.markdown("### Model Comparison")

        st.dataframe(
            results.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-score": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Accuracy Comparison")

        chart_data = results.set_index("Model")[["Accuracy"]]
        st.bar_chart(chart_data)

        st.markdown("### Spam F1-score Comparison")

        f1_data = results.set_index("Model")[["F1-score"]]
        st.bar_chart(f1_data)

    else:
        st.info("Run model training to generate comparison reports.")

    if REPORT_PATH.exists():
        with st.expander("View Classification Report"):
            report_text = REPORT_PATH.read_text(encoding="utf-8")
            st.code(report_text)

# ================= TAB 4 =================
with tab4:
    st.subheader("Prediction History")

    if st.session_state.history:
        history_data = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_data,
            use_container_width=True,
            hide_index=True
        )

        history_csv = history_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History",
            data=history_csv,
            file_name="spamshield_history.csv",
            mime="text/csv"
        )
    else:
        st.info("No predictions yet. Analyze an email to see history.")

# ---------------- FOOTER ----------------
st.divider()

st.markdown("""
<center>
<p style="color:#94a3b8;">
SpamShield AI | Built with Python, Scikit-learn and Streamlit
<br>
Advanced Machine Learning Portfolio Project
</p>
</center>
""", unsafe_allow_html=True)
