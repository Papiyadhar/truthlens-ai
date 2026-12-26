import streamlit as st
import pandas as pd
from pathlib import Path
import joblib
import plotly.express as px
from train_model import train_and_save, MODEL_DIR

st.set_page_config(page_title="TruthLens AI", page_icon="🧭", layout="wide")
st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#f5f7ff 0%,#eef3fb 100%);}
.block-container {padding-top:2rem; max-width:1200px;}
.hero {padding:28px 30px;border-radius:22px;background:linear-gradient(110deg,#172554,#334a91);color:white;margin-bottom:20px;}
.hero h1 {font-size:2.4rem;margin:0 0 8px 0;color:white;}
.hero p {font-size:1.05rem;color:#dbeafe;margin:0;}
.metric-card {background:white;border:1px solid #e5eaf4;border-radius:16px;padding:18px;}
.small-muted {color:#64748b;font-size:.9rem;}
.result-good {background:#e8f7ef;border-left:5px solid #16a34a;padding:16px;border-radius:10px;}
.result-warn {background:#fff3e8;border-left:5px solid #ea580c;padding:16px;border-radius:10px;}
.result-neutral {background:#eaf1ff;border-left:5px solid #3b82f6;padding:16px;border-radius:10px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_models():
    MODEL_DIR.mkdir(exist_ok=True)
    if not (MODEL_DIR/"misleading_model.joblib").exists():
        train_and_save()
    return (joblib.load(MODEL_DIR/"misleading_model.joblib"),
            joblib.load(MODEL_DIR/"clickbait_model.joblib"),
            joblib.load(MODEL_DIR/"metrics.joblib"))

misleading_model, clickbait_model, metrics = get_models()

def predict(text):
    a = int(misleading_model.predict([text])[0])
    ap = misleading_model.predict_proba([text])[0]
    b = int(clickbait_model.predict([text])[0])
    bp = clickbait_model.predict_proba([text])[0]
    return a, float(ap[a]), b, float(bp[b])

st.markdown("""
<div class="hero">
<h1>🧭 TruthLens AI</h1>
<p>AI-powered headline screening for potentially misleading and clickbait language.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("TruthLens AI")
    page = st.radio("Navigate", ["Headline Analyzer", "Bulk CSV Check", "Model Insights", "About & Limitations"])
    st.divider()
    st.caption("Educational ML prototype • Not a fact-checking service")

if page == "Headline Analyzer":
    st.subheader("Analyze a headline")
    st.write("Paste a headline below to screen its wording and style.")
    headline = st.text_area("News headline", placeholder="Example: Researchers publish findings from a five-year climate study", height=110)
    if st.button("✨ Analyze headline", type="primary", use_container_width=True):
        if len(headline.strip()) < 8:
            st.warning("Please enter a little more text (at least 8 characters).")
        else:
            m, mc, c, cc = predict(headline.strip())
            left, right = st.columns(2)
            with left:
                st.markdown("### Misleading-language screen")
                if m:
                    st.markdown(f'<div class="result-warn"><b>Potentially misleading pattern</b><br>Model confidence: {mc:.1%}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="result-good"><b>No strong misleading pattern detected</b><br>Model confidence: {mc:.1%}</div>', unsafe_allow_html=True)
                st.progress(mc)
            with right:
                st.markdown("### Clickbait screen")
                if c:
                    st.markdown(f'<div class="result-warn"><b>Clickbait-style wording detected</b><br>Model confidence: {cc:.1%}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="result-good"><b>Low clickbait-style signal</b><br>Model confidence: {cc:.1%}</div>', unsafe_allow_html=True)
                st.progress(cc)
            st.info("A model confidence score is not the probability that a news story is true or false. Verify claims using reliable independent sources.")
            st.session_state.setdefault("history", [])
            st.session_state.history.insert(0, {"Headline": headline.strip(), "Misleading screen": "Flagged" if m else "Not flagged", "Clickbait": "Flagged" if c else "Not flagged"})
    if st.session_state.get("history"):
        st.subheader("Recent checks")
        st.dataframe(pd.DataFrame(st.session_state.history[:8]), use_container_width=True, hide_index=True)

elif page == "Bulk CSV Check":
    st.subheader("Bulk headline screening")
    st.write("Upload a CSV containing a column named `headline`.")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            if "headline" not in df.columns:
                st.error("CSV must contain a column named `headline`.")
            else:
                cleaned = df["headline"].fillna("").astype(str)
                results = []
                for item in cleaned:
                    if item.strip():
                        m, mc, c, cc = predict(item)
                        results.append({"headline": item, "misleading_screen": "Flagged" if m else "Not flagged",
                                        "misleading_confidence": round(mc, 3), "clickbait_screen": "Flagged" if c else "Not flagged",
                                        "clickbait_confidence": round(cc, 3)})
                    else:
                        results.append({"headline": item, "misleading_screen": "Empty", "misleading_confidence": None,
                                        "clickbait_screen": "Empty", "clickbait_confidence": None})
                out = pd.DataFrame(results)
                st.dataframe(out, use_container_width=True, hide_index=True)
                st.download_button("⬇ Download predictions CSV", out.to_csv(index=False).encode("utf-8"),
                                   "truthlens_predictions.csv", "text/csv", type="primary")
        except Exception as e:
            st.error(f"Could not read this CSV: {e}")

elif page == "Model Insights":
    st.subheader("Model performance")
    st.caption("Metrics are calculated on a held-out split of the small included demonstration dataset.")
    c1,c2,c3,c4 = st.columns(4)
    for col, key, label in [(c1,"accuracy","Accuracy"),(c2,"precision","Precision"),(c3,"recall","Recall"),(c4,"f1","F1-score")]:
        col.metric(label, f"{metrics['misleading'][key]:.1%}")
    st.markdown("#### Training dataset")
    st.write(f"Included examples: **{metrics['dataset_size']}** headlines. Models use TF-IDF text features and Logistic Regression.")
    st.warning("These metrics are for a tiny teaching/demo dataset and should not be interpreted as real-world performance.")
    st.markdown("#### Confusion matrix (misleading-language model)")
    cm = metrics["misleading"]["confusion_matrix"]
    fig = px.imshow(cm, text_auto=True, x=["Predicted non-misleading","Predicted misleading"],
                    y=["Actual non-misleading","Actual misleading"], color_continuous_scale="Blues",
                    labels=dict(x="Prediction",y="Actual",color="Count"))
    st.plotly_chart(fig, use_container_width=True)

else:
    st.subheader("About TruthLens AI")
    st.write("""
**TruthLens AI** is an educational natural-language-processing project. It uses TF-IDF features and Logistic Regression to identify patterns associated with misleading-style headlines and clickbait language.

**Important limitations**
- It does not verify facts, sources, authors, dates, images, or the full article.
- A headline can be accurate and still use dramatic language; a calm headline can still be false.
- The included dataset is small and illustrative, so predictions may be inaccurate or biased.
- Confidence is the model's class probability, not a truth score.
- Do not use this prototype for publishing decisions or to label people or organizations.

**How to improve it:** replace the sample CSV with a larger, balanced, carefully labelled dataset; split by source/time to reduce leakage; evaluate on unseen real-world data; and add source-level fact-checking.
    """)
    st.markdown("#### Expected dataset format")
    st.code("headline,is_misleading,is_clickbait\\nExample headline,0,0\\nAnother headline,1,1", language="csv")
