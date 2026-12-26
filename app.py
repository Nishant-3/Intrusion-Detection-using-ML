"""Dashboard. Run: streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from ids import FEATURES, hybrid_predict, load

ROOT = Path(__file__).parent
st.set_page_config(page_title="ML Intrusion Detection", layout="wide")
st.title("Hybrid Intrusion Detection System")

if not (ROOT / "results/hybrid.joblib").exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def get_model():
    return joblib.load(ROOT / "results/hybrid.joblib")


overview, comparison, detect = st.tabs(["Data", "Model comparison", "Detect"])

with overview:
    X, label = load(ROOT / "data/KDDTrain+.txt")
    st.subheader("Training traffic by class")
    st.bar_chart(label.value_counts())
    st.dataframe(X.head(50))

with comparison:
    m = pd.read_csv(ROOT / "results/metrics.csv").set_index("Model")
    st.caption("Measured on KDDTest+, which includes attack types absent from training.")
    st.dataframe(m.iloc[:, :7].round(3))
    st.bar_chart(m[["Accuracy", "F1"]], stack=False)
    st.subheader("False alarms and unseen attacks")
    st.bar_chart(m[["False positive rate", "Unseen attack recall"]], stack=False)
    name = st.selectbox("Confusion matrix", m.index)
    r = m.loc[name]
    st.table(pd.DataFrame([[r.TN, r.FP], [r.FN, r.TP]],
                          index=["Actual normal", "Actual attack"],
                          columns=["Predicted normal", "Predicted attack"]).astype(int))

with detect:
    st.write("Upload records in NSL-KDD format (no header), or use the bundled test file.")
    upload = st.file_uploader("CSV or TXT", type=["csv", "txt"])
    n = st.slider("Records to scan", 10, 5000, 200)
    if st.button("Run detection"):
        source = upload if upload else ROOT / "data/KDDTest+.txt"
        data = pd.read_csv(source, header=None)
        if data.shape[1] not in (41, 42, 43):
            st.error("Expected 41 features, optionally followed by label and difficulty.")
            st.stop()
        data = data.sample(min(n, len(data)), random_state=1)
        X = data.iloc[:, :41].set_axis(FEATURES, axis=1)
        model = get_model()
        flagged = hybrid_predict(model["rf"], model["anomaly"], model["pre"].transform(X))
        out = X[["protocol_type", "service", "flag", "src_bytes", "dst_bytes"]].copy()
        out.insert(0, "verdict", ["ATTACK" if f else "normal" for f in flagged])
        if data.shape[1] > 41:
            out["true label"] = data.iloc[:, 41]
        st.metric("Flagged as attack", f"{int(flagged.sum())} of {len(out)}")
        st.dataframe(out)
        st.download_button("Download results", out.to_csv(index=False), "detections.csv")
