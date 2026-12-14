import json
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from predict import predict  # noqa: E402

st.set_page_config(page_title="PhishGuard AI", page_icon="🛡️", layout="centered")
st.title("🛡️ PhishGuard AI")
st.caption("Fake website detection using machine learning + explainable red flags")

if not os.path.exists("models/best_model.joblib"):
    st.error("Model not found. Run:  python src/make_sample_data.py  then  python src/train.py")
    st.stop()

tab1, tab2 = st.tabs(["Scan a URL", "Model performance"])

with tab1:
    url = st.text_input("Paste a website URL", placeholder="http://secure-paypal-login.xyz/verify")
    live = st.checkbox("Run live domain checks (WHOIS age + SSL) - needs internet", value=False)
    if st.button("Scan", type="primary") and url:
        with st.spinner("Analyzing..."):
            res = predict(url, live_checks=live)
        score = res["risk_score"]
        color = "🔴" if score >= 70 else "🟠" if score >= 40 else "🟢"
        st.subheader(f"{color} {res['verdict']}")
        st.progress(int(score), text=f"Risk score: {score}%")
        st.markdown("**Why?**")
        if res["reasons"]:
            for r in res["reasons"]:
                st.write(f"- {r}")
        else:
            st.write("- No obvious red flags found in the URL structure")
        if res["live"]:
            st.json(res["live"])
        with st.expander("Extracted features"):
            st.dataframe(pd.DataFrame([res["features"]]).T.rename(columns={0: "value"}))

with tab2:
    if os.path.exists("models/metrics.json"):
        m = json.load(open("models/metrics.json"))
        st.write(f"Best model: **{m['best']}**")
        df = pd.DataFrame({k: {x: v[x] for x in ("accuracy", "precision", "recall", "f1")} for k, v in m["results"].items()}).T
        st.dataframe(df.style.format("{:.3f}"))
        st.bar_chart(df)
