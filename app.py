
import joblib
import numpy as np
import streamlit as st
from scipy.sparse import hstack, csr_matrix
from phish_utils import clean_text, url_matrix

st.set_page_config(page_title="Phishing Email Detector")


@st.cache_resource
def load_bundle():
    return joblib.load("phish_model.joblib")


b = load_bundle()
st.title("Phishing Email Detector")
st.caption("Research prototype: hybrid model (text + URL features). "
           "It can make mistakes and is not a replacement for enterprise mail filters.")
st.write("Model:", b["model_name"])

text = st.text_area("Paste the email (subject and body):", height=250)

if st.button("Check"):
    if not text.strip():
        st.warning("Please paste an email first.")
    else:
        Xt = b["tfidf"].transform([clean_text(text)])
        U = b["scaler"].transform(url_matrix([text]))
        X = hstack([Xt, csr_matrix(U)]).tocsr()
        model = b["model"]
        if hasattr(model, "predict_proba"):
            p = float(model.predict_proba(X)[0][1])
        else:
            p = float(1 / (1 + np.exp(-model.decision_function(X)[0])))
        if p >= 0.5:
            st.error(f"Suspicious (phishing / unwanted) - confidence {p:.1%}")
        else:
            st.success(f"Looks legitimate - confidence {1 - p:.1%}")
        st.caption("The text is processed locally and is not stored.")
