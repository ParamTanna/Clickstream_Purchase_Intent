"""
Streamlit demo for the cart-conversion model.
Run:   streamlit run app.py
Enter a session's BROWSING behaviour -> get its probability of converting to a purchase.
"""
import numpy as np
import streamlit as st
import joblib

FEATURES = ["n_views","n_addtocart","n_distinct_items","n_clicks","duration_s",
            "cart_per_view","clicks_per_min","sec_per_click","views_per_item"]

@st.cache_resource
def load_model():
    return joblib.load("models/conversion_model.joblib")

model = load_model()
st.title("🛒 Cart-Conversion Predictor")
st.caption("RetailRocket clickstream · predicts whether an add-to-cart session will convert. "
           "Features are computed over BROWSING events only (no leakage from the purchase event).")

col1, col2 = st.columns(2)
with col1:
    n_views    = st.number_input("Product views", 0, 500, 8)
    n_cart     = st.number_input("Add-to-cart events", 1, 100, 2)
    n_distinct = st.number_input("Distinct items seen", 1, 500, 5)
with col2:
    duration_s = st.number_input("Browsing duration (seconds)", 0, 36000, 240)
    thr        = st.slider("Decision threshold", 0.0, 1.0, 0.44, 0.01)

n_clicks       = n_views + n_cart
cart_per_view  = n_cart / max(n_views, 1)
clicks_per_min = n_clicks / max(duration_s/60, 1/60)
sec_per_click  = duration_s / max(n_clicks-1, 1)
views_per_item = n_views / max(n_distinct, 1)
x = np.array([[n_views, n_cart, n_distinct, n_clicks, duration_s,
               cart_per_view, clicks_per_min, sec_per_click, views_per_item]])

p = float(model.predict_proba(x)[:, 1])
st.metric("Conversion probability", f"{p:.1%}")
st.progress(min(p, 1.0))
st.success("Likely to CONVERT ✅") if p >= thr else st.warning("Likely to ABANDON ⚠️")
with st.expander("Feature vector sent to the model"):
    st.json({f: round(float(v), 3) for f, v in zip(FEATURES, x[0])})
