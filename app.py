"""Streamlit UI to filter and sort scored reviews.   Run: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.ranking import ASPECTS, SORT_OPTIONS, sort_reviews

st.set_page_config(page_title="Review Sentiment Explorer", layout="wide")
st.title("Review Sentiment Explorer")

DATA = Path("data/scored_reviews.csv")
if not DATA.exists():
    st.error("data/scored_reviews.csv not found. Run `python -m src.train` first.")
    st.stop()


@st.cache_data
def load(path):
    df = pd.read_csv(path)
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["aspects"] = df["aspects"].fillna("")
    return df


df = load(DATA)

with st.sidebar:
    st.header("Filters")
    if "product_id" in df:
        prods = st.multiselect("Product", sorted(df["product_id"].unique()), default=[])
        if prods:
            df = df[df["product_id"].isin(prods)]
    sents = st.multiselect("Predicted sentiment", ["positive", "neutral", "negative"],
                           default=["positive", "neutral", "negative"])
    df = df[df["pred_sentiment"].isin(sents)]
    lo, hi = st.slider("Star rating", 1, 5, (1, 5))
    df = df[df["rating"].between(lo, hi)]
    aspect = st.selectbox("Aspect", ["All"] + list(ASPECTS))
    if aspect != "All":
        df = df[df["aspects"].str.contains(aspect)]
    min_conf = st.slider("Min model confidence", 0.0, 1.0, 0.0, 0.05)
    df = df[df["confidence"] >= min_conf]

    st.header("Sort")
    option = st.selectbox("Sort by", list(SORT_OPTIONS))
    weights = (0.5, 0.3, 0.2)
    if option == "Custom score":
        w1 = st.slider("Weight: sentiment strength", 0.0, 1.0, 0.5, 0.05)
        w2 = st.slider("Weight: helpful votes", 0.0, 1.0, 0.3, 0.05)
        w3 = st.slider("Weight: recency", 0.0, 1.0, 0.2, 0.05)
        weights = (w1, w2, w3)
    top_n = st.number_input("Rows to show", 10, 500, 50, step=10)

if df.empty:
    st.warning("No reviews match these filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews", f"{len(df):,}")
c2.metric("Avg rating", f"{df['rating'].mean():.2f}")
c3.metric("% positive", f"{(df['pred_sentiment'] == 'positive').mean():.0%}")
c4.metric("% negative", f"{(df['pred_sentiment'] == 'negative').mean():.0%}")

left, right = st.columns(2)
with left:
    st.subheader("Predicted sentiment")
    st.bar_chart(df["pred_sentiment"].value_counts())
with right:
    st.subheader("Rating distribution")
    st.bar_chart(df["rating"].value_counts().sort_index())

st.subheader(f"Sorted by: {option}")
out = sort_reviews(df, option, weights).head(int(top_n))
cols = [c for c in ["review_text", "rating", "pred_sentiment", "sentiment_score", "confidence",
                    "helpful_votes", "date", "product_id", "aspects", "custom_score"] if c in out]
st.dataframe(out[cols], use_container_width=True, hide_index=True)

with st.expander("Model evaluation"):
    for f in ("confusion_matrix.png", "feature_ablation.png", "feature_importance.png"):
        p = Path("reports") / f
        if p.exists():
            st.image(str(p))
    res = Path("reports/results.csv")
    if res.exists():
        st.dataframe(pd.read_csv(res), hide_index=True)
