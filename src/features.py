"""Feature engineering: three groups so they can be compared in an ablation study.

  stats    - text statistics (length, punctuation, caps, emojis)
  lexicon  - sentiment lexicon scores (own scorer + VADER/TextBlob if installed)
  meta     - review metadata (helpful votes, verified, age, weekday, reviewer activity)

NOTE: `rating` is deliberately NOT a feature. The sentiment label is derived
from the rating, so using it would be target leakage.
"""
import re

import numpy as np
import pandas as pd

from .cleaning import clean_text
from .lexicon import lexicon_scores

try:  # optional
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    _VADER = SentimentIntensityAnalyzer()
except Exception:
    _VADER = None
try:  # optional
    from textblob import TextBlob
except Exception:
    TextBlob = None

_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def _stat_features(raw: pd.Series, tokens: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=raw.index)
    out["n_chars"] = raw.str.len()
    out["n_words"] = tokens.map(len)
    out["n_sentences"] = raw.str.count(r"[.!?]+").clip(lower=1)
    out["avg_word_len"] = tokens.map(lambda t: np.mean([len(w) for w in t]) if t else 0.0)
    out["n_exclaim"] = raw.str.count("!")
    out["n_question"] = raw.str.count(r"\?")
    raw_words = raw.str.split()
    out["caps_ratio"] = raw_words.map(
        lambda ws: sum(1 for w in ws if len(w) > 1 and w.isupper()) / max(len(ws), 1)
    )
    out["n_emoji"] = raw.map(lambda s: len(_EMOJI.findall(s)))
    return out


def _lexicon_features(raw: pd.Series, tokens: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame([lexicon_scores(t) for t in tokens], index=raw.index)
    if _VADER is not None:
        v = raw.map(_VADER.polarity_scores).apply(pd.Series)
        out["vader_compound"], out["vader_pos"] = v["compound"], v["pos"]
        out["vader_neg"], out["vader_neu"] = v["neg"], v["neu"]
    if TextBlob is not None:
        tb = raw.map(lambda s: TextBlob(s).sentiment)
        out["tb_polarity"] = tb.map(lambda x: x.polarity)
        out["tb_subjectivity"] = tb.map(lambda x: x.subjectivity)
    return out


def _meta_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if "helpful_votes" in df:
        out["helpful_votes_log"] = np.log1p(pd.to_numeric(df["helpful_votes"], errors="coerce").fillna(0))
    if "verified" in df:
        out["verified"] = df["verified"].astype(float)
    if "date" in df:
        d = pd.to_datetime(df["date"], errors="coerce")
        out["review_age_days"] = (d.max() - d).dt.days
        out["day_of_week"] = d.dt.dayofweek
    if "reviewer_id" in df:
        out["reviewer_n_reviews"] = df.groupby("reviewer_id")["reviewer_id"].transform("count")
    return out


def build_features(df: pd.DataFrame):
    """Return (feature_frame, groups) where groups maps group name -> column list."""
    raw = df["review_text"].fillna("").astype(str)
    tokens = raw.map(clean_text).str.split()
    tokens = tokens.map(lambda t: t if isinstance(t, list) else [])

    stats = _stat_features(raw, tokens)
    lex = _lexicon_features(raw, tokens)
    meta = _meta_features(df)

    feats = pd.concat([lex, stats, meta], axis=1).replace([np.inf, -np.inf], np.nan)
    feats = feats.fillna(feats.median(numeric_only=True)).fillna(0)
    groups = {"lexicon": list(lex.columns), "stats": list(stats.columns), "meta": list(meta.columns)}
    return feats, groups
