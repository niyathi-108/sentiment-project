"""Sorting / ranking of scored reviews, plus keyword-based aspect tagging."""
import re

import numpy as np
import pandas as pd

ASPECTS = {
    "battery": ["battery", "charge", "charging", "backup"],
    "delivery": ["delivery", "shipping", "arrived", "courier", "late"],
    "price": ["price", "cheap", "expensive", "cost", "worth", "money", "rupee", "overpriced"],
    "quality": ["quality", "build", "sturdy", "flimsy", "durable", "broken"],
    "packaging": ["packaging", "package", "box", "packed"],
    "support": ["support", "service", "refund", "replacement", "warranty"],
    "sound": ["sound", "audio", "bass", "volume"],
    "design": ["design", "look", "looks", "color", "size", "fit"],
}
_PATTERNS = {a: re.compile(r"\b(?:" + "|".join(k) + r")\b") for a, k in ASPECTS.items()}


def detect_aspects(text: str) -> str:
    t = str(text).lower()
    return "|".join(a for a, p in _PATTERNS.items() if p.search(t))


def add_aspects(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["aspects"] = df["review_text"].map(detect_aspects)
    return df


def custom_score(df, w_sent=0.5, w_help=0.3, w_recent=0.2) -> pd.Series:
    """Blend of |sentiment strength|, normalised helpful votes and recency (all 0-1)."""
    sent = df["sentiment_score"].abs()
    help_log = np.log1p(df["helpful_votes"].fillna(0)) if "helpful_votes" in df else pd.Series(0.0, index=df.index)
    help_n = help_log / max(help_log.max(), 1e-9)
    if "date" in df:
        age = (df["date"].max() - df["date"]).dt.days.fillna(0)
        recent = 1 - age / max(age.max(), 1)
    else:
        recent = pd.Series(0.0, index=df.index)
    return w_sent * sent + w_help * help_n + w_recent * recent


# label -> (column, ascending)
SORT_OPTIONS = {
    "Most positive": ("sentiment_score", False),
    "Most negative": ("sentiment_score", True),
    "Highest model confidence": ("confidence", False),
    "Most helpful": ("helpful_votes", False),
    "Newest first": ("date", False),
    "Oldest first": ("date", True),
    "Longest (most detailed)": ("n_words", False),
    "Rating high to low": ("rating", False),
    "Rating low to high": ("rating", True),
    "Custom score": ("custom_score", False),
}


def sort_reviews(df, option, weights=(0.5, 0.3, 0.2)) -> pd.DataFrame:
    col, asc = SORT_OPTIONS[option]
    df = df.copy()
    if col == "custom_score":
        df["custom_score"] = custom_score(df, *weights)
    return df.sort_values(col, ascending=asc, kind="stable")
