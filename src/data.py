"""Load a review CSV and map common column names to the project's standard names.

Standard columns: review_text, rating (required); helpful_votes, product_id,
reviewer_id, date, verified (optional).
Works directly with Amazon Fine Food Reviews (Text, Score, HelpfulnessNumerator,
ProductId, UserId, Time) and most Kaggle Amazon/Flipkart/Yelp review files.
"""
import pandas as pd

ALIASES = {
    "review_text": ["review_text", "text", "review", "content", "reviewtext", "body"],
    "rating": ["rating", "score", "stars", "overall", "star_rating"],
    "helpful_votes": ["helpful_votes", "helpfulnessnumerator", "helpful", "helpful_vote", "votes"],
    "product_id": ["product_id", "productid", "asin", "product"],
    "reviewer_id": ["reviewer_id", "userid", "user_id", "reviewerid"],
    "date": ["date", "time", "review_date", "unixreviewtime", "timestamp"],
    "verified": ["verified", "verified_purchase"],
}


def load_reviews(path, max_rows=None, seed=42) -> pd.DataFrame:
    raw = pd.read_csv(path)
    lower = {c.lower(): c for c in raw.columns}
    rename = {}
    for std, options in ALIASES.items():
        for o in options:
            if o in lower:
                rename[lower[o]] = std
                break
    df = raw.rename(columns=rename)
    missing = [c for c in ("review_text", "rating") if c not in df.columns]
    if missing:
        raise ValueError(f"Could not find columns for {missing}. Found: {list(raw.columns)}")

    df = df.loc[:, ~df.columns.duplicated()]
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").round()
    df = df.dropna(subset=["review_text", "rating"])
    df = df[df["rating"].between(1, 5)].copy()
    df["rating"] = df["rating"].astype(int)

    if "date" in df.columns:
        if pd.api.types.is_numeric_dtype(df["date"]):
            unit = "ms" if df["date"].max() > 1e11 else "s"
            df["date"] = pd.to_datetime(df["date"], unit=unit, errors="coerce")
        else:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "verified" in df.columns:
        df["verified"] = df["verified"].astype(str).str.lower().isin(["true", "1", "yes", "y"]).astype(int)
    if "review_id" not in df.columns:
        df["review_id"] = range(len(df))

    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
    return df.reset_index(drop=True)
