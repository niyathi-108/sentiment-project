"""Train and compare feature sets, then score every review for the ranking app.

Usage (from the project root):
    python -m src.make_sample_data                      # optional: synthetic data
    python -m src.train --input data/reviews_sample.csv
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .cleaning import clean_text
from .data import load_reviews
from .features import build_features
from .ranking import add_aspects

LABELS = ["negative", "neutral", "positive"]


def to_label(r):
    return "negative" if r <= 2 else "neutral" if r == 3 else "positive"


def logreg():
    return LogisticRegression(max_iter=3000, class_weight="balanced")


# (name, use_tfidf, engineered groups, model factory, has predict_proba)
EXPERIMENTS = [
    ("1. TF-IDF only | LogReg", True, [], logreg, True),
    ("2. + lexicon | LogReg", True, ["lexicon"], logreg, True),
    ("3. + lexicon + text stats | LogReg", True, ["lexicon", "stats"], logreg, True),
    ("4. + lexicon + stats + metadata | LogReg", True, ["lexicon", "stats", "meta"], logreg, True),
    ("5. All features | LinearSVC", True, ["lexicon", "stats", "meta"],
     lambda: LinearSVC(class_weight="balanced"), False),
    ("6. Engineered only (no text) | HistGB", False, ["lexicon", "stats", "meta"],
     lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=42), True),
]


def main(args):
    root = Path(args.root)
    for sub in ("models", "reports", "data"):
        (root / sub).mkdir(exist_ok=True)

    df = load_reviews(args.input, args.max_rows)
    df["label"] = df["rating"].map(to_label)
    clean = df["review_text"].map(clean_text)
    feats, groups = build_features(df)
    print(f"{len(df)} reviews | label counts: {df['label'].value_counts().to_dict()}")

    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, stratify=df["label"], random_state=42)
    split = np.array(["train"] * len(df), dtype=object)
    split[te] = "test"

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)
    tfidf.fit(clean.iloc[tr])
    X_text = tfidf.transform(clean)

    dense_cols = groups["lexicon"] + groups["stats"] + groups["meta"]
    scaler = StandardScaler().fit(feats.iloc[tr][dense_cols])
    D = scaler.transform(feats[dense_cols])
    col_idx = {c: i for i, c in enumerate(dense_cols)}

    def design(use_text, used_groups):
        cols = [col_idx[c] for g in used_groups for c in groups[g]]
        parts = [X_text] if use_text else []
        if cols:
            parts.append(sparse.csr_matrix(D[:, cols]))
        X = sparse.hstack(parts).tocsr()
        return X if use_text else X.toarray()

    rows, fitted = [], {}
    y = df["label"].values
    for name, use_text, used, factory, has_proba in EXPERIMENTS:
        X = design(use_text, used)
        model = factory().fit(X[tr], y[tr])
        pred = model.predict(X[te])
        per_class = f1_score(y[te], pred, labels=LABELS, average=None)
        rows.append({
            "experiment": name,
            "accuracy": accuracy_score(y[te], pred),
            "macro_f1": f1_score(y[te], pred, average="macro"),
            **{f"f1_{l}": f for l, f in zip(LABELS, per_class)},
        })
        fitted[name] = (model, X, use_text, used, has_proba)
        print(f"{name:45s} acc={rows[-1]['accuracy']:.3f} macroF1={rows[-1]['macro_f1']:.3f}")

    results = pd.DataFrame(rows)
    results.to_csv(root / "reports" / "results.csv", index=False)

    # ---- best probabilistic model is used to score all reviews --------------
    prob_rows = results[[fitted[n][4] for n in results["experiment"]]]
    best_name = prob_rows.sort_values("macro_f1", ascending=False).iloc[0]["experiment"]
    model, X_best, use_text, used, _ = fitted[best_name]
    print(f"\nBest probabilistic model: {best_name}")
    pred_te = model.predict(X_best[te])
    print(classification_report(y[te], pred_te, labels=LABELS, digits=3))

    proba = model.predict_proba(X_best)
    classes = list(model.classes_)
    p = pd.DataFrame(proba, columns=[f"prob_{c}" for c in classes], index=df.index)
    scored = df.copy()
    scored["pred_sentiment"] = np.array(classes)[proba.argmax(1)]
    scored["confidence"] = proba.max(1)
    scored = pd.concat([scored, p], axis=1)
    scored["sentiment_score"] = scored["prob_positive"] - scored["prob_negative"]
    scored["lex_score"] = feats["lex_score"].values
    scored["n_words"] = feats["n_words"].values
    scored["split"] = split
    scored = add_aspects(scored)
    scored.to_csv(root / "data" / "scored_reviews.csv", index=False)

    joblib.dump({"tfidf": tfidf, "scaler": scaler, "dense_cols": dense_cols, "model": model,
                 "groups": groups, "use_text": use_text, "used_groups": used, "name": best_name},
                root / "models" / "sentiment_model.joblib")

    # ---- plots --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y[te], pred_te, labels=LABELS), display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(root / "reports" / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(results["experiment"][::-1], results["macro_f1"][::-1], color="#3b82f6")
    ax.set_xlabel("Macro F1 (test)")
    ax.set_title("Which feature groups help?")
    fig.tight_layout()
    fig.savefig(root / "reports" / "feature_ablation.png", dpi=150)
    plt.close(fig)

    # LogReg coefficients from experiment 4 (all features): engineered + top words
    lr, _, _, lr_used, _ = fitted[EXPERIMENTS[3][0]]
    n_text = X_text.shape[1]
    eng_names = [c for g in lr_used for c in groups[g]]
    lr_classes = list(lr.classes_)
    coef_pos = lr.coef_[lr_classes.index("positive")]
    eng = pd.Series(coef_pos[n_text:], index=eng_names)
    eng = eng.reindex(eng.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(eng.index, eng.values, color=np.where(eng.values > 0, "#16a34a", "#dc2626"))
    ax.set_title("Engineered features: LogReg coefficient for 'positive'")
    fig.tight_layout()
    fig.savefig(root / "reports" / "feature_importance.png", dpi=150)
    plt.close(fig)

    words = np.array(tfidf.get_feature_names_out())
    top = {}
    for c in ("positive", "negative"):
        co = lr.coef_[lr_classes.index(c)][:n_text]
        top[c] = list(words[np.argsort(co)[::-1][:20]])
    pd.DataFrame(top).to_csv(root / "reports" / "top_words.csv", index=False)
    print("\nSaved: data/scored_reviews.csv, models/, reports/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/reviews_sample.csv")
    ap.add_argument("--root", default=".")
    ap.add_argument("--max-rows", type=int, default=100000)
    main(ap.parse_args())
