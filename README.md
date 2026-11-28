# Sentiment analysis of reviews: feature engineering + sorting

Classifies reviews as negative / neutral / positive, compares feature groups
(does engineering features beat plain TF-IDF?), and lets you sort and filter reviews
by sentiment, confidence, helpfulness, recency, length, aspect or a custom score.

## Run it

```bash
pip install -r requirements.txt
python -m src.make_sample_data            # synthetic data, for a first run only
python -m src.train --input data/reviews_sample.csv
streamlit run app.py
```

Use a real dataset for your submission: put the CSV in `data/` and run
`python -m src.train --input data/your_file.csv`. Column names are mapped
automatically (Amazon Fine Food Reviews works as is). The dataset needs review text
and a star rating (IMDB 50K has no stars, so prefer Amazon, Yelp or Flipkart).

## Structure

```
src/cleaning.py    text cleaning (keeps negations, expands "don't" -> "do not")
src/lexicon.py     negation-aware lexicon scorer (no external packages)
src/features.py    3 feature groups: lexicon, text stats, metadata
src/train.py       ablation study, model comparison, scoring of all reviews, plots
src/ranking.py     aspect tagging, custom score, sort options
app.py             Streamlit UI
reports/           results.csv, confusion matrix, ablation + importance plots, top words
```

## Feature groups (the core of the project)

| Group | Features |
|---|---|
| Text stats | chars, words, sentences, avg word length, `!` and `?` counts, ALL-CAPS ratio, emoji count |
| Lexicon | own scorer (pos/neg counts, negated count, ratios, score); VADER + TextBlob if installed |
| Metadata | log helpful votes, verified flag, review age, weekday, reviewer activity |
| Text vectors | TF-IDF unigrams + bigrams (bigrams capture "not good") |

## Experiments (`reports/results.csv`)

1. TF-IDF only (baseline) -> 2. + lexicon -> 3. + text stats -> 4. + metadata
-> 5. LinearSVC on everything -> 6. engineered features only (no text), gradient boosting.

## Things to mention in your report

- **Leakage:** `rating` is not a feature because the label is derived from it. Reviewer
  average rating is also risky, since it includes the review's own rating.
- **Class imbalance:** neutral (3-star) reviews are rare and hard; use macro F1 and
  `class_weight="balanced"`, and read the per-class F1 columns.
- **Metadata can look unhelpful** on synthetic data; judge it on your real dataset.
- Scores in the app come from the model applied to all reviews, including training
  rows (the `split` column marks them). Use test rows for honest evaluation.

## Extensions

Sentence-BERT embeddings, XGBoost, lemmatization with NLTK, aspect-based sentiment
(per-aspect scoring instead of keyword tags), a "try your own review" box in the app.
