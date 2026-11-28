"""Generate a SYNTHETIC review dataset so the pipeline runs end to end.

Replace it with a real dataset (Amazon Fine Food Reviews, Flipkart, Yelp...) for
your final results: python -m src.train --input data/your_file.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

POS_ADJ = ["excellent", "great", "amazing", "fantastic", "perfect", "very good", "wonderful", "superb", "really nice"]
NEG_ADJ = ["terrible", "awful", "poor", "disappointing", "horrible", "really bad", "useless", "flimsy", "very slow"]
ASPECTS = ["battery life", "delivery", "price", "build quality", "packaging", "customer support", "sound quality", "design"]
PRODUCTS = ["P001", "P002", "P003", "P004", "P005"]

POS_T = [
    "The {a} is {adj}.", "I love the {a}.", "The {a} was {adj}, highly recommend.",
    "Really happy with the {a}.", "Worth every rupee, the {a} is {adj}.", "The {a} is not bad at all.",
]
NEG_T = [
    "The {a} is {adj}.", "I hate the {a}.", "The {a} was {adj}, very disappointed.",
    "Not happy with the {a}.", "The {a} is not good at all.", "Would not recommend, the {a} was {adj}.",
    "Waste of money.",
]
NEU_T = ["It is okay, nothing special.", "Average product for the price.", "Does the job but nothing more.", "Decent, not great and not bad."]


def _sent(rng, templates, adjs):
    t = templates[rng.integers(len(templates))]
    return t.format(a=ASPECTS[rng.integers(len(ASPECTS))], adj=adjs[rng.integers(len(adjs))])


def gen_text(rng, rating):
    # 12% label noise: text sentiment drifts one star from the rating
    r = int(np.clip(rating + (rng.choice([-1, 1]) if rng.random() < 0.12 else 0), 1, 5))
    n_pos, n_neg, n_neu = {
        5: (rng.integers(2, 4), 0, 0),
        4: (rng.integers(1, 3), int(rng.random() < 0.25), 0),
        3: (1, 1, int(rng.random() < 0.7)),
        2: (int(rng.random() < 0.25), rng.integers(1, 3), 0),
        1: (0, rng.integers(2, 4), 0),
    }[r]
    parts = [_sent(rng, POS_T, POS_ADJ) for _ in range(n_pos)]
    parts += [_sent(rng, NEG_T, NEG_ADJ) for _ in range(n_neg)]
    parts += [NEU_T[rng.integers(len(NEU_T))] for _ in range(n_neu)]
    rng.shuffle(parts)
    if rating == 1 and rng.random() < 0.35:
        parts[0] = parts[0].upper()
    text = " ".join(parts)
    if rating == 5 and rng.random() < 0.4:
        text += " Loved it!!! \U0001F60D"
    if rating == 1 and rng.random() < 0.4:
        text += " Never again!!! \U0001F621"
    return text


def main(n=4000, seed=42, out="data/reviews_sample.csv"):
    rng = np.random.default_rng(seed)
    ratings = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.08, 0.07, 0.12, 0.30, 0.43])
    texts = [gen_text(rng, int(r)) for r in ratings]
    n_words = np.array([len(t.split()) for t in texts])
    helpful = rng.poisson(0.5 + 0.08 * n_words + np.where(ratings <= 2, 1.5, 0))
    base = pd.Timestamp("2026-11-27")
    df = pd.DataFrame({
        "review_id": range(n),
        "product_id": rng.choice(PRODUCTS, n),
        "reviewer_id": [f"U{rng.integers(1, 800):04d}" for _ in range(n)],
        "review_text": texts,
        "rating": ratings,
        "helpful_votes": helpful,
        "verified": (rng.random(n) < 0.85).astype(int),
        "date": [base - pd.Timedelta(days=int(d)) for d in rng.integers(0, 730, n)],
    })
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} synthetic reviews to {out}")


if __name__ == "__main__":
    main()
