"""A small, dependency-free sentiment lexicon scorer with negation and intensifiers.

This is a lightweight stand-in for VADER / TextBlob / the Opinion Lexicon so the
project runs with only pandas + scikit-learn. features.py also adds VADER and
TextBlob features automatically when those packages are installed.
For a stronger result, swap POS/NEG for the full Opinion Lexicon word lists.
"""

POS = set(
    """good great excellent amazing awesome love loved loves lovely perfect fantastic
    wonderful best happy nice beautiful fast easy comfortable recommend recommended
    worth smooth sturdy reliable impressed impressive superb delicious fresh helpful
    pleasant satisfied durable brilliant solid super outstanding decent""".split()
)
NEG = set(
    """bad terrible awful horrible worst hate hated poor disappointing disappointed
    broken useless waste slow cheap flimsy defective faulty late damaged rude
    overpriced refund annoying stale expensive uncomfortable noisy difficult fail
    failed failure cracked leaks scam junk pathetic disappointment""".split()
)
NEGATORS = {"not", "no", "never", "none", "can", "hardly", "barely", "without", "nothing"}
# "can" is only a negator in "can not" (cleaning expands "can't"), handled below.
INTENSIFIERS = {
    "very": 1.3, "really": 1.3, "extremely": 1.5, "absolutely": 1.5, "totally": 1.3,
    "so": 1.2, "quite": 1.1, "slightly": 0.7, "somewhat": 0.7, "fairly": 0.8,
}


def _is_negated(window):
    for i, w in enumerate(window):
        if w in {"not", "no", "never", "none", "hardly", "barely", "without", "nothing"}:
            return True
        if w == "can" and i + 1 < len(window) and window[i + 1] == "not":
            return True
    return False


def lexicon_scores(tokens):
    """Return lexicon features for a list of cleaned tokens."""
    score, pos, neg, negated = 0.0, 0, 0, 0
    for i, tok in enumerate(tokens):
        if tok not in POS and tok not in NEG:
            continue
        val = 1.0 if tok in POS else -1.0
        window = tokens[max(0, i - 3):i]
        if _is_negated(window):
            val = -0.8 * val  # "not good" is negative but weaker than "bad"
            negated += 1
        mult = max([INTENSIFIERS.get(w, 1.0) for w in window] + [1.0])
        score += val * mult
        if val > 0:
            pos += 1
        else:
            neg += 1
    n = max(len(tokens), 1)
    return {
        "lex_score": score / (n ** 0.5),
        "lex_raw": score,
        "lex_pos_count": pos,
        "lex_neg_count": neg,
        "lex_negated_count": negated,
        "lex_pos_ratio": pos / n,
        "lex_neg_ratio": neg / n,
    }
