"""Text cleaning for reviews.

Design choice: we do NOT remove stopwords, because words like "not", "no" and
"never" carry the sentiment ("not good" != "good"). Contractions are expanded
so "don't" becomes "do not" and the negation survives.
"""
import html
import re

_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_CLITIC = re.compile(r"'(s|re|ve|ll|d|m)\b")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    """Lowercase, strip HTML/URLs/punctuation, expand negative contractions."""
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = _TAG.sub(" ", t)
    t = _URL.sub(" ", t)
    t = t.lower().replace("’", "'")
    t = t.replace("won't", "will not").replace("can't", "can not").replace("cannot", "can not")
    t = t.replace("n't", " not")
    t = _CLITIC.sub("", t)
    t = _NON_ALPHA.sub(" ", t)
    return _SPACES.sub(" ", t).strip()
