"""
preprocessing.py
-----------------
Shared text-cleaning logic used by BOTH the training script and the live API.

Keeping this in one place (instead of copy-pasted inside a notebook) matters:
if the API cleaned text differently than the training script did, the model
would silently perform worse on real requests than on the test set.
"""

import re
import string


def clean_text(text: str) -> str:
    """Lowercase and strip noise (URLs, HTML, punctuation, digits, brackets).

    Args:
        text: Raw input string (a news headline/article body).

    Returns:
        A cleaned, lowercase string ready for vectorization.
    """
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)                 # remove [bracketed] text
    text = re.sub(r"https?://\S+|www\.\S+", "", text)   # remove URLs
    text = re.sub(r"<.*?>+", "", text)                  # remove HTML tags
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)  # punctuation
    text = re.sub(r"\n", " ", text)                     # newlines -> space
    text = re.sub(r"\w*\d\w*", "", text)                # words containing digits
    text = re.sub(r"\s+", " ", text).strip()             # collapse whitespace
    return text
