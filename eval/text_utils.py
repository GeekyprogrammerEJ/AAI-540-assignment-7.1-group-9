"""Tiny shared text helpers (tokenizer + stopwords). Stdlib only."""

from __future__ import annotations

import re
from typing import List

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small, domain-aware stopword list. Kept short on purpose: scripture queries
# are short and over-aggressive filtering hurts recall.
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
    "be", "been", "being", "as", "at", "by", "for", "from", "on", "that", "this",
    "these", "those", "it", "its", "with", "about", "into", "than", "then",
    "what", "which", "who", "whom", "how", "why", "when", "where", "does", "do",
    "did", "you", "your", "he", "she", "they", "his", "her", "them", "i", "me",
    "my", "we", "us", "our", "him", "will", "shall", "can", "could", "would",
    "should", "may", "might", "must", "not", "no", "so", "if", "but", "out",
    "up", "down", "over", "such", "one", "ones", "us", "tell", "say", "says",
    "said", "describe", "explain", "according",
}


def tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    toks = _TOKEN_RE.findall(text.lower())
    toks = [t for t in toks if len(t) > 1]
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks
