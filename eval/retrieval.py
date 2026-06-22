"""Retrievers under one interface so the eval harness is model-agnostic.

* ``LexicalRetriever`` -- pure-Python BM25 over the index-map texts. Needs only
  the ``*_index_map.pkl`` files (no faiss / torch / network). This is the
  baseline and lets the whole harness run anywhere, today.
* ``FaissRetriever`` -- the real system: BAAI/bge-base-en-v1.5 embeddings +
  the project's FAISS indexes. Mirrors ``rag_engine.py`` (over-fetch then sort).
  Heavy deps are imported lazily so this module always imports.

Both expose the same surface:
    r.search("bg", question, k) -> list[RetrievedItem]   # best-first
    r.search_bg(question, k) / r.search_sb(question, k)

Result *keys* (used for matching against the gold set):
    BG -> (chapter, verse_id)        e.g. ("2", "47")
    SB -> (canto, chapter)           e.g. ("canto7", "5")
"""

from __future__ import annotations

import math
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import config
from text_utils import tokenize

Key = Tuple[str, str]


@dataclass
class RetrievedItem:
    index: str          # "bg" or "sb"
    key: Key            # (chapter, verse_id) or (canto, chapter)
    score: float
    text: str
    meta: dict = field(default_factory=dict)


def item_key(index: str, doc: dict) -> Key:
    """Derive the gold-matching key from an index-map entry."""
    if index == "bg":
        return (str(doc.get("chapter")), str(doc.get("verse_id")))
    return (str(doc.get("canto")), str(doc.get("chapter")))


def load_maps(repo_dir: Path) -> Dict[str, list]:
    with open(repo_dir / config.BG_MAP, "rb") as f:
        bg = pickle.load(f)
    with open(repo_dir / config.SB_MAP, "rb") as f:
        sb = pickle.load(f)
    return {"bg": bg, "sb": sb}


# --------------------------------------------------------------------------- #
# BM25 baseline                                                               #
# --------------------------------------------------------------------------- #

class _BM25:
    """Minimal BM25 (Okapi) over a list of texts. Pure Python."""

    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.N = len(texts)
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0

        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        df: Dict[str, int] = defaultdict(int)
        for idx, toks in enumerate(self.doc_tokens):
            tf: Dict[str, int] = defaultdict(int)
            for t in toks:
                tf[t] += 1
            for t, c in tf.items():
                self.postings[t].append((idx, c))
                df[t] += 1

        # BM25 idf with the +1 inside the log to keep it non-negative.
        self.idf: Dict[str, float] = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }

    def search(self, query: str, top_n: int) -> List[Tuple[int, float]]:
        q_terms = tokenize(query)
        scores: Dict[int, float] = defaultdict(float)
        for t in q_terms:
            if t not in self.postings:
                continue
            idf = self.idf[t]
            for idx, tf in self.postings[t]:
                dl = self.doc_len[idx]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_n]


class LexicalRetriever:
    name = "lexical"

    def __init__(self, repo_dir: Path):
        self.repo_dir = repo_dir
        self.maps = load_maps(repo_dir)
        self._bm25 = {
            idx: _BM25([d["text"] for d in self.maps[idx]]) for idx in ("bg", "sb")
        }

    def search(self, index: str, question: str, k: int) -> List[RetrievedItem]:
        out: List[RetrievedItem] = []
        for doc_idx, score in self._bm25[index].search(question, k):
            doc = self.maps[index][doc_idx]
            out.append(
                RetrievedItem(
                    index=index,
                    key=item_key(index, doc),
                    score=float(score),
                    text=doc["text"],
                    meta={kk: doc.get(kk) for kk in ("chapter", "verse_id", "canto")},
                )
            )
        return out

    def search_bg(self, q: str, k: int) -> List[RetrievedItem]:
        return self.search("bg", q, k)

    def search_sb(self, q: str, k: int) -> List[RetrievedItem]:
        return self.search("sb", q, k)


# --------------------------------------------------------------------------- #
# FAISS semantic retriever (the real system)                                  #
# --------------------------------------------------------------------------- #

class FaissRetriever:
    name = "faiss"

    def __init__(self, repo_dir: Path, over_fetch: int = 10):
        # Lazy, heavy imports -- only paid when this retriever is actually used.
        import faiss  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore
        import torch  # type: ignore

        config.require_faiss_files(repo_dir)
        self.repo_dir = repo_dir
        self.over_fetch = over_fetch
        self.maps = load_maps(repo_dir)
        self._index = {
            "bg": faiss.read_index(str(repo_dir / config.BG_INDEX)),
            "sb": faiss.read_index(str(repo_dir / config.SB_INDEX)),
        }
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._embedder = SentenceTransformer(config.EMBED_MODEL, device=device)

    def search(self, index: str, question: str, k: int) -> List[RetrievedItem]:
        q_emb = self._embedder.encode(
            [question], normalize_embeddings=True, convert_to_numpy=True
        )
        scores, ids = self._index[index].search(q_emb, k * self.over_fetch)
        out: List[RetrievedItem] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            doc = self.maps[index][idx]
            out.append(
                RetrievedItem(
                    index=index,
                    key=item_key(index, doc),
                    score=float(score),
                    text=doc["text"],
                    meta={kk: doc.get(kk) for kk in ("chapter", "verse_id", "canto")},
                )
            )
        out.sort(key=lambda r: r.score, reverse=True)
        return out[:k]

    def search_bg(self, q: str, k: int) -> List[RetrievedItem]:
        return self.search("bg", q, k)

    def search_sb(self, q: str, k: int) -> List[RetrievedItem]:
        return self.search("sb", q, k)


def get_retriever(name: str, repo_dir: Path):
    name = name.lower()
    if name == "lexical":
        return LexicalRetriever(repo_dir)
    if name == "faiss":
        return FaissRetriever(repo_dir)
    raise ValueError(f"Unknown retriever '{name}'. Use 'lexical' or 'faiss'.")
