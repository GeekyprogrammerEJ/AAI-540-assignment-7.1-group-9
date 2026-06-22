# RAG Evaluation Harness

Retrieval-quality and answer-grounding evaluation for the Bhagavad Gita +
Srimad Bhagavatam RAG system. This is the **Precision@k / Recall@k / grounding**
evaluation called for in the ML Design Document, which the codebase did not yet
have.

It is intentionally **self-contained** — it adds a new `eval/` package and does
not modify `rag_engine.py`, `ragApi.py`, or the notebook.

## What it measures

| Axis | Metrics | Needs |
|------|---------|-------|
| **Retrieval quality** | Precision@k, Recall@k, F1@k, Hit@k, MRR@k, MAP@k, nDCG@k | index maps only |
| **Answer grounding** (faithfulness / anti-hallucination) | lexical overlap, embedding cosine (answer ↔ retrieved context) | embedder (+ generator) |

Metrics are reported **per index**, because the system retrieves from two
separate FAISS indexes with different granularity:

- **Bhagavad Gita** — verse-level, matched on `(chapter, verse_id)`
- **Srimad Bhagavatam** — chunk-level, matched on `(canto, chapter)`

## Two retrievers, one harness

The harness is retriever-agnostic so you can run it **anywhere today** and also
score the real model:

- **`lexical`** — a pure-Python BM25 baseline over the indexed texts. No
  `faiss`, `torch`, or downloads. Runs in ~1s. Serves as a **baseline** and a
  smoke test of the whole pipeline.
- **`faiss`** — the actual system: `BAAI/bge-base-en-v1.5` embeddings + the
  project's FAISS indexes (mirrors `rag_engine.py`). Requires the heavy deps.

Comparing the two answers the key question: *how much does semantic retrieval
actually beat keyword matching here?* (E.g. "final instruction about surrender"
misses BG 18.66 on keywords but should hit it semantically.)

## Quick start

```bash
cd eval
pip install -r requirements.txt          # for tests + faiss run; baseline needs nothing extra

# 1) Validate the metric math (no models needed):
pytest -q

# 2) Baseline retrieval eval (point --repo at a checkout that has the
#    *_index_map.pkl files, i.e. the FinalMLProject dir):
python run_eval.py --repo /path/to/FinalMLProject --retriever lexical

# 3) The real semantic system:
python run_eval.py --repo /path/to/FinalMLProject --retriever faiss

# 4) Add answer-grounding (generates answers with Qwen, scores faithfulness):
python run_eval.py --repo /path/to/FinalMLProject --retriever faiss --with-generation
```

`--repo` can also be supplied via the `RAG_REPO` env var. Reports are written to
`eval/reports/report_<retriever>.{md,json}` and a summary prints to the console.

## Ground truth (`gold_set.jsonl`)

25 curated questions. Each line:

```json
{"id": "q01", "question": "...", "tags": ["..."],
 "bg": [["2","47"]], "sb": [["canto7","5"]]}
```

`bg` lists relevant `[chapter, verse_id]` pairs; `sb` lists relevant
`[canto, chapter]` pairs; either may be empty. **Every referenced verse was
verified to exist in the shipped index maps** before inclusion, and the BG
verses are well-known canonical teachings (e.g. 2.47 karma-yoga, 18.66
surrender, 9.26 leaf/flower/fruit/water). SB references point to the cantos and
chapters where each narrative actually concentrates (Prahlada → canto 7,
Dhruva → canto 4, Gajendra → canto 8, Ajamila → canto 6, Kapila → canto 3).

To extend it, append more JSONL lines — no code changes required.

## Interpreting the numbers

- **Precision@k is capped by how many relevant items exist.** Most BG questions
  have 1–2 relevant verses, so the ceiling for P@5 is 0.2–0.4. Read BG precision
  alongside **MRR / nDCG / Hit@k**, which reward ranking the right verse highly.
- **Recall@k** is the headline retrieval-quality number: of the relevant
  verses/chapters, how many surfaced in the top-k.
- **Grounding** in `[0,1]`: higher = the answer's content is traceable to the
  retrieved verses. Low grounding flags hallucination — the design doc's
  "hallucination rate" signal. It does **not** judge theological correctness;
  that still needs human review.

## Files

| File | Purpose |
|------|---------|
| `metrics.py` | Pure IR metrics (Precision/Recall/F1/Hit/MRR/MAP/nDCG) + aggregation |
| `retrieval.py` | `LexicalRetriever` (BM25) and `FaissRetriever` under one interface |
| `grounding.py` | Lexical + embedding faithfulness estimators |
| `gold_set.jsonl` | 25 verified question → relevant-verse labels |
| `run_eval.py` | CLI: run retrieval (+ optional generation), write reports |
| `config.py` | Paths to index artifacts, model name, default k values |
| `text_utils.py` | Shared tokenizer + stopwords |
| `test_metrics.py`, `test_grounding.py` | Unit tests (run with `pytest`) |

## Limitations / honest notes

- SB relevance is judged at **chapter** granularity (the chunks aren't
  verse-aligned), so SB scores are coarser than BG's.
- The lexical baseline is meant to be *beaten*; it is not the system under test.
- Grounding metrics approximate faithfulness; they complement, not replace,
  human evaluation of correctness and clarity.
