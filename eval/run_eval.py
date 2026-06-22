"""Run the RAG retrieval evaluation and write JSON + Markdown reports.

Examples
--------
# Baseline, no heavy deps, against a checked-out repo:
python run_eval.py --repo /path/to/FinalMLProject --retriever lexical

# The real semantic system (needs faiss + sentence-transformers + torch):
python run_eval.py --repo /path/to/FinalMLProject --retriever faiss

# Add answer-grounding (needs a generator; gracefully skipped if unavailable):
python run_eval.py --repo /path/to/FinalMLProject --retriever faiss --with-generation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import config
import metrics
from retrieval import RetrievedItem, get_retriever

HERE = Path(__file__).resolve().parent
METRIC_FAMILIES = ["precision", "recall", "f1", "hit", "mrr", "map", "ndcg"]


# --------------------------------------------------------------------------- #
# gold set                                                                    #
# --------------------------------------------------------------------------- #

def load_gold(path: Path) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def relevant_set(item: dict, index: str):
    return {tuple(map(str, ref)) for ref in item.get(index, [])}


# --------------------------------------------------------------------------- #
# evaluation                                                                  #
# --------------------------------------------------------------------------- #

def eval_retrieval(retriever, gold: List[dict], ks: List[int]) -> dict:
    kmax = max(ks)
    per_query: List[dict] = []

    for item in gold:
        for index in ("bg", "sb"):
            relevant = relevant_set(item, index)
            if not relevant:
                continue
            ranked: List[RetrievedItem] = retriever.search(
                index, item["question"], kmax
            )
            ranked_keys = [r.key for r in ranked]

            row = {"id": item["id"], "index": index, "question": item["question"]}
            for k in ks:
                row.update(metrics.evaluate_query(ranked_keys, relevant, k))
            # keep the top retrieved keys for eyeballing / debugging
            row["retrieved_top"] = [list(r.key) for r in ranked[: min(5, kmax)]]
            row["relevant"] = [list(r) for r in sorted(relevant)]
            per_query.append(row)

    def agg(rows):
        clean = [
            {k: v for k, v in r.items()
             if k not in ("id", "index", "question", "retrieved_top", "relevant")}
            for r in rows
        ]
        return metrics.aggregate(clean)

    bg_rows = [r for r in per_query if r["index"] == "bg"]
    sb_rows = [r for r in per_query if r["index"] == "sb"]
    return {
        "per_index": {
            "bg": agg(bg_rows),
            "sb": agg(sb_rows),
            "overall": agg(per_query),
        },
        "per_query": per_query,
        "counts": {"bg_queries": len(bg_rows), "sb_queries": len(sb_rows)},
    }


# --------------------------------------------------------------------------- #
# optional: answer grounding (needs a generator)                             #
# --------------------------------------------------------------------------- #

def run_generation_grounding(retriever, gold: List[dict]) -> dict:
    """Generate an answer per question (Qwen, as in rag_engine) and score how
    well it is grounded in the retrieved context. Gracefully returns a skip
    notice if the generation stack is unavailable."""
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as e:  # pragma: no cover - depends on environment
        return {"skipped": True, "reason": f"generation deps unavailable: {e}"}

    embedder = getattr(retriever, "_embedder", None)
    if embedder is None:
        return {"skipped": True, "reason": "grounding needs the faiss retriever"}

    from grounding import grounding_report

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    llm = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)

    def clean(t, n=900):
        return t.replace("\n", " ")[:n]

    rows = []
    for item in gold:
        bg_ctx = [clean(r.text) for r in retriever.search_bg(item["question"], 2)]
        sb_ctx = [clean(r.text) for r in retriever.search_sb(item["question"], 2)]
        contexts = bg_ctx + sb_ctx
        prompt = (
            "You are a spiritual knowledge assistant. Use ONLY the provided "
            "context.\n\nQUESTION:\n" + item["question"] + "\n\nBG CONTEXT:\n"
            + "\n\n".join(bg_ctx) + "\n\nSB CONTEXT:\n" + "\n\n".join(sb_ctx)
            + "\n\nANSWER:\n"
        )
        inputs = tok(prompt, return_tensors="pt", truncation=True,
                     max_length=2048).to(device)
        with torch.no_grad():
            out = llm.generate(**inputs, max_new_tokens=120, do_sample=False)
        answer = tok.decode(out[0], skip_special_tokens=True).split("ANSWER:")[-1].strip()
        rep = grounding_report(answer, contexts, embedder=embedder)
        rep.update({"id": item["id"]})
        rows.append(rep)

    agg = metrics.aggregate(
        [{k: v for k, v in r.items() if k != "id"} for r in rows]
    )
    return {"skipped": False, "aggregate": agg, "per_query": rows}


# --------------------------------------------------------------------------- #
# reporting                                                                   #
# --------------------------------------------------------------------------- #

def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def metrics_table(agg: dict, ks: List[int]) -> str:
    head = "| metric | " + " | ".join(f"@{k}" for k in ks) + " |"
    sep = "|" + "---|" * (len(ks) + 1)
    lines = [head, sep]
    for fam in METRIC_FAMILIES:
        cells = [_fmt(agg.get(f"{fam}@{k}")) for k in ks]
        lines.append(f"| {fam} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_markdown(result: dict, meta: dict) -> str:
    ks = meta["ks"]
    out = [
        f"# RAG Retrieval Evaluation — `{meta['retriever']}`",
        "",
        f"- **Retriever:** {meta['retriever']}",
        f"- **Repo:** `{meta['repo_dir']}`",
        f"- **Gold questions:** {meta['n_questions']} "
        f"(BG-scored: {result['counts']['bg_queries']}, "
        f"SB-scored: {result['counts']['sb_queries']})",
        f"- **k values:** {', '.join(map(str, ks))}",
        "",
        "Metrics are macro-averaged over queries. BG matches on "
        "`(chapter, verse_id)`; SB on `(canto, chapter)`.",
        "",
    ]
    for index in ("bg", "sb", "overall"):
        out += [f"## {index.upper()}", "", metrics_table(result["per_index"][index], ks), ""]

    if meta.get("grounding") is not None:
        g = meta["grounding"]
        out += ["## Answer grounding", ""]
        if g.get("skipped"):
            out += [f"_Skipped: {g.get('reason')}_", ""]
        else:
            agg = g["aggregate"]
            out += [
                "| metric | value |", "|---|---|",
                f"| lexical_grounding | {_fmt(agg.get('lexical_grounding'))} |",
                f"| embedding_grounding_max | {_fmt(agg.get('embedding_grounding_max'))} |",
                f"| embedding_grounding_mean | {_fmt(agg.get('embedding_grounding_mean'))} |",
                "",
            ]

    out += [
        "## Per-question hit@" + str(max(ks)),
        "",
        "| id | index | hit | question |", "|---|---|---|---|",
    ]
    for r in result["per_query"]:
        hit = r.get(f"hit@{max(ks)}")
        mark = "✅" if hit else "❌"
        out.append(f"| {r['id']} | {r['index']} | {mark} | {r['question'][:70]} |")
    out.append("")
    return "\n".join(out)


def print_summary(result: dict, ks: List[int]) -> None:
    k = 5 if 5 in ks else max(ks)
    kk = max(ks)
    print(f"\n{'index':<8} {'P@'+str(k):>8} {'R@'+str(k):>8} "
          f"{'MRR@'+str(kk):>9} {'nDCG@'+str(kk):>10}")
    print("-" * 46)
    for index in ("bg", "sb", "overall"):
        a = result["per_index"][index]
        print(f"{index:<8} {_fmt(a.get(f'precision@{k}')):>8} "
              f"{_fmt(a.get(f'recall@{k}')):>8} {_fmt(a.get(f'mrr@{kk}')):>9} "
              f"{_fmt(a.get(f'ndcg@{kk}')):>10}")


# --------------------------------------------------------------------------- #
# main                                                                        #
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=None, help="dir with the index artifacts")
    ap.add_argument("--retriever", default="lexical", choices=["lexical", "faiss"])
    ap.add_argument("--ks", type=int, nargs="+", default=list(config.DEFAULT_KS))
    ap.add_argument("--gold", default=str(HERE / "gold_set.jsonl"))
    ap.add_argument("--out", default=str(HERE / "reports"))
    ap.add_argument("--limit", type=int, default=None, help="evaluate first N questions")
    ap.add_argument("--with-generation", action="store_true",
                    help="also score answer grounding (faiss + generator)")
    args = ap.parse_args(argv)

    repo_dir = config.resolve_repo_dir(args.repo)
    gold = load_gold(Path(args.gold))
    if args.limit:
        gold = gold[: args.limit]

    print(f"Loading '{args.retriever}' retriever from {repo_dir} ...", file=sys.stderr)
    retriever = get_retriever(args.retriever, repo_dir)

    print(f"Evaluating {len(gold)} questions at k={args.ks} ...", file=sys.stderr)
    result = eval_retrieval(retriever, gold, args.ks)

    grounding = None
    if args.with_generation:
        print("Running answer-grounding ...", file=sys.stderr)
        grounding = run_generation_grounding(retriever, gold)

    meta = {
        "retriever": args.retriever,
        "repo_dir": str(repo_dir),
        "ks": args.ks,
        "n_questions": len(gold),
        "grounding": grounding,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"report_{args.retriever}.json"
    md_path = out_dir / f"report_{args.retriever}.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "result": result}, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(build_markdown(result, meta))

    print_summary(result, args.ks)
    print(f"\nWrote {md_path}\n      {json_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
