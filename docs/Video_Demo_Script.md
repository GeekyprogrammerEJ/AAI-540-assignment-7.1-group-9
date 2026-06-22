# Video Demonstration Script — Group 2 RAG System (AAI-540)

**Target length:** 10–13 min (rubric: ≤10 min is ideal, 10–15 acceptable)
**Format:** screencast + voice narration, exported to `.mp4`
**Presenters:** 2 (split below; adjust names). Each presents an equal portion.
**Required demo items (all covered):** business use case + architecture · feature store ·
infrastructure monitoring dashboard · model/data monitoring report · CI/CD DAG (success +
failed) · model registry · batch inference / endpoint outputs · future improvements + risks.

> Tip: record each section as its own clip, then stitch — easier to keep within time and to
> swap presenters cleanly. Have the screenshots/console tabs pre-opened so there's no waiting.

---

## Scene 0 — Intro & business use case  (Presenter A · ~1:00)

**Show:** title slide → one architecture diagram.

**Say:**
> "Hi, we're Group 2. We built a production-style ML system that answers natural-language
> questions about two Sanskrit scriptures — the Bhagavad Gita and the Srimad Bhagavatam —
> using Retrieval-Augmented Generation. The business problem: these texts hold ~18,000 verses,
> and finding the verses that answer a conceptual question like 'what is karma yoga?' is slow
> and keyword search doesn't work, because the right verses rarely contain the query words.
> Our system semantically retrieves the relevant verses from both books and generates a
> grounded, cited answer. Today we'll walk the full MLOps pipeline on AWS SageMaker: data and
> feature store, model registry, deployment and inference, monitoring, and a CI/CD pipeline."

**Architecture diagram to show (draw in slides):**
```
S3 (text + FAISS) -> Feature Store -> Model Registry -> Batch Transform (BGE + Qwen)
                                  -> CloudWatch + drift report
                                  -> SageMaker Pipeline (Validate -> Evaluate gate -> Register)
```

---

## Scene 1 — Data & Feature Store  (Presenter A · ~1:30)

**Show:** S3 console (`rag/dataset/`, `rag/artifacts/`) → SageMaker Studio → Feature Store →
`scripture-verse-embeddings` feature group → run/scroll Phase 2 notebook `get_record` output.

**Say:**
> "All data lives in S3 — the raw scripture text and the derived FAISS retrieval artifacts.
> The core feature is a 768-dimension embedding from the BGE sentence-transformer, computed per
> verse for the Gita and per chunk for the Bhagavatam. We catalog these in a SageMaker Feature
> Store feature group, `scripture-verse-embeddings`, with online and offline stores. Each record
> has a composite key plus hierarchical metadata — book, chapter, canto, text, and tags — so the
> embeddings are discoverable and reusable, not locked inside the index files. Here's a live
> `GetRecord` returning a verse's metadata and its 768-dim embedding."

**Screenshot checklist:** feature group detail page · `GetRecord` output (cell 7) · feature
definitions list (cell 8).

---

## Scene 2 — Model Registry  (Presenter A · ~1:30)

**Show:** SageMaker → Model Registry → group `rag-bhagavad-gita-srimad-bhagavatam` → version 1
detail → Model Card.

**Say:**
> "The RAG system is versioned in the SageMaker Model Registry. The model package bundles the
> FAISS indexes and the inference handler; the BGE and Qwen weights load from Hugging Face at
> container start to keep the artifact small. The package records the container image, the model
> artifact in S3, supported content types, and instance types — and it's marked Approved. We
> also wrote a Model Card documenting the algorithm — BGE retrieval plus Qwen-1.5B generation —
> the hyperparameters, the input features, the owner, intended use, and the evaluation metrics.
> This is how a future engineer understands and trusts the model."

**Screenshot checklist:** `describe_model_package_group` · `describe_model_package` (inference
spec) · Model Card content.

---

## Scene 3 — Deployment & batch inference outputs  (Presenter B · ~2:00)

**Show:** Phase 4 notebook — endpoint reaching `InService`, then the **Batch Transform job
Completed** + the answers (`completed/Phase4_batch_answers.md`).

**Say:**
> "For serving we hit a real engineering constraint worth showing. Qwen on a CPU instance takes
> about three minutes per answer, but SageMaker real-time endpoints have a hard 60-second limit —
> so a real-time LLM endpoint deploys but can't return answers in our CPU-only lab. The right
> tool is **Batch Transform**, which has no 60-second cap. Two fixes were required: pinning
> transformers to match the container's PyTorch, and forcing a single model-server worker so four
> copies of Qwen don't exhaust memory. With those, the batch job runs and produces real grounded
> answers. Here's the output: for 'what is karma yoga?' it retrieves Gita 5.4 and 6.46 and
> generates an accurate answer; for the story of Prahlada it correctly retrieves Bhagavatam canto
> 7 — where Prahlada actually appears. The retrieval is semantically correct, and every answer
> cites its source verses."

**Screenshot checklist:** endpoint `InService` line · batch job `Completed` · 2 answers with
BG/SB citations.

---

## Scene 4 — Monitoring: infrastructure + data/model  (Presenter B · ~2:00)

**Show:** CloudWatch → Dashboards → `RAG-System-Monitoring` → the host CPU/Memory + invocation
widgets. Then the Phase 5 notebook: host-metrics table and the data-quality/drift report.

**Say:**
> "We monitor all three layers. For **infrastructure**, this CloudWatch dashboard tracks endpoint
> invocations, model latency, errors, and batch-transform host CPU and memory. And the metrics
> actually told the deployment story — the four-worker configuration peaked at 97% memory and got
> OOM-killed, while the single-worker fix sat at 73% and completed. For **model quality**, our
> eval harness reports Precision@k, Recall@k, and answer-grounding — low grounding is our
> hallucination signal. For **data quality**, this report compares baseline versus current-window
> embedding statistics; because embeddings are L2-normalized to about 1.0, any norm shift would
> immediately flag a broken embedding pipeline or data drift."

**Screenshot checklist:** CloudWatch dashboard (graphs) · host-metrics table (97% vs 73%) ·
data-quality report JSON / summary table.

---

## Scene 5 — CI/CD pipeline DAG: success AND failure  (Presenter B · ~2:00)

**Show:** SageMaker Studio → Pipelines → `rag-cicd-pipeline` → Executions → open the **green**
execution graph, then the **red/failed** execution graph (`EvaluateModel` failed).

**Say:**
> "Finally, CI/CD. We built a SageMaker Pipeline — a DAG of Validate, Evaluate, and Register.
> The Evaluate step is a **quality gate**: if the retrieval/grounding score drops below threshold,
> the step fails and the pipeline stops, so a regressed model is never registered or deployed.
> Here's a successful run — all three steps green, the model gets registered. And here's a failed
> run: we passed a score below threshold, the quality gate fails at EvaluateModel, the DAG goes
> red, and RegisterModel never executes. GitHub Actions triggers the lightweight CI on every push;
> this pipeline is the metric-gated CD stage."

**Screenshot checklist:** green DAG (3 steps Succeeded) · red DAG (EvaluateModel Failed,
RegisterModel not run).

---

## Scene 6 — Future improvements & risks  (Presenter A · ~1:00)

**Show:** closing slide (bullets).

**Say:**
> "To wrap up — future improvements: add more scriptures and multilingual support, semantic
> reranking to lift retrieval precision, a GPU serving path so we can offer real-time answers
> within the 60-second limit, and a user-feedback loop to keep improving quality. Key risks:
> scalability and cost — CPU generation is batch-only and GPU raises cost; technical fragility —
> the container needs careful dependency pinning and worker tuning; and ethical risk — this is
> religious-text interpretation, so the system stays educational and always cites its sources,
> never claiming authority. Thanks for watching."

---

## Time budget (≈11 min)

| Scene | Presenter | Time |
|-------|-----------|------|
| 0 Intro + architecture | A | 1:00 |
| 1 Data + Feature Store | A | 1:30 |
| 2 Model Registry | A | 1:30 |
| 3 Deployment + batch outputs | B | 2:00 |
| 4 Monitoring | B | 2:00 |
| 5 CI/CD DAG (success + fail) | B | 2:00 |
| 6 Future + risks | A | 1:00 |
| **Total** | A≈5:00 / B≈6:00 | **~11:00** |

> Rebalance if needed (e.g. A takes Scene 5, B takes Scene 2) so the split is even. Each
> presenter should narrate roughly half.

## Pre-record checklist

- [ ] Start Lab + refresh credentials; confirm Feature Store, Model Registry, dashboard, and
      both pipeline executions are visible in the console.
- [ ] Pre-open browser tabs: S3, Feature Store, Model Registry, CloudWatch dashboard, Pipelines.
- [ ] Have `completed/Phase4_batch_answers.md` and the Phase 5 report open for the output shots.
- [ ] Test mic; record at 1080p; keep each clip focused.
- [ ] Export `.mp4`; write up this script as the required outline/transcript.
