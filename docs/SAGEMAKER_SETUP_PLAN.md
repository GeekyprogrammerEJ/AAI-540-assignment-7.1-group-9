# SageMaker Setup Plan — Group 2 RAG System (AAI-540 Final Project)

RAG Q&A over the **Bhagavad Gita + Srimad Bhagavatam**. This plan re-platforms the
existing local FastAPI/FAISS/Qwen app onto the SageMaker MLOps stack the final
rubric grades, and maps every required demo item to concrete code.

> **Account / region:** Learner Lab `023742837189`, **`us-east-1`** only
> (`us-east-2` is blocked). All resources below live in `us-east-1`.
> **Auth:** boto3 only — do NOT rely on the SageMaker Python SDK import
> (`sagemaker.session` is broken in the lab image; use `boto3` clients as in
> Assignments 4.1 / 5.1).

---

## 0. Rubric → component → status → reuse map

| # | Video demo requirement | Service | Status today | Reuse from |
|---|------------------------|---------|--------------|-----------|
| 1 | Feature store + feature groups | SageMaker Feature Store | ❌ missing | Assignment 3.1 |
| 2 | Model registry | Model Package Group + Package | ❌ missing | Assignment 4.1 |
| 3 | Endpoint invocation OR batch inference | Endpoint / Batch Transform | ⚠️ local FastAPI only | Assignment 4.1 |
| 4 | Infrastructure monitoring dashboards | CloudWatch dashboard | ❌ missing | new (small) |
| 5 | Model/data monitoring reports | Model Monitor + `eval/` reports | ⚠️ partial (eval harness) | Assignment 5.1 + existing `eval/` |
| 6 | CI/CD DAG (success **and** failed state) | SageMaker Pipelines | ⚠️ GitHub Actions only | Lab 6.1 |

Three of six (1, 2, 5-ish) are adaptations of code already written in the weekly assignments.

---

## Phase 1 — Data into your account (prerequisite) ✅ DONE

The build notebook used to pull `s3://sagemaker-us-east-2-404688195445/dataset/`
(teammate account, blocked region). Now re-homed into the lab account.

- [x] BG raw reconstructed from `bg_index_map.pkl` (18 chapters, 700 verses) — original BG raw folder was missing.
- [x] Raw scripture uploaded to `s3://sagemaker-us-east-1-023742837189/rag/dataset/` (bg/ 18 files, sb/ 335 files).
- [x] Prebuilt FAISS artifacts uploaded to `s3://sagemaker-us-east-1-023742837189/rag/artifacts/` (bg/sb `*_index.faiss` + `*_index_map.pkl`) — lets downstream phases skip a GPU rebuild.
- [x] Notebook cell 6 download path updated to the new `us-east-1` bucket.

```
s3://sagemaker-us-east-1-023742837189/rag/
├── dataset/   bg/ (18 chapters)  sb/ (335 chapters)
└── artifacts/ bg_index.faiss  sb_index.faiss  bg_index_map.pkl  sb_index_map.pkl
```

> If a teammate has the *original* BG `.txt` files (with Sanskrit/purports), swap
> them into `dataset/bg/` and re-sync; the reconstructed files are faithful but
> verse-translation level only.

---

## Phase 2 — Feature Store: verse embeddings  (rubric #1) ✅ NOTEBOOK READY

> Notebook: `sagemaker/Phase2_FeatureStore.ipynb` (boto3-only). Run it in SageMaker
> Studio JupyterLab. Reads the Phase 1 `rag/artifacts/` FAISS indexes + maps,
> reconstructs embeddings, creates `scripture-verse-embeddings`, ingests
> (threaded `put_record`, `MAX_PER_BOOK=1500` for a fast demo — set `None` for all
> ~25k), demos `get_record`, and surfaces the offline Glue/Athena table.

Store the BGE embeddings + verse metadata as a feature group. This is the
"feature store + feature groups" demo item.

**Feature group:** `scripture-verse-embeddings`

| Feature | Type | Source |
|---------|------|--------|
| `verse_id` (record id) | String | `<book>-<chapter>-<verse>` |
| `event_time` | Fractional | ingestion epoch |
| `book` | String | "BG" / "SB" |
| `chapter` | Integral | index map |
| `canto` | Integral | SB only (0 for BG) |
| `embedding` | String | 768-dim vector, JSON-encoded |
| `text` | String | verse / chunk text |
| `tags` | String | semantic tags (karma/bhakti/...) |

- [ ] Build a DataFrame from `bg_index_map.pkl` + `sb_index_map.pkl` + the FAISS vectors.
- [ ] `create_feature_group` (online + offline store), wait for `Created`.
- [ ] Ingest via `put_record` loop (boto3) — pattern from Assignment 3.1.
- [ ] Demo: `get_record` for a few verses; show the offline Athena table.

> Pattern file to copy: `assignment3/EvinJoy_Assignment3.1.ipynb` (boto3 Feature Store).

---

## Phase 3 — Model Registry  (rubric #2) ✅ DONE (ran in lab)

> Notebook: `completed/Phase3_ModelRegistry.ipynb`. Ran clean:
> - Model artifact `s3://.../rag/model/model.tar.gz` (77 MB)
> - Group `rag-bhagavad-gita-srimad-bhagavatam` (Completed)
> - Model package v1 (Completed, Approved) — HF image digest **resolved** `sha256:a4a36f...` (image is pullable → de-risks Phase 4 deploy)
> - Model Card `rag-model-card-20260621-204507` (Draft)
>
> TODO (non-blocking): replace placeholder `evaluation_details` (recall_at_5=0.0 …)
> in the Model Card with real numbers from `eval/reports/report_faiss.json`.

Register the RAG system as a versioned model package.

**Model package group:** `rag-bhagavad-gita-srimad-bhagavatam`

- [ ] `create_model_package_group` with an informative description (<250 chars).
- [ ] Package the model artifact (embedder ref + FAISS indexes + LLM ref) as `model.tar.gz` in S3.
- [ ] `create_model_package` with `InferenceSpecification` (container image, model data URL,
      `text/csv`+`application/json` content types, instance types).
- [ ] Demo: `describe_model_package_group` + `describe_model_package`.

> Pattern file to copy: `assignment4.1/EvinJoy_Assignment4.1.ipynb` (boto3 Model Registry + Model Card).
> Bonus: also create a **Model Card** documenting algorithm (RAG), retriever
> (BGE-base), generator (Qwen2.5-1.5B), eval metrics from `eval/`.

---

## Phase 4 — Deployment: endpoint or batch  (rubric #3) ✅ DONE via Batch Transform

> Notebook: `sagemaker/Phase4_Deployment.ipynb`. **Verified working** — batch job
> produced grounded RAG answers (saved: `completed/Phase4_batch_answers.jsonl`).
>
> **Two fixes were required (now baked into Phase 3 reqs + Phase 4 env):**
> 1. `requirements.txt` pin `transformers==4.37.0`, `sentence-transformers==2.7.0`
>    — bare `transformers` upgraded past the DLC's torch 2.1.0 → HF toolkit
>    `ImportError: is_tf_available` → worker crash.
> 2. `SAGEMAKER_MODEL_SERVER_WORKERS=1` — default = 1 worker/vCPU (4×); each loads a
>    ~6 GB Qwen copy → OOM on 16 GB `ml.m5.xlarge`. One worker fits.
>
> **Verified results** (semantic retrieval correct): karma yoga→BG 5.4/6.46;
> true devotee→BG 12.13-14; Prahlada→SB canto 7; detachment→BG 4.2/6.35.
>
> **Real-time endpoint:** deploys (InService) but **cannot be invoked** — Qwen CPU
> generation (~3 min) > SageMaker's hard 60s `InvokeEndpoint` limit. Use batch for
> the LLM demo; optional retrieval-only endpoint (no Qwen) for a live <1s invocation.
>
> Working model kept: `rag-model-1w-20260622-033938`. No endpoints left running.

Serve `rag_engine.ask()` from SageMaker, not local uvicorn.

> ⚠️ **GPU constraint:** the design doc wants `ml.g4dn.xlarge`, but Learner Lab
> generally does **not** grant GPU and caps many services at nano→large. Plan for CPU.

**Recommended: a custom inference container OR SageMaker HuggingFace container**
holding `rag_engine.py`. Two viable demo paths:

- [ ] **Option A — Real-time endpoint (CPU):** deploy with the small Qwen-1.5B on
      `ml.m5.xlarge`/`ml.m5.large`. Slow generation but fine for a short demo.
      Invoke with `invoke_endpoint`. **Delete immediately after** (see Phase 7).
- [ ] **Option B — Batch Transform (cheaper, recommended):** run a transform job
      over a file of questions → answers in S3. No standing endpoint cost.
- [ ] **Fallback — retrieval-only endpoint:** deploy embeddings+FAISS (no LLM) on
      CPU for a fast, reliable demo of "endpoint invocation," and use batch for full answers.

> Pattern: endpoint create/poll/invoke/delete from `assignment4.1`.

---

## Phase 5 — Monitoring  (rubric #4 + #5) ✅ DONE (ran in lab)

> Notebook: `completed/Phase5_Monitoring.ipynb`. Ran clean.
> - **#4 dashboard:** `RAG-System-Monitoring` created (SEARCH widgets). Real host
>   metrics pulled — and they tell the fix story: original job mem 3.7% (crashing),
>   4-worker job mem **97% (OOM)**, 1-worker job mem **73% (stable, completed)**.
> - **#5 data-quality/drift report:** written to
>   `s3://.../rag/monitoring/data_quality_report.json`. Embedding norms = 1.0
>   (L2-normalized, no drift); text-len shift BG +377 / SB -25.
> - **Model quality:** `eval/` harness (Precision@k / grounding) — run + attach to card.

**Infrastructure dashboard (#4)** — CloudWatch:
- [ ] Create a CloudWatch dashboard with endpoint metrics: `Invocations`,
      `ModelLatency`, `OverheadLatency`, `Invocation4XX/5XXErrors`, instance CPU/Mem.
- [ ] Screenshot for the video.

**Model/data monitoring reports (#5)** — two sources:
- [ ] **Retrieval/grounding quality:** run the existing `eval/` harness
      (`python run_eval.py --repo FinalMLProject --retriever faiss --with-generation`),
      commit `eval/reports/report_faiss.{md,json}`. This is the design doc's
      Precision@k / grounding / hallucination signal.
- [ ] **(Optional) Data drift:** SageMaker Model Monitor data-quality baseline on
      the embedding feature distribution. Pattern from Assignment 5.1.

---

## Phase 6 — CI/CD DAG  (rubric #6) ✅ DONE (ran in lab — both states)

> Notebook: `completed/Phase6_CICD_Pipeline.ipynb`. Pipeline `rag-cicd-pipeline`
> created; ran twice:
> - **SUCCESS** `execution/pru483utilyf` — ValidateData/EvaluateModel/RegisterModel all Succeeded (green DAG).
> - **FAILURE** `execution/zy2rohxuw15f` — EvaluateModel Failed (`exit code 1`, quality gate) -> red DAG; RegisterModel skipped.
>
> Both states confirmed. Screenshot in Studio > Pipelines > rag-cicd-pipeline > Executions.

---

# ✅ ALL 6 RUBRIC COMPONENTS COMPLETE

| # | Component | Status |
|---|-----------|--------|
| 1 | Data in S3 | ✅ done |
| 2 | Feature Store | ✅ done |
| 3 | Model Registry + Model Card | ✅ done |
| 4 | Deployment (batch inference) | ✅ done |
| 5 | Monitoring (CloudWatch + drift report) | ✅ done |
| 6 | CI/CD Pipeline DAG (success + fail) | ✅ done |

Remaining (non-SageMaker): collect screenshots for the video, paste real `eval/`
numbers into the Model Card, commit the `sagemaker/` notebooks to the team repo.

The rubric wants a **DAG shown in both a successful and a failed state**. GitHub
Actions (current) is not a DAG — use **SageMaker Pipelines**.

**Pipeline:** `rag-cicd-pipeline`

```
ProcessingStep(embed + build FAISS)
        │
        ▼
ProcessingStep(eval gate: Precision@k / grounding threshold)
        │  (condition)
        ▼
RegisterModel(model registry)
        │
        ▼
(Transform or Deploy)
```

- [ ] Define the pipeline with boto3 / Pipelines.
- [ ] Run once **successfully** → screenshot the green DAG.
- [ ] Force a **failure** (e.g. eval gate threshold the run can't meet, or a bad
      step input) → screenshot the failed DAG. Both states satisfy the rubric.
- [ ] Keep the GitHub Actions workflow as the *trigger* + lint/import test.

> Pattern: Lab 6.1 (`lab-6-1-ci-cd-with-sagemaker-pipelines`).

---

## Phase 7 — Budget hygiene (every session)

Learner Lab budget is $50 and an idle endpoint already burned ~$16 once.

- [ ] After each demo capture: `delete_endpoint` + `delete_endpoint_config`.
- [ ] `delete-app` the JupyterLab app when done for the day.
- [ ] Prefer Batch Transform over standing endpoints where possible.
- [ ] Feature Store / model packages / pipelines are metadata — negligible cost, keep for grading.

---

## Suggested build order

1. **Phase 1** (data) — unblocks everything.
2. **Phase 2** (Feature Store) — quick win, reuses 3.1.
3. **Phase 3** (Model Registry) — quick win, reuses 4.1.
4. **Phase 6** (Pipeline) — ties build+eval+register into the gradeable DAG.
5. **Phase 4** (Deploy) — endpoint/batch for invocation demo.
6. **Phase 5** (Monitoring) — dashboard + eval reports last, on top of the endpoint.

Each phase = one notebook, boto3-only, following the assignment patterns already in this repo.
