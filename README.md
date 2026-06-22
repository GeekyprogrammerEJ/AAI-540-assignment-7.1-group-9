# RAG Knowledge System for Sanskrit Scriptures — MLOps on AWS SageMaker

AAI-540 final project (Group 9). An end-to-end **MLOps implementation** for a Retrieval-Augmented
Generation (RAG) system that answers natural-language questions about the **Bhagavad Gita**
and **Srimad Bhagavatam** — retrieving relevant verses from both texts and generating a
grounded, cited answer. This repository contains the **SageMaker MLOps pipeline** (feature
store, model registry, deployment, monitoring, CI/CD) and the project documentation.

> Author: Evin Joy · University of San Diego, AAI-540 Machine Learning Operations.
> Design document: [`docs/AAI-540_ML_Design_Document_Group9.pdf`](docs/AAI-540_ML_Design_Document_Group9.pdf).

---

## Architecture

```
                         scripture text (.txt)  ──►  S3 (rag/dataset/)
                                                          │
                  clean + chunk (800/100) + BGE-base embeddings ──► FAISS indexes (S3 rag/artifacts/)
                                                          │
        ┌─────────────────────────────────────────────────┼───────────────────────────────┐
        │                                                  │                                │
  SageMaker Feature Store                          Model Registry                   Batch Transform
 (scripture-verse-embeddings)              (model package + Model Card)        (BGE retrieve + Qwen generate)
                                                          │                                │
                                                          ▼                                ▼
                                  SageMaker Pipeline:  Validate ─► Evaluate (quality gate) ─► Register
                                                          │
                                  CloudWatch dashboard  +  embedding data-drift report
```

The retriever is `BAAI/bge-base-en-v1.5` (768-dim embeddings, FAISS); the generator is
`Qwen/Qwen2.5-1.5B-Instruct`. The corpus (~18,000 verses) and the FAISS artifacts live in
**S3** (`s3://<bucket>/rag/`), as documented in the design document.

## MLOps components (this repo)

| Notebook (`mlops/`) | MLOps capability | Rubric demo item |
|---------------------|------------------|------------------|
| `EDA_and_Charts.ipynb` | corpus + embedding data visualizations | data exploration |
| `Phase2_FeatureStore.ipynb` | SageMaker Feature Store feature group | feature store |
| `Phase3_ModelRegistry.ipynb` | model package + Model Card | model registry |
| `Phase4_Deployment.ipynb` | batch inference (+ endpoint) | batch / endpoint output |
| `Phase5_Monitoring.ipynb` | CloudWatch dashboard + data-drift report | monitoring |
| `Phase6_CICD_Pipeline.ipynb` | SageMaker Pipeline DAG (success + failure) | CI/CD |

All notebooks are **boto3-only** (no SageMaker SDK dependency) and run in SageMaker Studio
JupyterLab with the `LabRole` execution role, region `us-east-1`. Sample batch-inference
output is in [`mlops/batch_answers/`](mlops/batch_answers/).

## Run order

1. **EDA_and_Charts** — visualize the corpus + embeddings.
2. **Phase2_FeatureStore** — build + ingest the `scripture-verse-embeddings` feature group.
3. **Phase3_ModelRegistry** — package the RAG model, register it, write a Model Card.
4. **Phase4_Deployment** — batch-transform inference (full grounded answers).
5. **Phase5_Monitoring** — CloudWatch dashboard + embedding data-quality/drift report.
6. **Phase6_CICD_Pipeline** — SageMaker Pipeline with a quality gate; run pass + fail.

## Evaluation results

Dense BGE retriever scored on a 25-question gold set (macro-averaged): **Recall@5 0.67**,
**MRR@5 0.51**, **nDCG@10 0.55**, **Hit@10 0.81**. The deployed system's batch-transform
answers reach a **grounding score of 0.80** (mean max embedding-cosine of each answer to its
retrieved context) — confirming answers stay anchored to retrieved scripture.

## Key engineering notes

- **Real-time LLM serving is CPU-bound:** Qwen on CPU takes ~3 min/answer > SageMaker's hard
  60s `InvokeEndpoint` limit, so full answers are served via **Batch Transform** (no cap).
- **Container fixes for deployment:** pin `transformers==4.37.0` / `sentence-transformers==2.7.0`
  (a bare upgrade breaks the HF toolkit vs torch 2.1.0), and set
  `SAGEMAKER_MODEL_SERVER_WORKERS=1` (default 1/vCPU OOMs a 16 GB box with 4 Qwen copies).
- **Feature Store ingestion:** values must be newline-free (`ValueAsString` regex `.*`).
- **CI/CD quality gate:** the pipeline's Evaluate step fails (and blocks registration) when the
  retrieval/grounding score is below threshold — demonstrated in both green and red runs.

## Repository layout

```
.
├── mlops/               SageMaker MLOps notebooks (EDA + Phases 2-6) + sample batch outputs
├── eval/                retrieval + grounding evaluation harness, gold set, and reports
├── docs/                ML design document (PDF), video script, setup plan, screenshot guide
├── .gitignore
└── README.md
```

The `eval/` harness scores retrieval (Precision/Recall/MRR/nDCG over a 25-question gold set)
and answer grounding. Run the dense system with
`python eval/run_eval.py --repo <FinalMLProject> --retriever faiss`; a pure-Python BM25
`--retriever lexical` baseline needs no heavy deps. Reports land in `eval/reports/`.

> Data and large model artifacts (`*.faiss`, `*.pkl`, `model.tar.gz`) are stored in **S3**,
> not committed to git (see the design document for S3 paths).

## Author

Evin Joy — AAI-540 final project (Group 9).
