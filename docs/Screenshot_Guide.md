# Screenshot Guide — what to capture, from which notebook cell / console

Each item lists the **source** (notebook + cell, or console page) and **what should be visible**.
Notebook paths are under `project/completed/`. Cell numbers are 0-indexed as they appear in the
notebook. "Section" = the markdown heading just above the code cell.

Two captures per item where useful: the **notebook cell output** (proof it ran) AND the
**AWS console page** (visual for the video).

---

## 1. Data in S3
- **Console — S3:** open `s3://sagemaker-us-east-1-023742837189/rag/` showing `dataset/` + `artifacts/`.
  - Drill into `dataset/bg/` (18 files) and `dataset/sb/` (335) to prove the corpus.

## 2. Feature Store  →  `Phase2_FeatureStore.ipynb`
- **Cell 13** (Section *"6. Ingest the records"*) — output `Done: 2200/2200 ingested, 0 errors`.
- **Cell 15** (Section *"7. Demo — online store get_record"*) — output showing `BG-1-1` and
  `SB-1-1-0` records with metadata + `embedding dim=768 first3=[...]`. **← key feature-store proof.**
- **Cell 17** (Section *"8. Offline store / Glue + Athena table"*) — output with Glue database
  `sagemaker_featurestore`, the table name, and the full feature-definitions list.
- **Console — SageMaker → Feature Store:** the `scripture-verse-embeddings` feature group detail
  page (shows online + offline store enabled).

## 3. Model Registry  →  `Phase3_ModelRegistry.ipynb`
- **Cell 8** (Section *"3. Part A — Model Package Group"*) — `describe_model_package_group` output
  (name `rag-bhagavad-gita-srimad-bhagavatam`, status Completed, description).
- **Cell 11** (Section *"4. Part B — Model Package"*) — `describe_model_package` output showing the
  **InferenceSpecification** (container image, ModelDataUrl, content types, instance types), status
  Completed, ModelApprovalStatus Approved.
- **Cell 14** (Section *"5. Part C — Model Card"*) — `describe_model_card` output + the printed
  **Model Card Content** JSON (algorithm, hyperparameters, owner, intended use).
- **Console — SageMaker → Model registry:** the model group + version 1; and **Model dashboard →
  Model cards** showing the card.

## 4. Deployment + Batch Inference  →  `Phase4_Deployment.ipynb` (+ batch answers file)
- **Cell 6** (Section *"3. Deploy to a real-time endpoint"*) — output ending in
  `Endpoint InService: rag-ep-...` **← proof the model deploys.**
- **Batch answers:** open `completed/Phase4_batch_answers.md` — show at least the **karma yoga**
  (BG 5.4/6.46) and **Prahlada** (SB canto 7) answers with citations. **← batch-inference output.**
  - (Optional console: S3 `rag/batch/output/batch_input.jsonl.out`.)

## 5. Monitoring  →  `Phase5_Monitoring.ipynb`
- **Cell 5** (Section *"2. Infrastructure monitoring — CloudWatch dashboard"*) — output
  `Dashboard created: RAG-System-Monitoring` + the console URL.
- **Cell 7** (Section *"2b. Pull real host metrics"*) — the table showing **CPU/Memory per job**
  (the 97% OOM vs 73% stable comparison). **← strong infra-monitoring evidence.**
- **Cell 11** (Section *"4. Data-quality / drift monitoring report"*) — the printed drift report JSON.
- **Cell 12** — the summary table (baseline vs current norm + text-length) + `Report written to s3://...`.
- **Console — CloudWatch → Dashboards → `RAG-System-Monitoring`:** the live dashboard with the
  metric graphs. **← required infrastructure dashboard.**

## 6. CI/CD Pipeline DAG (BOTH states)  →  `Phase6_CICD_Pipeline.ipynb`
- **Cell 11** (Section *"5. Run #1 — SUCCESS"*) — output `Final: Succeeded` with ValidateData /
  EvaluateModel / RegisterModel all Succeeded.
- **Cell 13** (Section *"6. Run #2 — FAILURE"*) — output `Final: Failed`, `EvaluateModel Failed
  ... exit code: 1`.
- **Cell 15** (Section *"7. Summary"*) — both execution ARNs + statuses.
- **Console — SageMaker Studio → Pipelines → `rag-cicd-pipeline` → Executions:**
  - **Green DAG** — execution `pru483utilyf` (all 3 nodes green). **← required success state.**
  - **Red DAG** — execution `zy2rohxuw15f` (EvaluateModel red, RegisterModel not run). **← required failed state.**

---

## Priority (if short on time, these are the rubric-critical ones)
1. Feature group page + `get_record` (Phase 2 cell 15)
2. Model package describe + Model Card (Phase 3 cells 11, 14)
3. Batch answers (Phase4_batch_answers.md)
4. CloudWatch dashboard (console)
5. **Both pipeline DAGs — green + red** (Studio Pipelines) ← most-missed item
6. S3 data layout

## Notes
- Start Lab fresh — the Feature Store, Model Registry, dashboard, and both pipeline executions
  **persist**, so just open the console and screenshot (no re-running needed).
- The live endpoint is gone (deleted to save budget); the `InService` proof is already in the
  Phase 4 notebook output (cell 6), which is sufficient.
