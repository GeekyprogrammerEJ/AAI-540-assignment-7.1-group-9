# Phase 4 — RAG Batch Inference Results (SageMaker Batch Transform)

**Job:** `rag-transform-1w-20260622-033938` → **Completed**
**Model:** `rag-model-1w-20260622-033938` (HF PyTorch inference DLC, `ml.m5.xlarge`)
**Output:** `s3://sagemaker-us-east-1-023742837189/rag/batch/output/batch_input.jsonl.out`

Full RAG pipeline (BGE-base retrieval over BG + SB FAISS indexes → Qwen2.5-1.5B
generation) running on SageMaker Batch Transform. Retrieval is semantically correct
in every case (e.g. Prahlada → SB canto 7; "true devotee" → BG 12.13-14).

---

## Q1. What is karma yoga?

**Answer:** Karma yoga involves performing actions without attachment to the results,
dedicating them to the Supreme Being, ultimately leading to self-realization and
devotion. It requires giving up the fruits of one's actions and offering them to the
Supreme Brahman or Krishna. This practice aligns one with the renounced order of life,
sannyasa... In Bhagavad-gita, it is described as "giving up the results of one's
activities," which includes dedicating them to the Supreme Lord. Karma yoga emphasizes
detachment and surrender.

**Retrieved** — BG: 5.4 (0.668), 6.46 (0.644) · SB: canto4/22 (0.726), canto3/20 (0.712)

---

## Q2. Who is a true devotee according to the Gita?

**Answer:** A true devotee is someone who is not envious, acts as a kind friend to all
living beings, does not consider themselves a proprietor, has no false ego, experiences
equal happiness and distress, is tolerant, always satisfied, self-controlled, and engages
in devotional service with determination. Their minds and intellects are fixed on the
Lord. Such a devotee is very dear to the Lord.

**Retrieved** — BG: 12.14 (0.759), 12.13 (0.759) · SB: canto2/9 (0.776), canto7/10 (0.773)

---

## Q3. What is the story of Prahlada?

**Answer:** The story of Prahlada revolves around Prahlada Maharaja, a devotee of Lord
Vishnu. He was born into a family of Daityas, but remained a devoted follower of Lord
Vishnu throughout his life. Prahlada's devotion was so strong that even though he was
raised by his father, Hiranyakashipu, who was interested only in material possessions,
Prahlada continued to worship Lord Vishnu.

**Retrieved** — BG: 10.30 (0.623), 18.72 (0.590) · SB: canto7/5 (0.751), canto7/10 (0.745)

---

## Q4. What does the Gita teach about detachment?

**Answer:** Detachment is achieved through practicing Krishna consciousness. One should
engage in nine types of devotional service to the Lord, including hearing about Krishna.
Detachment is a natural outcome of engaging in spiritual practices like Krishna
consciousness. The whole system of aṣṭāṅga dharma (eightfold path) is aimed at achieving
detachment.

**Retrieved** — BG: 4.2 (0.692), 6.35 (0.690) · SB: canto3/3 (0.722), canto1/9 (0.717)

---

## Notes for the write-up / video

- **Path that works:** Batch Transform (no 60s `InvokeEndpoint` limit). Real-time
  endpoint deploys (InService) but can't be invoked because Qwen on CPU takes ~3 min/answer.
- **Two required fixes:** pin `transformers==4.37.0`/`sentence-transformers==2.7.0`
  (avoid breaking the HF toolkit), and `SAGEMAKER_MODEL_SERVER_WORKERS=1` (avoid OOM
  from 4 workers each loading a ~6 GB Qwen copy on a 16 GB instance).
