# RAG Retrieval Evaluation — `faiss`

- **Retriever:** faiss
- **Repo:** `/Users/evinjoy/Documents/sandiego/project/AAI-540-Machine-Learning-Operations/FinalMLProject`
- **Gold questions:** 25 (BG-scored: 20, SB-scored: 6)
- **k values:** 1, 3, 5, 10

Metrics are macro-averaged over queries. BG matches on `(chapter, verse_id)`; SB on `(canto, chapter)`.

## BG

| metric | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| precision | 0.350 | 0.200 | 0.170 | 0.090 |
| recall | 0.325 | 0.525 | 0.725 | 0.775 |
| f1 | 0.333 | 0.285 | 0.271 | 0.160 |
| hit | 0.350 | 0.550 | 0.750 | 0.800 |
| mrr | 0.350 | 0.425 | 0.472 | 0.480 |
| map | 0.350 | 0.408 | 0.460 | 0.467 |
| ndcg | 0.350 | 0.443 | 0.530 | 0.547 |

## SB

| metric | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| precision | 0.500 | 0.389 | 0.433 | 0.467 |
| recall | 0.194 | 0.306 | 0.472 | 0.722 |
| f1 | 0.278 | 0.330 | 0.396 | 0.541 |
| hit | 0.500 | 0.667 | 0.833 | 0.833 |
| mrr | 0.500 | 0.583 | 0.625 | 0.625 |
| map | 0.500 | 0.278 | 0.332 | 0.408 |
| ndcg | 0.500 | 0.357 | 0.441 | 0.547 |

## OVERALL

| metric | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| precision | 0.385 | 0.244 | 0.231 | 0.177 |
| recall | 0.295 | 0.474 | 0.667 | 0.763 |
| f1 | 0.321 | 0.295 | 0.300 | 0.248 |
| hit | 0.385 | 0.577 | 0.769 | 0.808 |
| mrr | 0.385 | 0.462 | 0.508 | 0.513 |
| map | 0.385 | 0.378 | 0.430 | 0.453 |
| ndcg | 0.385 | 0.423 | 0.510 | 0.547 |

## Per-question hit@10

| id | index | hit | question |
|---|---|---|---|
| q01 | bg | ❌ | What does Krishna say about performing your duty without attachment to |
| q02 | bg | ✅ | How does the Gita define yoga as equanimity or evenness of mind in act |
| q03 | bg | ✅ | What does Krishna teach about the soul being eternal, unborn, and neve |
| q04 | bg | ✅ | How does dwelling on the objects of the senses lead to lust, anger, an |
| q05 | bg | ✅ | How can a single unrestrained sense carry away a person's intelligence |
| q06 | bg | ✅ | Why should work be performed as a sacrifice or yajna rather than for o |
| q07 | bg | ✅ | Is it better to do one's own duty imperfectly than to do another's dut |
| q08 | bg | ❌ | When does Krishna say He descends or incarnates into the world? |
| q09 | bg | ✅ | Is the mind a friend or an enemy of the self? |
| q10 | bg | ✅ | Is it actually possible to control the restless mind, and how? |
| q11 | bg | ✅ | What four kinds of pious people begin to worship Krishna? |
| q12 | bg | ❌ | What determines where the soul goes at the moment of death? |
| q13 | bg | ✅ | What simple offering of a leaf, flower, fruit, or water will Krishna a |
| q14 | bg | ✅ | What does Krishna promise to provide for those who worship Him with ex |
| q15 | bg | ✅ | What qualities make a devotee especially dear to Krishna? |
| q16 | bg | ✅ | What are the three modes of material nature? |
| q17 | bg | ✅ | What kinds of food are favored by those in the mode of goodness? |
| q18 | bg | ✅ | What is Krishna's final instruction about abandoning all duties and su |
| q19 | bg | ✅ | How are the living entities described as eternal fragmental parts of K |
| q20 | sb | ✅ | Tell me about the boy devotee Prahlada and his unwavering devotion to  |
| q21 | sb | ✅ | Who was Dhruva Maharaja and how did he attain the Lord through penance |
| q22 | sb | ✅ | What is the story of Gajendra, the elephant who was delivered by the L |
| q23 | sb | ✅ | How was Ajamila saved at the time of death by chanting the name of Nar |
| q24 | sb | ✅ | What did the sage Kapila teach about Sankhya philosophy and devotional |
| q25 | bg | ❌ | What are the processes of devotional service, such as hearing and chan |
| q25 | sb | ❌ | What are the processes of devotional service, such as hearing and chan |
