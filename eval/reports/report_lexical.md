# RAG Retrieval Evaluation — `lexical`

- **Retriever:** lexical
- **Repo:** `/Users/evinjoy/Documents/sandiego/project/AAI-540-Machine-Learning-Operations/FinalMLProject`
- **Gold questions:** 25 (BG-scored: 20, SB-scored: 6)
- **k values:** 1, 3, 5, 10

Metrics are macro-averaged over queries. BG matches on `(chapter, verse_id)`; SB on `(canto, chapter)`.

## BG

| metric | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| precision | 0.500 | 0.233 | 0.140 | 0.085 |
| recall | 0.450 | 0.600 | 0.600 | 0.725 |
| f1 | 0.467 | 0.330 | 0.224 | 0.151 |
| hit | 0.500 | 0.650 | 0.650 | 0.750 |
| mrr | 0.500 | 0.558 | 0.558 | 0.570 |
| map | 0.500 | 0.525 | 0.525 | 0.544 |
| ndcg | 0.500 | 0.553 | 0.553 | 0.594 |

## SB

| metric | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| precision | 0.667 | 0.500 | 0.467 | 0.483 |
| recall | 0.333 | 0.611 | 0.667 | 0.833 |
| f1 | 0.417 | 0.513 | 0.512 | 0.544 |
| hit | 0.667 | 0.833 | 0.833 | 1.000 |
| mrr | 0.667 | 0.750 | 0.750 | 0.778 |
| map | 0.667 | 0.505 | 0.532 | 0.567 |
| ndcg | 0.667 | 0.595 | 0.629 | 0.697 |

## OVERALL

| metric | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| precision | 0.538 | 0.295 | 0.215 | 0.177 |
| recall | 0.423 | 0.603 | 0.615 | 0.750 |
| f1 | 0.455 | 0.372 | 0.290 | 0.241 |
| hit | 0.538 | 0.692 | 0.692 | 0.808 |
| mrr | 0.538 | 0.603 | 0.603 | 0.618 |
| map | 0.538 | 0.520 | 0.527 | 0.549 |
| ndcg | 0.538 | 0.562 | 0.570 | 0.618 |

## Per-question hit@10

| id | index | hit | question |
|---|---|---|---|
| q01 | bg | ✅ | What does Krishna say about performing your duty without attachment to |
| q02 | bg | ✅ | How does the Gita define yoga as equanimity or evenness of mind in act |
| q03 | bg | ✅ | What does Krishna teach about the soul being eternal, unborn, and neve |
| q04 | bg | ✅ | How does dwelling on the objects of the senses lead to lust, anger, an |
| q05 | bg | ✅ | How can a single unrestrained sense carry away a person's intelligence |
| q06 | bg | ✅ | Why should work be performed as a sacrifice or yajna rather than for o |
| q07 | bg | ✅ | Is it better to do one's own duty imperfectly than to do another's dut |
| q08 | bg | ✅ | When does Krishna say He descends or incarnates into the world? |
| q09 | bg | ✅ | Is the mind a friend or an enemy of the self? |
| q10 | bg | ✅ | Is it actually possible to control the restless mind, and how? |
| q11 | bg | ✅ | What four kinds of pious people begin to worship Krishna? |
| q12 | bg | ❌ | What determines where the soul goes at the moment of death? |
| q13 | bg | ✅ | What simple offering of a leaf, flower, fruit, or water will Krishna a |
| q14 | bg | ✅ | What does Krishna promise to provide for those who worship Him with ex |
| q15 | bg | ❌ | What qualities make a devotee especially dear to Krishna? |
| q16 | bg | ✅ | What are the three modes of material nature? |
| q17 | bg | ❌ | What kinds of food are favored by those in the mode of goodness? |
| q18 | bg | ❌ | What is Krishna's final instruction about abandoning all duties and su |
| q19 | bg | ✅ | How are the living entities described as eternal fragmental parts of K |
| q20 | sb | ✅ | Tell me about the boy devotee Prahlada and his unwavering devotion to  |
| q21 | sb | ✅ | Who was Dhruva Maharaja and how did he attain the Lord through penance |
| q22 | sb | ✅ | What is the story of Gajendra, the elephant who was delivered by the L |
| q23 | sb | ✅ | How was Ajamila saved at the time of death by chanting the name of Nar |
| q24 | sb | ✅ | What did the sage Kapila teach about Sankhya philosophy and devotional |
| q25 | bg | ❌ | What are the processes of devotional service, such as hearing and chan |
| q25 | sb | ✅ | What are the processes of devotional service, such as hearing and chan |
