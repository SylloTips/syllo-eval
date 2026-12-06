# RQ3 multi-gold lists

Inputs of `syllo-exp analyze multi-gold` and of the last block of `significance`: contextual precision on lists of 80
and 320 ERB documents (about 200k and 800k tokens), judged on 2026-11-29 (batch 1, 31 questions) and 2026-11-30
(batch 2, 10 questions). They are derived from the run's own files, without document text or the judges' reasons.

- **Questions:** the 41 ERB questions with at least three gold documents that the 10-question pilot did not use.
- **Lists:** retrieval candidates of the ERB index (hybrid search), screened in rank order with Jev 1.14 (TypeSafe AI).
  A candidate became a distractor when all three of its scores were below 0.3: support for the expected answer,
  applicability to the question, and help answering it. Each question has two nested lists: its golds at slots
  round((j + 0.5) · n / k) in a seeded order, the first n − k distractors around them. The analyses use these frozen
  lists, not a new screening.
- **Judges:** Gemini 3.8 Flash. Per-document Syllo-eval judged each document of the 320 list in its own call (its 80
  list is a subset of those calls; 729 verdicts came from the campaign's verdict store and were not paid). Syllo-eval
  SC and DeepEval judged each list in one call. One attempt per list: DeepEval's 17 misaligned lists were not
  re-scored and count as failed.

| File | Content |
|---|---|
| `lists.json` | per question: id, ERB type, batch, gold document ids, and the ordered document ids of the 80 and 320 lists |
| `verdicts.csv` | one row per judged unit: judge, question, list size (lists) or document (per-document), whether it was a paid call, status, failure, verdicts in list order (`1` relevant), input, cached input and output tokens, latency in seconds |
| `gold-review.csv` | the review of the 203 golds against the expected answer: label (`supports`, `background`) and whether it was ambiguous |
| `blind-labels.csv` | 107 documents labelled by Claude subagents that saw only the question, the expected answer and the document: label (`supports`, `background`, `unrelated`), ambiguity, and the sample categories the document was drawn from |
| `deepeval-accepted-distractors.csv` | DeepEval's 24 accepted distractors on its complete lists: slot, nearest gold slot and its verdict, and the word overlap of the verdict's reason with the documents 4 slots before to 4 after (best offset first among ties) |
