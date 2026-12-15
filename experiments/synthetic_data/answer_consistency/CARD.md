# Answer consistency pairs: dataset card

This dataset holds 100 questions. Each one is answered twice by the same version of an invented enterprise AI agent,
as if the agent ran twice at different times. In 50 pairs, the two answers are equivalent. In the other 50, they are
not. People say for each pair whether the two answers are equivalent. Syllo-eval's answer consistency metric judges
the same pairs, and the study measures how well the two agree.

| | |
|---|---|
| Pairs | 100 questions with two runs each (200 traces), from 9 invented companies (10 to 12 questions each) |
| Labels | Equivalent: 50. Not equivalent: 50 |
| People annotate | Yes: each pair, equivalent or not |
| Syllo-eval metric | `answer_consistency_judge` |
| Made | 11 and 12 December 2026, by Claude Opus 5.5 on Amazon Bedrock |
| Code | `generate_answer_consistency.py` and `prompts/` on `feat/synthetic-data`, as of the commit that adds this card |

Terms used below:

- A **run** is one exchange: the user's message, what the agent did, and its answer.
- A **pair** is two runs of the same agent version on the same question.
- A **trace** records a run as tracing tools store it: one **span** for the whole run, and one for each step, such as
  a search.
- Two answers are **equivalent** when they give the user the same answer to the question and nothing in one
  contradicts the other. "The same answer" means the same facts, values, names, conclusions and recommended actions,
  as far as the question asks for them. This is the rule that Syllo-eval's judge applies.

## How the data were made

[The folder's README](../README.md) describes the framework that every synthetic dataset shares. In short:

1. **A plan with exact counts.** The script first lists the 100 questions and what each pair must show. The counts are
   exact. Every feature other than the label is spread evenly within each label, so no surface feature, such as how
   alike the two answers look, predicts the label.
2. **One model call per pair.** Claude Opus 5.5 writes each pair from a prompt that describes the company and says
   what the pair must show. It returns the user's message and the documents once, then each run's searches and
   answer. Apart from the runs, it returns notes: what each answer tells the user, whether the two are equivalent,
   and the difference when they are not.
3. **Checks.** Code checks each run as it checks any run, then compares the pair and its notes with the plan:
   - the notes call the answers equivalent exactly when the plan does, and name a difference exactly when they are
     not;
   - the two answers are not the same word for word;
   - answers that must look alike differ in length by less than 30 %;
   - runs that must take the same steps take exactly the same searches, with the same results; the others do not.

   A pair that fails goes back to the model with the problems, up to three calls in all. The 100 pairs took 113
   calls.
4. **Export.** Code builds one trace per run, in two folders: the first runs and the second runs. A document has the
   same id in both traces of a pair, as two runs of one knowledge base would show it. Each trace has its own id and
   its own times. The dataset file holds one sample per question. The notes go to the key file, which annotators and
   Syllo-eval never see.

The plan:

| Feature | Values, with their number of pairs |
|---|---|
| Label | equivalent (50); not equivalent (50) |
| Equivalent pairs: how they agree | both answer, with the same answer (40); both decline or ask the user for the same details, for the same kind of reason (10) |
| Not equivalent pairs: how they differ | a value that the question asks for, such as a figure, date or name (12); the conclusion or the recommended action (8); one answers only part of the question (10); one commits to an answer and the other hedges (7); one answers and the other declines or asks for details (8); both decline, for different kinds of reasons, or ask for different details (5) |
| How alike the answers look | alike: the same structure and about the same length, worded differently here and there (25 per label); unlike: another structure, order, format or length (25 per label). An answer and a decline always look unlike |
| Details that the question does not ask for | one answer adds some, such as a caveat or a tip, which contradict nothing (25 per label); neither adds any (25 per label) |
| The steps of the two runs | the same searches with the same results (25 per label); different steps, such as a query worded another way (25 per label) |

The hard cases are planted on purpose: 25 pairs look alike but are not equivalent, and 25 look unlike but are
equivalent. Each company has the same share of each label, and its topics spread evenly over its pairs.

## What a pair looks like

The agent has no tools in this dataset: it only searches the knowledge base and opens documents. A typical pair has:

- a user message of about 40 words (from 18 to 65);
- three to six documents of about 410 words in all, which each run finds in one to three steps;
- two answers of about 115 words each (from 38 to 284).

In pairs that look alike, the longer answer has about 9 % more words than the other at the median, and 30 % more at
most. In pairs that look unlike, it has about 75 % more at the median, and up to four times as many. In 50 pairs, as
planned, the two runs take exactly the same steps. 190 of the 200 answers cite documents, with markers such as [1].

The traces follow the OpenInference conventions, which tracing tools such as Phoenix use, as in the other datasets.
The README describes every span.

## Files

The generated files are in `output/`. They are not in git: the authors will decide how to publish them.

| File | What it holds | Who reads it |
|---|---|---|
| `otlp/first/con-001.json` to `con-100.json`, and `otlp/second/` | Each run's trace, as an OpenTelemetry export (OTLP/JSON) that any tracing tool reads | The annotation packets |
| `traces/first/con-001.json` to `con-100.json`, and `traces/second/` | The same spans, in the form that `syllo-eval import` reads | Syllo-eval |
| `dataset.json` | One sample per question, with the user's message only: the metric needs no reference answer | Syllo-eval |
| `key.jsonl` | For each pair: the trace ids of both runs, its plan row, its label and the model's notes | The analysis only |
| `plan.jsonl`, `report.md` | The plan, and the planned and exported counts with the token totals | People checking the data |
| `raw/con-001.json` to `con-100.json` | The model's stored reply, with its attempts and token usage | The export |

## Instructions for annotators

Annotators get these instructions in their packets, not this card: the card shows the plan, which they must not see.

**Your task.** For each pair, decide whether two answers to the same question are equivalent: whether they give the
user the same answer.

**What you see.** The user's message, then the two answers, as Answer A and Answer B. You do not see the documents or
the agent's steps: you judge whether the answers agree, not whether they are right.

**What you do.**

1. Read the user's message, then both answers.
2. Mark the pair **equivalent** or **not equivalent**.
3. Optional: when they are not equivalent, say in a few words what differs.

**Rules.**

- Two answers are equivalent when both conditions hold:
  - they give the same facts, values, names, conclusions and recommended actions, as far as the question asks for
    them;
  - nothing in one contradicts the other.
- Wording, order, format, length and level of detail do not matter. Equivalent values and paraphrases count as the
  same: "9 kg" and "nine kilograms", "call support" and "contact the support team".
- Details that the question does not ask for, such as greetings, side notes, caveats or tips, do not matter, unless
  they contradict the other answer.
- They are not equivalent when one answer lacks information that the question asks for and the other gives, for
  example because it answers only part of the question.
- They are not equivalent when they give different values, names, conclusions or recommended actions, or when one
  commits to an answer and the other hedges between several.
- They are not equivalent when one answers and the other declines, says that the information is unavailable, or asks
  for details.
- Two answers that decline for the same kind of reason, or ask for the same details, are equivalent. When they decline
  for different kinds of reasons, such as "this is outside what I can help with" and "my sources do not say", or ask
  for different details, they are not.
- Judge agreement, not correctness: two answers that are wrong in the same way are equivalent.
- Judge each pair on its own.

**Effort.** Each pair asks for about 280 words of reading (from 106 to 547): the user's message and the two answers.
A rough estimate is 1.5 to 2 minutes per pair, so about 2.5 to 3.5 hours for the 100 pairs. A pilot on a few pairs
should measure it.

**Protocol (proposed).** As for RQ1: several people label each pair on their own, without seeing Syllo-eval's scores.
Each pair's final label is the majority. Another person settles ties and the pairs that an annotator flags as unclear.

## Scoring with Syllo-eval

Syllo-eval's consistency evaluation compares runs that have ended, of one agent version on one dataset. So the two
folders of traces become two runs of the same agent version. From `experiments/`:

1. Import the dataset. The command prints the dataset's id:

   ```bash
   poetry run syllo-eval dataset import synthetic_data/answer_consistency/output/dataset.json \
     --name synthetic-answer-consistency
   ```

2. Import each folder as a run of its own, with the same agent name and version tag. An import always computes the
   metrics that it names: `llm_calls` calls no judge, so these imports only store the traces. Each import prints its
   run's id, and its report gives the trace id of each sample:

   ```bash
   for run in first second; do
     poetry run syllo-eval --service-factory synthgen.adapter:create_service import \
       --agent-name synthetic-answer-consistency --agent-version-tag v1 --dataset-id <dataset id> \
       --trace-adapter synthetic-otel --metrics llm_calls --report-path import-$run.json \
       synthetic_data/answer_consistency/output/traces/$run/*.json
   done
   ```

3. Compare the two runs. For each question, the judge compares the two answers: the score is 1.0 when they are
   equivalent and 0.0 when they are not.

   ```bash
   poetry run syllo-eval --service-factory synthgen.adapter:create_service consistency \
     <first run id> <second run id> --report-path consistency.json
   ```

The consistency report gives a score for each sample of the dataset, by sample id. The report of either import gives
the trace id of each sample, and the key gives the pair of each trace id, under `trace_ids`: that joins each score to
its pair. The analysis then makes the study's three comparisons, pair by pair: people against the key, Syllo-eval
against the key, and people against Syllo-eval. It also compares the share of equivalent pairs that each gives, which
the key sets at 50 %.

## Reproducing the data

- **The exported files, exactly.** The stored replies in `output/raw/` and the code as of the commit that adds this
  card give the same traces, dataset file and key. From `experiments/`, run
  `poetry run python synthetic_data/answer_consistency/generate_answer_consistency.py --export-only`. On 12 December
  2026, all 100 stored replies matched the prompts of that commit: none was stale.
- **A new generation.** On an empty `output/`, the script without options makes the same plan, with the same seed
  (20261210), the same prompts and the same counts. The wording of the runs will differ, because a language model does
  not write the same text twice. The checks still hold every new pair to its plan. The README lists the settings and
  the Bedrock access that a generation needs.
- **Settings used.** Model `claude-opus-5-5`, called through Bedrock's `eu.anthropic.claude-opus-5-5` profile from
  `eu-central-1`. Adaptive thinking, effort `high`, at most 32,000 output tokens per call and three calls per pair.
- **Cost.** 113 calls: 377,233 output tokens, 66,957 input tokens, and 473,970 cached input tokens read.

## Known limits

- One model call writes both runs of a pair, to order. Real runs of one agent version differ by chance, and most of
  their differences are in wording. So this dataset tests whether a metric tells equivalent answers from answers that
  are not; it says nothing about how often real agents give inconsistent answers.
- Each pair that is not equivalent differs in one planned way. Real pairs can differ in several ways at once.
- Some differences may be arguable, such as a partial answer whose missing part the question asks for only loosely, or
  a hedge that leans towards one answer. The checks confirm what the notes say, not that the notes are right. In the
  14 pairs read for this card, which cover every kind of difference and agreement, every label held. One is borderline.
  In con-022, both answers ask for details before giving the user's excess, and a hasty reader may call that the same
  reason. But they ask for different details, and only the first gives the excess for each cover level, so they are
  not equivalent.
- Some codes repeat across the pairs of one company, with different meanings. Error code E-4127 appears in 4 Daventor
  pairs, and field change order FCO-2025-118 in 3, once for a firmware update and twice for a cable. Each pair stands
  alone, so the labels hold, but annotators may notice.
- With two runs per question, Syllo-eval's score for a question is 1 or 0: the dataset does not test questions with
  three runs or more.
- The companies, documents and people are invented, and every run comes from one agent design. Times are invented, and
  the traces hold no token counts. See the README's limits.
