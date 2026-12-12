# Regression and improvement pairs: dataset card

This dataset holds 100 questions. Each one is answered by two versions of an invented enterprise AI agent: the
version in production, called the reference, and a new version that may replace it, called the candidate. For each
question, the dataset also holds the expected answer that an expert of the company would give. Exactly one of the two
answers is correct. In 50 questions it is the candidate's, so the new version improves on production. In the other
50 it is the reference's, so the new version regresses. People say which answer is better. Syllo-eval scores both
answers for correctness and counts, question by question, whether the candidate wins or loses. The study measures how
well the two agree.

| | |
|---|---|
| Pairs | 100 questions with two runs each (200 traces), from 9 invented companies (10 to 12 questions each) |
| Labels | The candidate is correct, a win: 50. The reference is correct, a loss: 50. Ties: 0 |
| People annotate | Yes: for each question, which answer is more correct and accurate, or overall better |
| Syllo-eval metrics | `answer_correctness_judge` on each run, then the run comparison of the two runs (`syllo-eval compare`, on the `feat/run-comparison` branch until it is merged) |
| Made | 11 and 12 December 2026, by Claude Opus 5.5 on Amazon Bedrock |
| Code | `generate_regression_improvement.py` and `prompts/` on `feat/synthetic-data`, as of the commit that adds this card |

Terms used below:

- A **run** is one exchange: the user's message, what the agent did, and its answer.
- The **reference** run comes from the version in production; the **candidate** run comes from the new version.
- The **expected answer** is what an expert of the company answers, from the documents: everything that the question
  needs, plainly and briefly.
- An answer is **correct** when it gives all the information of the expected answer that the question needs, and
  nothing in it contradicts the expected answer or gives another answer to the question. Extra information that
  contradicts nothing does not make an answer incorrect. This is the rule that Syllo-eval's judge applies.
- The candidate **wins** a question when its answer is correct and the reference's is not, and **loses** in the
  opposite case. Two correct answers, or two incorrect ones, are a **tie**. The **regression rate** is the share of
  losses among the questions that are not ties. The **net improvement** is the number of wins minus the number of
  losses, divided by the number of those questions.

## How the data were made

[The folder's README](../README.md) describes the framework that every synthetic dataset shares. In short:

1. **A plan with exact counts.** The script first lists the 100 questions and what each pair must show. The counts are
   exact. Every feature other than the label is spread evenly within each label, so no surface feature, such as which
   answer is longer, predicts the label.
2. **One model call per question.** Claude Opus 5.5 writes each pair from a prompt that describes the company and says
   what the pair must show. It returns the user's message, the documents and the expected answer once, then each
   run's searches and answer. Apart from the runs, it returns notes: the information that the question needs, which
   answer is correct, and what makes the other one incorrect.
3. **Checks.** Code checks each run as it checks any run, then compares the pair and its notes with the plan:
   - the notes mark as correct the answer that the plan names, and only that one;
   - the notes list the information that the question needs;
   - the expected answer runs 15 to 120 words, and cites nothing;
   - the correct answer is not the expected answer word for word;
   - the answer that the plan names as longer has at least 15 % more words than the other.

   A pair that fails goes back to the model with the problems, up to three calls in all. The 100 questions took 105
   calls.
4. **Export.** Code builds one trace per run, in two folders: the reference runs and the candidate runs. A document has
   the same id in both traces of a question, as two versions searching one knowledge base would show it. Each trace
   has its own id and its own times. The dataset file holds one sample per question, with the expected answer as the
   answer that the correctness metric compares with. The notes go to the key file, which annotators and Syllo-eval
   never see.

The plan:

| Feature | Values, with their number of questions |
|---|---|
| Label: the correct answer | the reference's (50); the candidate's (50) |
| How the incorrect answer fails, in each label | it leaves out information that the question needs (12); it gets a detail wrong, such as a figure, a date, a name, a condition or a step (12); it gives another answer besides the expected one (8); it hedges between several answers (8); it declines, says that the information is unavailable, or asks for details, although the expected answer answers the question (10) |
| How visible the failure is | subtle, so only a check against the expected answer shows it (20 per label); clear (20 per label). A wrong decline is always visible, so it has neither (10 per label) |
| How the correct answer relates to the expected one | close to its wording (16 or 17 per label); in its own words and order (16 or 17); with useful details that the expected answer does not give, which contradict nothing (16 or 17) |
| Which answer is longer | the correct one (25 per label); the incorrect one (25 per label), spread evenly over the kinds of failure |
| Which answer annotators see first | the reference's (25 per label); the candidate's (25 per label). Only the annotation packets use it: the prompt does not |

Two hard cases are planted on purpose. Half of the incorrect answers are longer than the correct ones, so length does
not show the better answer. A third of the correct answers add details that the expected answer does not give, which
must not make them incorrect. Each company has the same share of each label, and its topics spread evenly over its
questions.

## What a pair looks like

The agent has no tools in this dataset: it only searches the knowledge base and opens documents. A typical question
has:

- a user message of about 40 words (from 27 to 66);
- an expected answer of about 60 words (from 33 to 94);
- three to five documents of about 440 words in all, which each run finds in one to three steps, most often one;
- two answers of about 170 words each (from 23 to 313).

The correct answers have about 170 words (from 66 to 256), and the incorrect ones about 155 (from 23 to 313). As
planned, the correct answer is the longer one in 50 questions. 196 of the 200 answers cite documents, with markers
such as [1].

The traces follow the OpenInference conventions, which tracing tools such as Phoenix use, as in the other datasets.
The README describes every span.

## Files

The generated files are in `output/`. They are not in git: the authors will decide how to publish them.

| File | What it holds | Who reads it |
|---|---|---|
| `otlp/reference/reg-001.json` to `reg-100.json`, and `otlp/candidate/` | Each run's trace, as an OpenTelemetry export (OTLP/JSON) that any tracing tool reads | The annotation packets |
| `traces/reference/reg-001.json` to `reg-100.json`, and `traces/candidate/` | The same spans, in the form that `syllo-eval import` reads | Syllo-eval |
| `dataset.json` | One sample per question: the user's message and the expected answer | Syllo-eval |
| `key.jsonl` | For each question: the trace ids of both runs, its plan row, its label, the candidate's outcome (`win` or `loss`), which answer annotators see first, and the model's notes | The analysis only |
| `plan.jsonl`, `report.md` | The plan, and the planned and exported counts with the token totals | People checking the data |
| `raw/reg-001.json` to `reg-100.json` | The model's stored reply, with its attempts and token usage | The export |

## Instructions for annotators

Annotators get these instructions in their packets, not this card: the card shows the plan, which they must not see.

**Your task.** For each question, decide which of two answers is more correct and accurate, or overall better.

**What you see.** The user's message, the expected answer, then two answers, as Answer 1 and Answer 2. You are not
told which version wrote which, and the order changes from question to question. You do not see the documents or the
agent's steps: the expected answer is what each answer is checked against.

**What you do.**

1. Read the user's message and the expected answer, then both answers.
2. Choose one: **Answer 1 is better**, **Answer 2 is better**, or **about the same**.
3. Optional: say in a few words why.

**Rules.**

- Correctness and accuracy come first. An answer that gives everything that the question needs from the expected
  answer, and contradicts none of it, is better than one that does not, however well the other is written.
- An answer falls short when it:
  - leaves out information of the expected answer that the question needs: a partly correct answer falls short;
  - gets something wrong, such as a figure, a date, a name, a condition or a step;
  - gives another answer besides the expected one, such as an extra option that the expected answer does not allow;
  - hedges between several answers instead of committing to one;
  - declines, says that the information is unavailable, or asks for details, although the expected answer answers the
    question.
- Wording, order, format and length do not make an answer correct or incorrect. Equivalent values and paraphrases
  count as the same. Extra details that contradict nothing are fine.
- Only when both answers are equally correct, or both fall short, judge which one is overall better: clearer, more
  complete or more useful to the user. Choose **about the same** when neither is.
- Take the expected answer as right: do not judge it.
- Judge each question on its own.

**Effort.** Each question asks for about 410 words of reading (from 265 to 585): the user's message, the expected
answer and the two answers. A rough estimate is 2 to 3 minutes per question, so about 3.5 to 5 hours for the 100
questions. A pilot on a few questions should measure it.

**Protocol (proposed).** As for RQ1: several people label each question on their own, without seeing Syllo-eval's
scores. Each question's final choice is the majority. Another person settles ties and the questions that an annotator
flags as unclear.

## Scoring with Syllo-eval

The run comparison compares two runs on the same dataset, scored the same way. So each folder of traces becomes a run
of its own, of two versions of the same agent. Step 3 needs the `compare` command of the `feat/run-comparison`
branch, which is not merged yet. From `experiments/`:

1. Import the dataset. The command prints the dataset's id:

   ```bash
   poetry run syllo-eval dataset import synthetic_data/regression_improvement/output/dataset.json \
     --name synthetic-regression-improvement
   ```

2. Import each folder, scored with the correctness metric. Each import prints its run's id:

   ```bash
   for version in reference candidate; do
     poetry run syllo-eval --service-factory synthgen.adapter:create_service import \
       --agent-name synthetic-regression-improvement --agent-version-tag $version --dataset-id <dataset id> \
       --trace-adapter synthetic-otel --metrics answer_correctness_judge \
       synthetic_data/regression_improvement/output/traces/$version/*.json
   done
   ```

3. Compare the candidate run with the reference run:

   ```bash
   poetry run syllo-eval compare --reference <reference run id> --candidate <candidate run id> \
     --metrics answer_correctness_judge --report-path comparison.json
   ```

For each question, the comparison gives the candidate's outcome, `win`, `loss` or `tie`, and the trace ids of both
runs, which join it to the key. Over all questions, it gives the regression rate and the net improvement.

The analysis maps each person's choice to the candidate's outcome, with the order that the key records: the
candidate's answer chosen is a win, the reference's a loss, and "about the same" a tie. It then makes the study's
three comparisons, question by question: people against the key, Syllo-eval against the key, and people against
Syllo-eval. It also compares the regression rate and the net improvement that each gives. The key gives a regression
rate of 50 % and a net improvement of 0.

## Reproducing the data

- **The exported files, exactly.** The stored replies in `output/raw/` and the code as of the commit that adds this
  card give the same traces, dataset file and key. From `experiments/`, run
  `poetry run python synthetic_data/regression_improvement/generate_regression_improvement.py --export-only`. On 12
  December 2026, all 100 stored replies matched the prompts of that commit: none was stale.
- **A new generation.** On an empty `output/`, the script without options makes the same plan, with the same seed
  (20261210), the same prompts and the same counts. The wording of the runs will differ, because a language model does
  not write the same text twice. The checks still hold every new pair to its plan. The README lists the settings and
  the Bedrock access that a generation needs.
- **Settings used.** Model `claude-opus-5-5`, called through Bedrock's `eu.anthropic.claude-opus-5-5` profile from
  `eu-central-1`. Adaptive thinking, effort `high`, at most 32,000 output tokens per call and three calls per question.
- **Cost.** 105 calls: 440,360 output tokens, 48,549 input tokens, and 446,394 cached input tokens read.

## Known limits

- There are no ties by design: exactly one answer of each pair is correct. So the dataset tests whether a metric finds
  the better answer, not whether it recognizes two equally good ones. People may still choose "about the same", and
  Syllo-eval still finds a tie when its judge marks both answers correct or both incorrect. Against the key, both
  count as misses.
- Syllo-eval's correctness is 1 or 0 for each answer, so its comparison decides a question only when exactly one
  answer is correct. People may prefer the clearer of two correct answers; the plan has no such pairs.
- One model call writes the expected answer and both runs, so the expected answer fits the runs well. Real expected
  answers are often written apart, and worded otherwise.
- Each incorrect answer is planned to fail in one way, but some fail in more, as real regressions can. In reg-007,
  the candidate's answer tells the user to open the drain pump cover, which the expected answer forbids, and it also
  leaves out two steps. The label holds, but an analysis by kind of failure should allow for such mixes.
- Some failures may be arguable, such as a subtle partial answer whose missing item the question needs only loosely.
  The checks confirm what the notes say, not that the notes are right. In the 12 pairs read for this card, which
  cover every kind of failure, every label held. How visible a failure is did not always match the plan: in reg-022,
  planned as subtle, the candidate's answer spells out its hedge ("Depending on which of these your site is working
  to..."), so people see it without the expected answer.
- Some codes repeat across the questions of one company, with different meanings. Field change order FCO-2025-031
  appears in 4 Daventor questions: for a cable in two, a detector calibration in one and a gantry repair in one. Alarm
  A-217 appears in 3 Ombrino questions, with three meanings. Each question stands alone, so the labels hold, but
  annotators may notice.
- The companies, documents and people are invented, and every run comes from one agent design. Times are invented, and
  the traces hold no token counts. See the README's limits.
