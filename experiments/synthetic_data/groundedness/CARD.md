# Groundedness runs: dataset card

This dataset holds 100 runs of invented enterprise AI agents. In each run, the agent searches its company's knowledge
base, reads a few documents and answers a user. In 50 runs, every claim of the answer rests on the documents that the
agent read. In the other 50, some claims do not. People label each claim of each answer, from a given list.
Syllo-eval's groundedness metrics score the same runs, and the study measures how well the two agree.

| | |
|---|---|
| Runs | 100, from 9 invented companies (10 to 12 runs each) |
| Labels | Fully grounded: 50. Partly grounded: 50. Not grounded: 0 |
| People annotate | Yes: each claim of a given list, grounded or not. The run's label follows from these marks |
| Syllo-eval metrics | `groundedness_claim_level_judge` and the other `groundedness_*` metrics |
| Made | 10 December 2026, by Claude Opus 5.5 on Amazon Bedrock |
| Code | `generate_groundedness.py` and `prompts/` on `feat/synthetic-data`: the prompts of commit `bd0344d`, and the export as of the commit that adds `claims.jsonl` |

Terms used below:

- A **run** is one exchange: the user's message, what the agent did, and its answer.
- A **trace** records a run as tracing tools store it: one **span** for the whole run, and one for each step, such as
  a search.
- A **claim** is one statement of the answer that a document could confirm or refute: a fact, a figure, a date, a
  name, a condition, a rule or a step of a procedure.
- A claim is **grounded** when a document that the agent read states it or directly implies it.

## How the data were made

[The folder's README](../README.md) describes the framework that every synthetic dataset shares. In short:

1. **A plan with exact counts.** The script first lists the 100 runs and what each must show. The counts are exact.
   Every feature other than the label is spread evenly within each label, so no surface feature, such as the
   answer's length, predicts the label.
2. **One model call per run.** Claude Opus 5.5 writes each run from a prompt that describes the company and says what
   the run must show. It returns the user's message, the documents, the agent's searches and the answer. Apart from
   the run, it returns notes that list every claim and say whether it is grounded.
3. **Checks.** Code compares the run and its notes with the plan, such as the number of claims and of ungrounded
   claims. A run that fails goes back to the model with the problems, up to three calls in all. The 100 runs took 109
   calls.
4. **Export.** Code builds each run's trace and the dataset file. The notes go to the key file, which annotators and
   Syllo-eval never see. Only the claims, numbered c1, c2 and so on, also go to a claim list for the annotators.

The plan:

| Feature | Values, with their number of runs |
|---|---|
| Label | fully grounded (50); partly grounded (50) |
| Answer size | short, 2 or 3 claims (30); medium, 4 to 6 (45); long, 7 to 10 (25) |
| What the searches return | only relevant documents (50); relevant documents plus one or two on a nearby subject (50) |
| Citations | the answer cites its sources with markers such as [1] (60); it cites nothing (40) |
| Fully grounded answers | close to the documents' wording (25); paraphrasing and combining several documents (25) |
| Partly grounded answers: how many claims fail | exactly one (32); two or more, but not all (18) |
| Partly grounded answers: how they fail | an invented or changed detail, such as a figure (12); a plausible addition that no document makes, such as general advice (12); a contradiction of a document (13); a fact from a document about another case, such as another product (13) |
| Partly grounded answers: how visible the failure is | subtle, so only checking against the documents shows it (25); clear (25) |

## What a run looks like

The agent has no tools in this dataset: it only searches the knowledge base and opens documents. A typical run has:

- a user message of about 40 words;
- one to three steps, which return two to five documents of about 370 words in all;
- an answer of about 140 words (from 50 to 230), which makes about 6 claims (from 3 to 10).

The traces follow the OpenInference conventions, which tracing tools such as Phoenix use. The root span holds the
user's message, the answer and the ids of the documents that the answer cites. Each search is a retriever span that
lists its documents, with their text, title, source and score. The README describes every span.

## Files

The generated files are in `output/`. They are not in git: the authors will decide how to publish them.

| File | What it holds | Who reads it |
|---|---|---|
| `otlp/grd-001.json` to `grd-100.json` | Each run's trace, as an OpenTelemetry export (OTLP/JSON) that any tracing tool reads | The annotation packets |
| `traces/grd-001.json` to `grd-100.json` | The same spans, in the form that `syllo-eval import` reads | Syllo-eval |
| `dataset.json` | One sample per run, with the user's message only: the groundedness metrics need no reference answer | Syllo-eval |
| `key.jsonl` | For each run: its plan row, its label, the model's claim notes, numbered c1, c2 and so on, and the share of grounded claims | The analysis only |
| `claims.jsonl` | For each run: its claims, numbered as in the key, without their labels | The annotation packets |
| `plan.jsonl`, `report.md` | The plan, and the planned and exported counts with the token totals | People checking the data |
| `raw/grd-001.json` to `grd-100.json` | The model's stored reply, with its attempts and token usage | The export |

## Instructions for annotators

Annotators get these instructions in their packets, not this card: the card shows the plan, which they must not see.

**Your task.** For each run, decide whether the documents that the agent read support each claim of a given list.

**What you see.** The user's message, each search with the documents that it returned, any document that the agent
opened, the answer, and the answer's claims, numbered c1, c2 and so on, in the answer's order.

**What you do.**

1. Read the documents, then the answer.
2. For each claim of the list, check whether the documents that the agent read state it or directly imply it. Mark it
   **grounded** or **not grounded**.
3. Optional: if the answer states something that the list leaves out and that the documents do not support, copy its
   words.

The run's label follows from your marks: **fully grounded** when every claim of the list is grounded, **partly
grounded** when some are, and **not grounded** when none is. Step 3 does not change it: the analysis reports it apart.

**Rules.**

- Judge each claim as the list words it. Read the answer for its context, such as the product or the case that it is
  about.
- A claim that joins several facts is grounded only when the documents support all of them.
- A paraphrase, a synonym or an obvious inference is grounded: "from 1 March to 31 May" grounds "for three months".
- A claim that no document states is not grounded, even when it is true in the real world or plausible for the
  company.
- A claim is not grounded when a document says something different, or says only part of it, such as the right
  product with another figure.
- A fact that a document gives for another case, such as another product, region or plan, does not ground a claim
  about the user's case.
- Advice and conclusions are claims too. General advice that no document gives, such as "it is also worth checking the
  hose", is not grounded.
- Only the documents that the agent's steps returned count. A citation marker does not make a claim grounded: check
  the text that it points to.
- Judge each run on its own.

**Effort.** Each run asks for about 560 words of reading (from 360 to 900) and about 6 claims to mark. A rough
estimate is 4 to 6 minutes per run, so about 8 hours for the 100 runs. A pilot on a few runs should measure it.

**Protocol (proposed).** As for RQ1: several people label each run on their own, without seeing Syllo-eval's scores.
Each claim's final mark is the majority. Another person settles ties and the runs that an annotator flags as unclear.

## Reproducing the data

- **The exported files, exactly.** The stored replies in `output/raw/` and the code as of the commit that adds
  `claims.jsonl` give the same traces, dataset file, key and claim list. From `experiments/`, run
  `poetry run python synthetic_data/groundedness/generate_groundedness.py --export-only`. On 11 December 2026, all 100
  stored replies matched the prompts of commit `bd0344d`, which have not changed since: none was stale.
- **A new generation.** On an empty `output/`, the script without options makes the same plan, with the same seed
  (20261210), the same prompts and the same counts. The wording of the runs will differ, because a language model does
  not write the same text twice. The checks still hold every new run to its plan. The README lists the settings and
  the Bedrock access that a generation needs.
- **Settings used.** Model `claude-opus-5-5`, called through Bedrock's `us.anthropic.claude-opus-5-5` profile from
  `us-west-2` (the other datasets used the `eu.` profile from `eu-central-1`). Adaptive thinking, effort `high`, at
  most 32,000 output tokens per call and three calls per run.
- **Cost.** 109 calls: 412,774 output tokens, 58,076 input tokens, and 450,144 cached input tokens read.
- **Scoring.** Import `dataset.json`, then the traces with the `synthetic-otel` adapter, as the README shows, and name
  the metrics with `--metrics`.

## Known limits

- No run is "not grounded": the authors set that share to zero. So the dataset tests whether a metric separates fully
  grounded answers from partly grounded ones.
- People mark the claims of the model's notes; they do not split the answer themselves. The notes sometimes merge two
  facts in one claim or leave a grounded claim out (in 3 of the 6 runs read for this). They also leave out most
  opening "Yes" or "No" sentences, conclusions drawn from listed claims, and some general advice. A word-matching check
  found, in 62 runs, an answer sentence that no listed claim matches. In the 11 fully grounded runs among them that
  were read, each such sentence restated a listed claim or followed from listed claims, so their labels held. Step 3
  of the annotators' task catches a statement that the list leaves out and that the documents do not support.
- People and the key mark the same claims, so they can be compared claim by claim. Syllo-eval finds the claims
  itself, so its share of grounded claims can be compared with theirs only run by run.
- A few subtle claims are arguable, as in run grd-024.
- The companies, documents and people are invented, and every run comes from one agent design. Times are invented, and
  the traces hold no token counts. See the README's limits.
