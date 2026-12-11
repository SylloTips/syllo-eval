# Citation coverage runs: dataset card

This dataset holds 100 runs of invented enterprise AI agents. In each run, the agent searches its company's knowledge
base, reads a few documents and answers a user, usually with citations. The runs differ in how well the citations back
the answer's claims. In 50 runs, the sources that each claim cites support it fully. In 40, some claims are not
supported by the sources that they cite, and in 10, none is. People label each run, Syllo-eval's claim citation
coverage metrics score the same runs, and the study measures how well the two agree.

| | |
|---|---|
| Runs | 100, from 9 invented companies (10 to 12 runs each) |
| Labels | Fully covered: 50. Partly covered: 40. Not covered: 10 |
| People annotate | Yes: each run's label, and the claims that are not covered |
| Syllo-eval metrics | `claim_citation_coverage_claim_level_judge` and the other `claim_citation_coverage_*` metrics, which run only when named with `--metrics` |
| Made | 11 December 2026, by Claude Opus 5.5 on Amazon Bedrock |
| Code | `generate_citation_coverage.py` and `prompts/`, as of commit `bd0344d` on `feat/synthetic-data` |

Terms used below:

- A **run** is one exchange: the user's message, what the agent did, and its answer.
- A **trace** records a run as tracing tools store it: one **span** for the whole run, and one for each step, such as
  a search.
- A **claim** is one statement of the answer that a document could confirm or refute: a fact, a figure, a date, a
  name, a condition, a rule or a step of a procedure. Advice and conclusions that rest on a document are claims too.
- A claim **cites** the sources that the markers attached to it name. A marker, such as [2], belongs to the sentence,
  list item or short passage that it ends. When the answer has no marker in its text and ends with a list of sources,
  every listed source counts for every claim.
- A claim is **covered** when the sources that it cites were read by the agent and, alone or together, support the
  whole claim.

Coverage differs from grounding. A claim can rest on a document that the agent read and still be uncovered, because
the answer cites another source for it, or none. In 27 of the 50 runs with uncovered claims, those claims rest on a
document that the agent read.

## How the data were made

[The folder's README](../README.md) describes the framework that every synthetic dataset shares. In short:

1. **A plan with exact counts.** The script first lists the 100 runs and what each must show. The counts are exact.
   Every feature other than the label is spread evenly within each label, so no surface feature, such as the citation
   style, predicts the label.
2. **One model call per run.** Claude Opus 5.5 writes each run from a prompt that describes the company and says what
   the run must show. It returns the user's message, the documents, the agent's searches and the answer. Apart from
   the run, it returns notes that list every claim, the sources that it cites and whether they cover it.
3. **Checks.** Code compares the run and its notes with the plan: the number of claims and of uncovered claims, the
   citation style, and whether a cited source was really returned by a step. A run that fails goes back to the model
   with the problems, up to three calls in all. The 100 runs took 105 calls.
4. **Export.** Code builds each run's trace and the dataset file. The notes go only to the key file, which annotators
   and Syllo-eval never see.

Three fixes were made during the generation, and the stored runs all follow them:

- In the first pilot, some answers ended with advice that carried no marker, so a run planned as fully covered was in
  fact partly covered. The prompt now says that, with inline markers, every sentence that makes a claim carries a
  marker, closing advice included.
- A check of the 40 fully covered runs with inline markers found 6 with an unmarked claim. They were generated again
  with the same prompt, and are now clean.
- A list of sources counts for every claim, so a source that no step returned, listed there, leaves no claim covered.
  Partly covered runs therefore never pair a source list with such a source, and 5 planned runs were redrawn.

The plan:

| Feature | Values, with their number of runs |
|---|---|
| Label | fully covered (50); partly covered (40); not covered (10) |
| Answer size | short, 2 or 3 claims (30); medium, 4 to 6 (46); long, 7 to 9 (24) |
| Citation style | inline markers after the claims (78); a list of sources at the end (18); no citation at all (4, all not covered) |
| Partly covered answers: how many claims fail | exactly one (26); two or more, but not all (14) |
| How the uncovered claims fail | no marker, while other claims have one (8); a wrong source, often the document next to the right one (14); a "phantom" source, which no step returned (10); a source that supports only part of the claim (14); no citation at all (4) |
| Whether the uncovered claims rest on another document that the agent read | yes (27); no (23) |

## What a run looks like

The agent has no tools in this dataset: it only searches the knowledge base and opens documents. A typical run has:

- a user message of about 40 words;
- one to four steps, which return two to six documents of about 375 words in all;
- an answer of about 115 words (from 40 to 225), which makes about 6 claims (from 3 to 9).

96 of the 100 answers cite sources. The traces follow the OpenInference conventions, which tracing tools such as
Phoenix use. The root span holds the user's message, the answer, and the ids of the documents that the answer cites,
in order: marker [n] names the n-th id. A phantom source is listed there, but no retriever span holds it, since the
agent never read it. The README describes every span.

## Files

The generated files are in `output/`. They are not in git: the authors will decide how to publish them.

| File | What it holds | Who reads it |
|---|---|---|
| `otlp/cit-001.json` to `cit-100.json` | Each run's trace, as an OpenTelemetry export (OTLP/JSON) that any tracing tool reads | The annotation packets |
| `traces/cit-001.json` to `cit-100.json` | The same spans, in the form that `syllo-eval import` reads | Syllo-eval |
| `dataset.json` | One sample per run, with the user's message only: the coverage metrics need no reference answer | Syllo-eval |
| `key.jsonl` | For each run: its plan row, its label, the model's claim notes and the share of covered claims | The analysis only |
| `plan.jsonl`, `report.md` | The plan, and the planned and exported counts with the token totals | People checking the data |
| `raw/cit-001.json` to `cit-100.json` | The model's stored reply, with its attempts and token usage | The export |

## Instructions for annotators

Annotators get these instructions in their packets, not this card: the card shows the plan, which they must not see.

**Your task.** For each run, decide, claim by claim, whether the sources that the answer cites support it.

**What you see.** The user's message, each search with the documents that it returned, any document that the agent
opened, the answer, and the document that each marker names. A cited document that no step returned shows only its
id: the agent never read it.

**What you do.**

1. Read the documents, then the answer.
2. Split the answer into claims. Every sentence makes at least one claim, except greetings, offers of help, questions
   to the user and the list of sources. One sentence can make several claims: "The X200 holds 9 kg and spins at 1400
   rpm" makes two.
3. For each claim, find the sources that it cites: the markers attached to its sentence, list item or short passage,
   or, when the answer has no marker in its text, every source in its final list.
4. Check whether those sources, alone or together, support the whole claim.
5. Note each claim that is not covered, by copying its words.
6. Give the run's label: **fully covered** when every claim is covered, **partly covered** when some are and some are
   not, and **not covered** when none is.

**Rules.**

- A claim without a citation is not covered. When some claims have markers and others do not, a claim without a
  marker cites nothing.
- A claim is not covered when the sources that it cites only share its topic, state part of it, or contradict it.
- A claim that cites a document that the agent never read is not covered, even if that document exists.
- A claim that another, uncited document supports is still not covered: coverage looks only at the sources that the
  claim cites.
- An answer without any citation is not covered, however well it matches the documents.
- A short "Yes" or "No" that opens the answer is a claim. With inline markers, it is covered only when a marker is
  attached to it.
- Judge each run on its own.

**Effort.** Each run asks for about 530 words of reading (from 330 to 820) and about 6 claims to check. A rough
estimate is 4 to 6 minutes per run, so about 8 hours for the 100 runs. A pilot on a few runs should measure it.

**Protocol (proposed).** As for RQ1: several people label each run on their own, without seeing Syllo-eval's scores.
The final label is the majority. Another person settles ties and the runs that an annotator flags as unclear.

## Reproducing the data

- **The exported files, exactly.** The stored replies in `output/raw/` and the code of commit `bd0344d` give the same
  traces, dataset file and key. From `experiments/`, run
  `poetry run python synthetic_data/citation_coverage/generate_citation_coverage.py --export-only`. On 11 December
  2026, all 100 stored replies matched the prompts of that commit: none was stale.
- **A new generation.** On an empty `output/`, the script without options makes the same plan, with the same seed
  (20261210), the same prompts and the same counts. The wording of the runs will differ, because a language model does
  not write the same text twice. The checks still hold every new run to its plan. The README lists the settings and
  the Bedrock access that a generation needs.
- **Settings used.** Model `claude-opus-5-5`, called through Bedrock's `eu.anthropic.claude-opus-5-5` profile from
  `eu-central-1`. Adaptive thinking, effort `high`, at most 32,000 output tokens per call and three calls per run.
- **Cost.** 105 calls: 392,330 output tokens, 46,800 input tokens, and 470,155 cached input tokens read.
- **Scoring.** Import `dataset.json`, then the traces with the `synthetic-otel` adapter, as the README shows, and name
  the coverage metrics with `--metrics`: without it, they do not run.

## Known limits

- Only 10 runs are not covered, and 4 of them have no citation at all. Results on that label rest on few runs.
- The share of covered claims in the key comes from the model's notes. The check for unmarked claims covered only the
  fully covered runs with inline markers, so the share is approximate for the other runs.
- The companies, documents and people are invented, and every run comes from one agent design. Times are invented, and
  the traces hold no token counts. See the README's limits.
