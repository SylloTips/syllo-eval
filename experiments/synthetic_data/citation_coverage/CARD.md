# Citation coverage runs: dataset card

This dataset holds 100 runs of invented enterprise AI agents. In each run, the agent searches its company's knowledge
base, reads a few documents and answers a user, usually with citations. The runs differ in how well the citations back
the answer's claims. In 50 runs, the sources that each claim cites support it fully. In 40, some claims are not
supported by the sources that they cite, and in 10, none is. People label each claim of each answer, from a given
list that shows the sources that each claim cites. Syllo-eval's claim citation coverage metrics score the same runs,
and the study measures how well the two agree.

| | |
|---|---|
| Runs | 100, from 9 invented companies (10 to 12 runs each) |
| Labels | Fully covered: 50. Partly covered: 40. Not covered: 10 |
| People annotate | Yes: each claim of a given list, with the sources that it cites, covered or not. The run's label follows from these marks |
| Syllo-eval metrics | `claim_citation_coverage_claim_level_judge` and the other `claim_citation_coverage_*` metrics, which run only when named with `--metrics` |
| Made | 11 December 2026, by Claude Opus 5.5 on Amazon Bedrock |
| Code | `generate_citation_coverage.py` and `prompts/` on `feat/synthetic-data`: the prompts of commit `bd0344d`, and the export as of the commit that adds `claims.jsonl` |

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
4. **Export.** Code builds each run's trace and the dataset file. The notes go to the key file, which annotators and
   Syllo-eval never see. Only the claims, numbered c1, c2 and so on, and the sources that each cites, also go to a
   claim list for the annotators.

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
| `key.jsonl` | For each run: its plan row, its label, the model's claim notes, numbered c1, c2 and so on, and the share of covered claims | The analysis only |
| `claims.jsonl` | For each run: its claims, numbered as in the key, each with the ids of the sources that the answer cites for it, without their labels | The annotation packets |
| `plan.jsonl`, `report.md` | The plan, and the planned and exported counts with the token totals | People checking the data |
| `raw/cit-001.json` to `cit-100.json` | The model's stored reply, with its attempts and token usage | The export |

## Instructions for annotators

Annotators get these instructions in their packets, not this card: the card shows the plan, which they must not see.

**Your task.** For each run, decide whether the sources that the answer cites for each claim of a given list support
it.

**What you see.** The user's message, each search with the documents that it returned, any document that the agent
opened, the answer, and the answer's claims, numbered c1, c2 and so on, in the answer's order. Each claim comes with
the sources that the answer cites for it. A cited source that no step returned shows only its id: the agent never
read it.

**What you do.**

1. Read the documents, then the answer.
2. For each claim of the list, check whether the sources that it cites, alone or together, support the whole claim.
   Mark it **covered** or **not covered**.
3. Optional: if the answer states something that the list leaves out and that the sources it cites do not support,
   copy its words.

The run's label follows from your marks: **fully covered** when every claim of the list is covered, **partly
covered** when some are, and **not covered** when none is. Step 3 does not change it: the analysis reports it apart.

**Rules.**

- Judge each claim as the list words it, against the sources that the list gives for it. Read the answer for its
  context, such as the product or the case that it is about.
- A claim that cites no source is not covered.
- A claim is not covered when the sources that it cites only share its topic, state part of it, or contradict it.
- A claim that cites a source that the agent never read is not covered, even when its other sources support it.
- A claim that another, uncited document supports is still not covered: coverage looks only at the sources that the
  claim cites.
- Judge each run on its own.

**Effort.** Each run asks for about 530 words of reading (from 330 to 820) and about 6 claims to mark. A rough
estimate is 4 to 6 minutes per run, so about 8 hours for the 100 runs. A pilot on a few runs should measure it.

**Protocol (proposed).** As for RQ1: several people label each run on their own, without seeing Syllo-eval's scores.
Each claim's final mark is the majority. Another person settles ties and the runs that an annotator flags as unclear.

## Reproducing the data

- **The exported files, exactly.** The stored replies in `output/raw/` and the code as of the commit that adds
  `claims.jsonl` give the same traces, dataset file, key and claim list. From `experiments/`, run
  `poetry run python synthetic_data/citation_coverage/generate_citation_coverage.py --export-only`. On 11 December
  2026, all 100 stored replies matched the prompts of commit `bd0344d`, which have not changed since: none was stale.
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
- People mark the claims of the model's notes, against the sources that the notes say each claim cites. They do not
  split the answer or match its markers themselves. So when a note leaves a claim out, or gives a claim the wrong
  sources, people repeat the key's error rather than catch it. The check for unmarked claims covered only the fully
  covered runs with inline markers. A word-matching check found, in 23 runs, an answer sentence that no listed claim
  matches: mostly greetings and offers of help, and a few opening sentences and conclusions. Step 3 of the
  annotators' task catches a statement that the list leaves out and that its citations do not support.
- People and the key mark the same claims, so they can be compared claim by claim. Syllo-eval finds the claims and
  their citations itself, so its share of covered claims can be compared with theirs only run by run.
- The companies, documents and people are invented, and every run comes from one agent design. Times are invented, and
  the traces hold no token counts. See the README's limits.
