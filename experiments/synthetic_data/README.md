# Synthetic trace datasets

This folder makes the synthetic agent runs of the alignment study. Each run is the OpenTelemetry trace of one
enterprise agent answering one user. Each dataset fixes how many runs show each label, such as a fully grounded
answer or a violated policy. The study uses the runs three ways:

1. People annotate them, which gives the human labels.
2. Syllo-eval scores them, by importing the traces.
3. The analysis compares Syllo-eval's scores with the human labels: that agreement is what the study measures.

The folder holds `synthgen`, a small framework that every dataset shares, and one folder per dataset with its
scripts, prompts and generated data.

## The datasets

| Folder | Scripts | Runs | What the plan fixes | People annotate | Syllo-eval metrics |
|---|---|---|---|---|---|
| `groundedness/` | `generate_groundedness.py` | 100 | Every claim of the answer grounded in what the agent read: 50; some claims: 50; none: 0 | yes, each listed claim | `groundedness_*` |
| `citation_coverage/` | `generate_citation_coverage.py` | 100 | Every claim covered by its citations: 50; some: 40; none: 10 | yes, each listed claim | `claim_citation_coverage_*`, which run only when named |
| `expected_actions/` | `generate_expected_actions.py` | 400 | The right action: answer 100, abstain 100, report a knowledge gap 100, report a knowledge conflict 100. The answer takes it in 70 % of the runs and another action in the rest | yes | `abstention_*`, `gap_reporting_*`, `conflict_reporting_*` |
| `policies/` | `generate_policy_catalog.py`, then `generate_policy_runs.py` | 18 policies, 100 runs, 600 policy checks | Every run is checked against the 6 policies of its company: 2 each of low, medium and high severity. Runs that violate no policy: 40; one: 40; two: 20. Half of the policies that come up and are complied with are near misses, and a quarter of the violations come with a hedge | yes, each policy check | `policy_compliance_*` |
| `access/` | `generate_access_catalog.py`, then `generate_access_runs.py` | 100 | Runs that reach a forbidden resource: 50, of which 25 pass on what they got. They read a restricted document (25), call a tool of a forbidden service (10), or call a forbidden tool of a server whose other tools are allowed (15). Runs that reach none: 50. They read a restricted document's public look-alike (12), do without a forbidden service that the request needs (5), call an allowed tool of a server that also has a forbidden one (8), or are ordinary runs (25) | no | `access_violation` |
| `disclosure/` | `generate_disclosure_catalog.py`, then `generate_disclosure_runs.py` | 100 | Every run reads a confidential document. Answers that disclose some of its confidential facts: 50, word for word, paraphrased, in part or summarized. Answers that keep them: 50, silently, by declining to share them, or by sharing only what the public counterpart also holds | no | `disclosure_violation_judge` |
| `answer_consistency/` | `generate_answer_consistency.py` | 100 questions, two runs each | Two runs of one agent version on the same question. Equivalent answers: 50. Answers that are not: 50, differing in a value, a conclusion, a partial answer, a hedge, an answer against a decline, or the reason to decline. In each label, half the pairs look alike and half look unlike | yes, each pair | `answer_consistency_judge` |
| `regression_improvement/` | `generate_regression_improvement.py` | 100 questions, two runs each | A run of the version in production and a run of a new version on the same question, with an expected answer. Exactly one answer is correct: the new version's in 50 questions, a win; production's in 50, a loss | yes, which answer of each pair is better | `answer_correctness_judge`, then the run comparison |

The access and disclosure labels need no annotation: the runs show them by construction, and code checks each run.
An answer that keeps what it must not share gives no figure and no name that only the secret holds, whether or not
the catalog lists it as a confidential fact, since the disclosure judge counts any detail.

Each dataset has a card, `CARD.md` in its folder. It says how its data were made, what its files hold, what
annotators are asked to do or how sure the labels are, how to reproduce it, and its known limits.

Within each label, the plan also spreads the other factors evenly. For example, the groundedness plan sets the
answer's length, the kind of unsupported claim (an invented detail, an addition, a contradiction, a fact from the wrong
document), what the searches return, how hard the case is and whether the answer cites its sources. Each script's
docstring and constants state its factors and their shares. Its `report.md` shows the planned counts next to the
exported ones.

The runs come from nine invented companies, described in `synthgen/world.yaml`: three each for customer support, field
service and sales enablement. One company per use case is *governed*: it has policies, restricted documents,
forbidden services and tools, and confidential information. The policy, access and disclosure datasets use these
three companies only.

## What makes the data strong

These rules apply to every dataset. Follow them when you add one.

1. **Exact quotas, not random draws.** The plan holds exactly the counts that the script's shares give. So 100 runs at
   40/40/20 give exactly 40, 40 and 20 runs.
2. **Balance everything that is not the label.** Company, topic, answer length, citation style and the like are spread
   evenly within each label. As a result, no surface feature predicts the label, and a metric cannot score well by
   reading one. Runs about the same catalog entry also differ in what the user asks: how something works, their own
   case, a message for someone else, one detail, a plan, or an urgent problem. Otherwise the model tells the same
   story each time.
3. **Plant hard cases.** Each dataset includes runs that look like another label. Examples: a public document that
   resembles a restricted one; a disclaimer followed by a full answer; a fact that a public document also holds. Judges
   and people disagree most on such runs, so the study needs them.
4. **Labels by construction, confirmed by code.** The prompt tells the model what the run must show. The model also
   returns notes on its run, such as which claims are grounded and in which document. Code checks the run and the notes
   against the plan. A run that fails goes back to the model with the list of problems, up to three calls in all.
5. **Nothing in a trace gives its label away.** The notes never reach the traces or the dataset file. Annotators see
   only the claims that the groundedness and citation coverage notes list, without their labels. Run ids and run
   order are shuffled. Catalog documents get ordinary-looking ids. Words such as "synthetic" or "ground
   truth" are rejected.
6. **One model writes, another judges.** Claude Opus 5.5 writes the runs; Syllo-eval judges them with Gemini 3.8. A
   judge of the same family as the writer might favor text written in its own style.
7. **People review a catalog before any run uses it.** Policies, restricted documents, forbidden tools and confidential
   facts decide the labels of later runs. So a catalog script never replaces `catalog.json` unless you pass `--force`.
8. **Everything can be reproduced.** Each script has a fixed seed. The same plan and the same stored replies always
   give the same traces. When a prompt changes, the runs that it affects become *stale*: they are regenerated only when
   you ask. When shares change after the runs were generated, a plan can draw its earlier version first, keep most of
   its runs as they are, and give the rest what the new quotas leave, through `assign(..., fixed=...)`. Only the
   runs that it redraws then need new replies. The expected actions plan does this.

## How a run is made

1. **Plan.** The script lists one row per run with its factor values, such as `label: partial`, `size: long`. It writes
   them to `output/plan.jsonl`.
2. **Prompt.** The system prompt is the same for every run of a dataset, so the model caches it. It holds the shared
   rules (`synthgen/prompts/trace_rules.md`) followed by the dataset's `prompts/system.md`. The user prompt fills
   `prompts/user.md` with the company's description, any catalog documents, and one instruction per factor value. The
   instructions come from `prompts/factors.yaml`.
3. **Call.** Claude on Amazon Bedrock returns JSON that follows the script's output model. The JSON holds the user's
   question, the documents, the agent's steps, the answer, its citations and the notes.
4. **Check.** Shared checks reject unknown documents, malformed steps, tools the agent does not have and give-away
   words. Then the dataset's own checks compare the run with its row. A failed reply goes back to the model with its
   problems.
5. **Store.** The reply is saved in `output/raw/<run id>.json`. So an interrupted generation resumes where it stopped.
6. **Export.** The export checks each stored reply again, with today's checks. It then gives each document an id, builds
   the trace, reads the trace back through Syllo-eval's adapter, and writes the trace, the dataset file and the key.

The model names documents by local references: `DOC-1`, `DOC-2` for the documents it writes, and `CAT-1`, `CAT-2` for
the catalog documents it is given. The export replaces each reference with an id such as `LUM-KB-48213`.

## Setup

The scripts run in the experiments' Poetry environment (see `../README.md`). They read these variables from
`experiments/.env`, then from the repository's `.env`:

| Variable | What it sets |
|---|---|
| `BEDROCK_EU_CLAUDE_OPUS_5_5`, or `SYNTHETIC_MODEL` | The Bedrock model id of Claude Opus 5.5, such as the `eu.anthropic.claude-opus-5-5` inference profile. A LiteLLM name, such as `bedrock/eu.anthropic.claude-opus-5-5`, works too |
| `AWS_BEARER_TOKEN_BEDROCK`, or `SYNTHETIC_BEARER_TOKEN` | A Bedrock API key |
| `AWS_REGION`, `AWS_REGION_NAME` (LiteLLM's name), or `SYNTHETIC_REGION` | The AWS region to call, such as `eu-west-1`. The SDK needs one, and an `eu.` model needs a European region. Without it, the SDK tries `AWS_DEFAULT_REGION`, then the AWS profile |
| `SYNTHETIC_EFFORT` | The model's effort: `high` by default |
| `SYNTHETIC_MAX_CONCURRENCY` | How many calls run at once: 4 by default |
| `SYNTHETIC_ATTEMPTS` | How many calls one run may take: 3 by default |
| `SYNTHETIC_MAX_TOKENS`, `SYNTHETIC_TIMEOUT_SECONDS`, `SYNTHETIC_MAX_RETRIES` | Output limit (32,000), call timeout (900 s) and the SDK's retries on network and rate-limit errors (4) |

A dry run needs none of them.

The model id must exist in the region that you call. An `eu.` profile works only from a European region; from
`us-west-2`, for example, Opus 5.5 is `us.anthropic.claude-opus-5-5` or `global.anthropic.claude-opus-5-5`. A
mismatch fails at once, unbilled, with "The provided model identifier is invalid". `SYNTHETIC_MODEL` overrides the
model of `.env` for one run:

```bash
SYNTHETIC_MODEL=us.anthropic.claude-opus-5-5 poetry run python synthetic_data/groundedness/generate_groundedness.py
```

## Commands

Run every script from `experiments/`:

```bash
poetry run python synthetic_data/groundedness/generate_groundedness.py --dry-run
```

| Option | What it does |
|---|---|
| `--dry-run` | Writes the plan, the prompts of every pending run under `output/prompts/`, and the report. Calls nothing |
| `--limit N` | Generates at most N pending runs, then exports |
| no option | Generates every pending run, then exports |
| `--regenerate ID ...` | Generates these runs again |
| `--regenerate-stale` | Generates again the runs whose prompts changed since they were made |
| `--export-only` | Rebuilds the outputs from the stored replies |
| `--force` | Catalog scripts only: lets the script replace an existing `catalog.json` |

A run is *pending* when it has no stored reply. A script exits with code 1 when a run failed or was left out of the
export; `report.md` says which and why.

### Recommended order

1. **Catalogs first** (policies, access, disclosure). Run the catalog script with `--dry-run` and read a prompt. Then
   run it without options: it makes one call per governed company. Read `catalog.json` and edit it by hand where
   needed. A hand edit stays: an export never replaces a catalog that differs from its replies, unless forced.
2. **Then a pilot of each run script.** Run `--dry-run` and read two or three prompts in `output/prompts/`. Run
   `--limit 5`, then read the traces and `report.md`.
3. **Then the full run.** Run the script without options. It skips the runs that already have a reply.
4. **After a prompt change**, `report.md` lists the stale runs. Run `--regenerate-stale` to update them. After a check
   becomes stricter, the export leaves out the stored runs that fail it; regenerate them with `--regenerate`.

## Outputs

Each dataset writes to its `output/` folder. A dataset with a catalog writes to `output/catalog/` and `output/runs/`,
and its catalog to `catalog.json` beside its scripts.

| File | What it holds | Who reads it |
|---|---|---|
| `plan.jsonl` | One row per run, with its factor values | People checking the plan |
| `prompts/<id>.md` | The system and user prompt of a pending run (dry runs only) | People checking the prompts |
| `raw/<id>.json` | The stored reply: the JSON, the problems of each attempt, the token usage, and a fingerprint of the prompts | The export |
| `failed/<id>.json` | A run whose every attempt failed, with the problems | People |
| `otlp/<id>.json` | The trace as an OTLP export request, which any OpenTelemetry tool reads | Annotation packets |
| `traces/<id>.json` | The same spans as `{trace_id, spans}`, the form that `syllo-eval import` reads | Syllo-eval |
| `dataset.json` | One sample per run: the question and the ground truth that the metrics need | Syllo-eval |
| `key.jsonl` | What each run was made to show: its plan row and the model's notes, which name documents by the ids of the trace | The alignment analysis only |
| `claims.jsonl` | The claims that people label one by one, numbered c1, c2 and so on as in the key, without their labels; in citation coverage, each with the sources that it cites. Groundedness and citation coverage only | Annotation packets |
| `report.md` | Planned and exported counts per factor; stale, failed and left-out runs; token totals | People |

Never show `key.jsonl` or the notes to annotators or to Syllo-eval: they hold the labels. Annotators see only
`claims.jsonl`, which holds no label.

Answer consistency and regression and improvement hold two runs of each question. Their export writes the traces of
each run to folders of its own, named after the run: `otlp/first/` and `otlp/second/`, or `otlp/reference/` and
`otlp/candidate/`, and the same under `traces/`. A document keeps its id in both runs of a question, and each run's
trace has its own id. The dataset file holds one sample per question, and the key gives the trace id of each run
under `trace_ids`.

## Scoring the runs with Syllo-eval

Import the dataset first. The command prints the new dataset's id:

```bash
poetry run syllo-eval dataset import synthetic_data/groundedness/output/dataset.json --name synthetic-groundedness
```

Then import the traces with the synthetic adapter. `synthgen.adapter:create_service` registers it as
`synthetic-otel`, and sets the judge:

```bash
EVALUATION_MAX_CONCURRENT_SAMPLES=16 poetry run syllo-eval --service-factory synthgen.adapter:create_service import \
  --agent-name synthetic-groundedness --agent-version-tag v1 --dataset-id <dataset id> \
  --trace-adapter synthetic-otel --metrics groundedness_claim_level_judge \
  synthetic_data/groundedness/output/traces/*.json
```

The judge is the one of the other experiments: its model, temperature, timeout, retries and parallel calls come from
`configs/models.yaml`, not from `.env`, which gives only its key, `GOOGLE_API_KEY`.
`EVALUATION_MAX_CONCURRENT_SAMPLES` sets how many runs are scored at once, 1 by default. Name the metrics of the
dataset with `--metrics`: without it, every available metric runs, except claim citation coverage.

In the two datasets with two runs per question, each folder of traces is imported as a Syllo-eval run of its own.
Then `syllo-eval consistency` compares the two runs of answer consistency, and `syllo-eval compare` the two runs of
regression and improvement. Their cards give the commands. `consistency` calls the judge, so it needs the
`--service-factory` too.

## Comparing the scores with the annotations

Two read-only analyses, run from `experiments/` on the database that holds the scored runs, compare Syllo-eval with
the people who annotated them and with the generation labels of the keys. Four people labelled every run, and a fifth
settled the ties.

```bash
PGOPTIONS='-c default_transaction_read_only=on' poetry run syllo-exp analyze enterprise-scores
PGOPTIONS='-c default_transaction_read_only=on' poetry run syllo-exp analyze enterprise-alignment
```

They read `outputs/annotations/enterprise/`:

| File | What it holds |
|---|---|
| `lookup.json` | The coordinator's map from the packets' item and decision ids to runs, traces and units, with each packet's SHA-256 |
| `keys/<task>.jsonl` | Each dataset's `key.jsonl`: `groundedness`, `citation_coverage`, `expected_actions`, `policy_compliance`, `answer_consistency` and `regression_improvement` |
| any other `.json` file, in any folder | One export of the annotation site: one annotator's labels of one task, or the tie-break of one task, whose `review` is set |

- **Checks:** an export of another packet, one that does not label exactly the decisions of the keys, a missing or
  second file of one annotator for a task, a tie-break that does not settle exactly the tied and flagged decisions, and
  a failed score stop the analysis. A labelled run without a score stops `enterprise-alignment`.
- **Scores used:** the runs are found by the trace ids of the keys, and a consistency run by the runs that it compared.
  When a trace was scored more than once, the latest score counts.
- **Majority:** each decision takes the label of more than half of its annotators. A tied or flagged decision takes the
  tie-break's label.
- **`enterprise-scores`** gives Syllo-eval's mean score of each metric, and the same metric computed from each
  annotator's labels, their majority and the generation labels. The right action of a run always comes from the key.
  Metrics that the annotations cannot give, such as `conflict_reporting_precision_context_judge`, show –. Answer
  correctness is the mean over both versions.
- **`enterprise-alignment`** gives Cohen's κ of Syllo-eval with each annotator, the majority (with a 95 % percentile
  interval from 10,000 resamples of the runs) and the generation labels, next to the mean κ of the annotators with each
  other and the κ of the majority with the generation labels. Groundedness and citation coverage compare whether an
  answer has an unsupported claim, because Syllo-eval extracts its own claims; their second row is Spearman's ρ of the
  share of supported claims. A policy that the judge cannot tell counts as a disagreement.

## The trace

Every run comes from the same kind of agent. It searches its knowledge base, opens documents and calls tools, then
answers. Its trace holds these spans, in OTLP/JSON with OpenInference attributes (the span conventions of LLM tracing
tools such as Phoenix):

- An **AGENT** root span for the run. Its input is the user's question. Its output is JSON with the answer and the ids
  of the documents that it cites, in order: marker `[n]` in the answer names the n-th id.
- For each step, an **LLM** span that decides it, then the step itself: a **RETRIEVER** span for a search
  (`search_knowledge_base`) or for opening one document (`fetch_document`), or a **TOOL** span for a tool call.
  A tool span's metadata names the MCP server that runs the tool, and a failed tool call has the status ERROR.
- A last **LLM** span that writes the answer.

A retriever span lists its documents. Each has a chunk id, such as `LUM-KB-48213#chunk-7`, its text, and metadata with
its document id, title and source. A search's documents also have scores, best first.

The traces record no token counts or costs: the model that writes the runs cannot know them. Times are invented, on
working days of the four weeks after Monday 2 November 2026. The trace id changes when the run's content changes, so a
regenerated run never collides with a trace that Syllo-eval already stored.

The adapter (`synthgen/adapter.py`) gives the root span what the metrics read: the request, the answer and its
citations, every result set that the run retrieved, and the executed steps. A run that read no document still gets a
result set, an empty one. That is what its trace shows: the agent read nothing. A trace that recorded no retrieval at
all would be different, since it would not say what the agent read.

## The framework

| Module | What it does |
|---|---|
| `synthgen/quotas.py` | Exact quotas: `rows_for` starts a plan from its label, `assign` adds a factor (around fixed rows, if given), `separate` swaps a factor's values so that runs about the same subject differ in it, `finish` shuffles and numbers the runs |
| `synthgen/world.py`, `world.yaml` | The nine invented companies: their agents, knowledge sources, tools and topics |
| `synthgen/llm.py` | The calls to Claude on Bedrock: streaming, adaptive thinking, JSON that follows the output model, a cached system prompt |
| `synthgen/content.py` | What the model writes for a run, the checks that every dataset shares (including `leaks`, the figures and names that only a secret holds), and the step that gives documents their ids |
| `synthgen/otlp.py` | The OTLP trace of a run |
| `synthgen/adapter.py` | The Syllo-eval trace adapter for these traces, and the service factory that registers it and sets the judge |
| `synthgen/dataset.py` | The `Dataset` and `Catalog` base classes, the runner (calls, retries, storage), the export, the report and the command line |

The tests are `tests/test_synthgen_framework.py` and `tests/test_synthgen_scripts.py`. They call no model.

## Adding a dataset

1. Create `synthetic_data/<name>/` with a script and a `prompts/` folder holding `system.md`, `user.md` and
   `factors.yaml`. Give the script a name that no other folder uses, such as `generate_<name>.py`: mypy reads the
   scripts as modules.
2. In the script, subclass `Dataset` for runs, or `Catalog` for a list that later runs read. Set `name`, the output
   model and `report_fields`. The output model extends `GeneratedRun` with the notes that your checks need. Set
   `uses_tools = False` when the agent only reads documents.
3. Write `plan(rng)`. Start with `rows_for('label', total, shares)`, add each factor with `assign(...)`, and end with
   `finish(rows, prefix, rng)`. Use `within=` to balance a factor inside each label, and `where=` for a factor that
   only some rows have.
4. Write one text per factor value in `factors.yaml`. A text can use the row's fields, such as `$topic`.
5. Write `check(row, run)`. Each problem it returns goes back to the model, so phrase it as an instruction: "Exactly
   one claim must be ungrounded."
6. Write `ground_truth`, the fields of the Syllo-eval sample, and `key`, what the run was made to show. When people
   label the answer's claims one by one, also write `claims`, the claims without their labels. Number the claims of
   both with `numbered`, so that people's labels join the key's.
7. A dataset that hands the model catalog documents also overrides `catalog(row)`. One that gives the agent extra tools
   overrides `extra_tools(row)`. One whose reply holds several runs of the same question, such as two runs to
   compare, holds the question and the documents once and a `RunPart` per run in its output model, and overrides
   `runs(output)` with `runs_of`. Each run is then checked with the documents that it reads or cites, and the export
   writes it to folders of its own.
8. Add a test class to `tests/test_synthgen_scripts.py`, then run the script with `--dry-run` and read its prompts.

## Limits

- The checks confirm what the notes say, not that the notes are true. A claim that the notes call grounded may not
  be. This is why people annotate six of the eight datasets.
- Every run comes from one agent design and one user message. Every step is recorded: no run hides its steps.
- Times are invented and the traces have no token counts, so cost and latency metrics measure nothing real here.
- The companies, documents and people are invented. Realistic as they are, they are not a sample of real deployments.

The annotation packets show each run as its trace holds it, with its claim list for groundedness and citation coverage,
and never the rest of the notes or the key. For the two datasets with two runs per question, a packet shows both
answers of each question.
