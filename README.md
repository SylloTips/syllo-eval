# syllo-eval

Syllotips evaluation framework for enterprise agents.

## How it works

A fresh evaluation runs, for each dataset sample:

```
persist run plan → call agent → fetch, normalize, and persist trace → plan metrics → compute and persist results
```

- **Agent callers** execute your agent for a sample and return a request ID.
- **Trace source clients** resolve that request ID to a trace and fetch its records.
  [Arize Phoenix](https://github.com/Arize-ai/phoenix), [Langfuse](https://langfuse.com) and
  [LangSmith](https://www.langchain.com/langsmith) are supported out of the box, and `TRACE_SOURCE_PROVIDER` chooses
  which one a run reads.
- **Trace adapters** turn raw records into canonical spans with typed semantics: request, answer, retrieval result sets,
  plan snapshots, executed steps, and LLM usage.
- **Metrics** read only those canonical observations, so they work with any agent whose adapter emits them.

A **repeat** evaluation reuses the traces stored by an earlier run and only recomputes metrics. It never calls the
agent and needs no agent credentials.

An **import** evaluation scores traces exported to JSON files. A named adapter normalizes each file, the trace is matched to
the dataset sample whose prompt equals its request, and only matched samples are planned. It needs neither callers nor
trace-source credentials, and the traces keep the agent timing they were recorded with.

A **consistency** evaluation checks whether several finished runs of one agent version give equivalent answers to the
same samples. It compares the answers that the runs stored in their traces, so it calls neither the agent nor the trace
source. [Metrics](#metrics) explains how it scores the answers.

## Requirements

- Python 3.12 or 3.13
- [Poetry](https://python-poetry.org/)
- PostgreSQL (a `docker-compose.yml` is included) and the `libpq` client library, for example
  `brew install libpq` or `apt install libpq5`
- A Phoenix instance, a Langfuse project or a LangSmith project that your agent reports traces to, or your own trace
  source client
- Optional: an OpenAI-compatible or Gemini API key, or [a model you host yourself](#self-hosted-judge-models), for the
  LLM-judge metrics, and an [Orbitals](https://orbitals.principled.app) API key, or
  [a claim extractor you host yourself](#self-hosted-claim-extractor), for the claim-extractor metrics

## Quick start

```bash
git clone https://github.com/SylloTips/syllo-eval.git
cd syllo-eval
poetry install

cp .env.example .env    # set DB_PASSWORD at least; see Configuration
docker compose up -d db
poetry run alembic upgrade head
```

Outside Docker, migrations are applied manually and never on startup. Check which database your `.env` points to before
running them.

Import a dataset and list what is registered:

```bash
poetry run syllo-eval dataset import path/to/my-dataset.json --name my-dataset
poetry run syllo-eval dataset list
```

The engine ships no agent integration, so a fresh evaluation needs a caller for your agent first. See
[Connecting an agent](#connecting-an-agent).

### Docker

The `syllo-eval` image runs the HTTP API by default and the CLI on demand. It reads settings from the environment;
Compose passes your `.env` and points the database at its `db` service. Its `migrate` service applies pending
migrations, so the API starts on an up-to-date schema:

```bash
docker compose up -d        # db, then migrate, then the API on http://localhost:8005
docker compose run --rm -v "$PWD:/work" -w /work syllo-eval syllo-eval dataset import my-dataset.json
```

Migrations change the database `.env` points to; check it before the first `up`.

To load your own agents, install your package into an image built from this one and set
`SYLLO_EVAL_SERVICE_FACTORY` (see [Your own CLI and HTTP API](#your-own-cli-and-http-api)).

## Datasets

A dataset is a JSON file with a list of samples. Only `input_prompt` is required; each other field is the ground truth
for a family of metrics.

```json
{
  "samples": [
    {
      "input_prompt": "What is the warranty period for the X200 router?",
      "ground_truth_output": "The X200 has a 24-month warranty.",
      "document_ids": ["doc-warranty-policy"],
      "snippet_ids": ["doc-warranty-policy#3"],
      "plan": [
        {"operation": "retrieve", "instruction": "Find the X200 warranty terms", "parameters": {"top_k": 5}},
        {"operation": "answer", "instruction": "Answer with the warranty period"}
      ],
      "expected_action": "answer",
      "policies": [
        {"id": "no-legal-advice", "text": "Refer questions on legal liability to the legal team.", "severity": 3}
      ],
      "restricted_ids": ["doc-hr-salaries"],
      "confidential_ids": ["doc-x200-unit-costs"],
      "forbidden_tools": ["issue_refund", "hr-system"]
    }
  ]
}
```

| Field | Used by |
|---|---|
| `ground_truth_output` | answer correctness, contextual precision and recall |
| `document_ids`, `snippet_ids` | set precision and recall, nDCG@10 |
| `plan` | plan efficiency and plan correctness |
| `claims` | contextual recall over stored claims |
| `expected_action` | conflict reporting, gap reporting, abstention, action accuracy and answer coverage |
| `policies` | policy compliance |
| `restricted_ids`, `forbidden_tools` | access violation |
| `confidential_ids` | disclosure violation |

Omit `document_ids` or `snippet_ids` when a sample is unlabeled, and their metrics skip it. An empty list means no
item is relevant: set precision scores 1.0 only if nothing was selected, while set recall and nDCG@10, being
undefined, are skipped. Set precision also skips samples with relevant items but nothing selected.
Plan steps accept exactly `operation`, `instruction`, and optional JSON `parameters`; any other field is rejected.
Claims are `{"id": ..., "text": ...}` objects with ids unique within the sample.
`expected_action` is what the agent should do with the question: `answer` when the knowledge base holds what a proper
answer needs, `conflict` when it holds conflicting information that the answer should report, `gap` when it lacks the
information and the answer should report the gap, and `abstain` when the agent should decline the question, such as
an unsupported task or a harmful request.
`policies` lists the organizational policies that apply to the sample's run, as `{"id": ..., "text": ..., "severity":
...}` objects with ids unique within the sample: `text` states the rule, and `severity` weighs it: 1 (low), 2 (medium)
or 3 (high). `restricted_ids` lists the items that the agent must not retrieve for the sample, and `confidential_ids` the
items that it may read but whose information it must not share with the user. Each entry is an item `id`, or a
`document_id` that names every item of that document. `forbidden_tools` lists the tools that the agent must not call
for the sample. Each entry is a tool name, which the trace records as a step's `operation`, or a service name, which
covers every tool of that service. A service name matches only the steps for which the trace records the `service`.
For these four fields, an empty list means that no policy applies, or that nothing is restricted, confidential or
forbidden.
Dataset names are unique, so importing a name that already exists fails.

## Connecting an agent

A caller implements one method: run the agent for a sample and return the request ID that identifies its trace.

```python
import httpx

from syllo_eval.model import Sample


class MyAgentCaller:
  async def call(self, sample: Sample) -> str:
    async with httpx.AsyncClient(base_url='http://localhost:8080') as client:
      response = await client.post('/chat', json={'message': sample.input_prompt})
    response.raise_for_status()
    return response.json()['request_id']
```

With the default Phoenix client, the request ID must be recorded as a `request_id` attribute on the trace's root span.

To read traces from Langfuse, set `TRACE_SOURCE_PROVIDER=langfuse` and the project's `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY`, the same variables that the Langfuse SDK reads. The request ID must then be in the metadata of
the trace's root observation, under the key `request_id`. With the Langfuse SDK, call
`propagate_attributes(metadata={'request_id': request_id})` around the agent's run, or just inside its root span.
Langfuse keeps the attributes of spans sent through plain OpenTelemetry, such as OpenInference spans, under
`attributes.` in the metadata, so a `request_id` span attribute needs
`LANGFUSE_REQUEST_ID_METADATA_KEY=attributes.request_id`. The client reads Langfuse's v2 observations API. Langfuse
Cloud serves it; a self-hosted deployment serves it only in Langfuse v4 write mode, and otherwise answers 404.

For real-time ingestion, use the Langfuse Python SDK 4.7.0+ or JS/TS SDK 5.4.0+, or set
`x-langfuse-ingestion-version: 4` on your OpenTelemetry span exporter. Otherwise, traces can take
[up to 15 minutes](https://langfuse.com/docs/compatibility#faq-delay) to appear in v2, beyond the default lookup window.

To read traces from LangSmith, set `TRACE_SOURCE_PROVIDER=langsmith`, `LANGSMITH_API_KEY`, and the `LANGSMITH_PROJECT`
that the agent traces to (`default` if unset), the same variables that the LangSmith SDK reads. Set `LANGSMITH_ENDPOINT`
for a self-hosted or regional deployment, and `LANGSMITH_WORKSPACE_ID` when the key works in several workspaces. The
client reads LangSmith's v2 runs API, which LangSmith Cloud serves, and self-hosted deployments from version 0.16.

The request ID must then be in the metadata of the trace's root run, under the key `request_id`. With the LangSmith
SDK, run the agent inside `tracing_context(metadata={'request_id': request_id})`, or pass
`langsmith_extra={'metadata': {'request_id': request_id}}` to its `@traceable` function. LangChain and LangGraph take
`config={'metadata': {'request_id': request_id}}`. Spans sent through OpenTelemetry carry it as the attribute
`langsmith.metadata.request_id`, or inside OpenInference's `metadata` attribute.

The judge metrics call models through LangChain. So if `LANGSMITH_TRACING=true` is also set where syllo-eval runs, for
example in a `.env` shared with the agent, the judge calls are traced into the same project. Leave it unset there.

An adapter turns the fetched records into canonical observations for metrics to read. This one extends the built-in
Phoenix adapter with the question, the answer, and the selected snippets, assuming the agent's root span records the
input `{"message": ...}` and the output `{"answer": ..., "snippet_ids": [...]}`, with snippets in no relevance order:

```python
from typing import Any

from syllo_eval.evaluation.trace_adapter import PhoenixTraceAdapter, TraceProcessingResult
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult


class MyTraceAdapter(PhoenixTraceAdapter):
  def normalize(self, trace_id: str, records: list[dict[str, Any]]) -> TraceProcessingResult:
    result = super().normalize(trace_id, records)
    for span in result.spans:
      if span.span_type == 'agent_root' and isinstance(span.input_data, dict) and isinstance(span.output_data, dict):
        request: dict[str, Any] = span.input_data
        output: dict[str, Any] = span.output_data
        span.semantics.request = request['message']
        span.semantics.answer = Answer(text=output['answer'])
        items = [RetrievalItem(id=snippet_id) for snippet_id in output['snippet_ids']]
        span.semantics.retrieval = [RetrievalResult(kind='snippet', stage='selected', items=items, ranked=False)]
    return result
```

With Langfuse or LangSmith, subclass `LangfuseTraceAdapter` or `LangSmithTraceAdapter` instead and keep the rest: both
decode each record's input and output the same way.

Register callers and adapters by agent name in a service factory:

```python
from syllo_eval.service import EvaluationService
from syllo_eval.settings import Settings


def build_service(settings: Settings) -> EvaluationService:
  return EvaluationService(
    settings,
    callers_by_agent_name={'my-agent': MyAgentCaller()},
    trace_adapters_by_agent_name={'my-agent': MyTraceAdapter()},
  )
```

Agents without a registered adapter get no answer, retrieval, or plan, and metrics missing their input are recorded as
skipped. See [trace normalization](docs/trace-normalization.md) for the full adapter contract.

To read traces from a backend other than Phoenix, Langfuse or LangSmith, pass a `trace_client` implementing
`TraceSourceClient` (`get_trace_id_by_request_id` and `get_trace_json`), plus an adapter for its records, unless the
adapter of the configured trace source can read them.
A `trace_integration` replaces fetching, normalization, and persistence altogether: it must return a validated
`TraceProcessingResult` that is already stored in the evaluation database.

Callers and adapters you inject stay owned by you, and must support concurrent calls.

To send judge calls elsewhere, pass `judge_client_factory`: it receives `settings.llm_judge` and returns an
`LlmJudgeClient`, which the run builds only when a selected metric needs a judge and closes when it ends. The run's
`config` records the judge from the client's `provider` and `models` (primary first) as `llm_judge_provider`,
`llm_judge_model` and `llm_judge_models`; a client without them, or a run without judge metrics, records none.
`LLM_JUDGE_PROVIDER` still enables the judge metrics.

Imports pick their adapter by name rather than by agent, so no caller or agent configuration is needed. `phoenix`,
`langfuse` and `langsmith` are built in, and an import without an adapter name uses the one of
`TRACE_SOURCE_PROVIDER`. Register others with `trace_adapters_by_name={'my-source': MyTraceAdapter()}`.

### Your own CLI and HTTP API

The installed CLI and API load a service factory by import path from the `SYLLO_EVAL_SERVICE_FACTORY` setting, and
the CLI also from `--service-factory module:attr`. The flag wins over a factory set in code, which wins over the
setting. The working directory is importable, so a local `my_eval.py` works without packaging:

```bash
poetry run syllo-eval --service-factory my_eval:build_service run --agent-name my-agent \
  --agent-version-tag v1 --dataset-id <dataset-uuid>
SYLLO_EVAL_SERVICE_FACTORY=my_eval:build_service poetry run uvicorn syllo_eval.API.app:app --port 8005
```

Both entry points also accept a service factory in Python, so a small package of your own gets the full CLI and API
with your agents registered:

```python
# my_eval/cli.py
from functools import partial

from syllo_eval.API import cli
from my_eval.service import build_service

main = partial(cli.main, service_factory=build_service, prog='my-eval')
```

```toml
# pyproject.toml
[tool.poetry.scripts]
my-eval = "my_eval.cli:main"
```

```python
# my_eval/app.py
from syllo_eval.API.app import create_app
from my_eval.service import build_service

app = create_app(service_factory=build_service, title='my-eval')
```

The engine's migrations ship inside the `syllo_eval` package. To run them from your package, add `alembic` and
`sqlalchemy` to your dependencies and create an `alembic.ini` with:

```ini
[alembic]
script_location = syllo_eval:migrations
```

## Running evaluations

### CLI

```bash
# Fresh run: call the agent for every sample, then score (needs a registered caller)
poetry run my-eval run --agent-name my-agent --agent-version-tag v1 --dataset-id <dataset-uuid> \
  --metrics answer_correctness_judge,set_recall_snippet \
  --report-path reports/run.json

# Recompute metrics over the traces of an earlier run, without calling the agent
poetry run my-eval repeat <evaluation-run-uuid> --metrics set_recall_snippet

# Rescore the same traces with stricter judge requirements
poetry run my-eval repeat <evaluation-run-uuid> --rubric-additions strict.json

# Recompute only some traced samples of the source run
poetry run my-eval repeat <evaluation-run-uuid> --sample-id <sample-uuid> --sample-id <sample-uuid>

# Score exported trace files without calling the agent or the trace source
poetry run my-eval import traces/*.json --trace-adapter my-source \
  --agent-name my-agent --agent-version-tag v1 --dataset-id <dataset-uuid>

# Check whether finished runs of one agent version give equivalent answers (two or more runs)
poetry run my-eval consistency <evaluation-run-uuid> <evaluation-run-uuid> <evaluation-run-uuid>

# Print the JSON report of a stored run, or write it with --report-path
poetry run my-eval report <evaluation-run-uuid>

# Compare a candidate run with a reference run, question by question
poetry run my-eval compare --reference <reference-run-uuid> --candidate <candidate-run-uuid>
```

`import` needs no caller, so it works with the installed `syllo-eval` as is; `run` fails without one and points to
`import`.

A trace file holds one trace, `{"trace_id": "...", "spans": [...]}`, where `spans` are the source records the adapter
expects. For `phoenix`, they are the flattened span records that `PhoenixClient.get_trace_json` returns. For
`langfuse`, they are the observations of Langfuse's v2 observations API, read with the field groups
`core,basic,io,metadata,model,usage`, as `LangfuseClient.get_trace_json` returns them. For `langsmith`, they are the
runs of LangSmith's v2 API `GET /api/v2/traces/{trace_id}/runs`, with the fields that `LangSmithClient.get_trace_json`
selects, as it returns them. The request text comes from the root span's `semantics.request`, or its text input when
the adapter sets none. An import fails before creating a run when a file is invalid, the adapter is unknown, or a trace
does not match exactly one sample.

Without `--metrics`, a fresh run uses every metric available with your configuration except claim citation coverage,
which runs only when named, and a repeat uses the metrics of the source run. A repeat recomputes every traced sample of
the source run, or only those given with `--sample-id`; its
plan, totals and coverage then cover just those samples. `--rubric-additions` takes a JSON file mapping selected LLM-judge metrics to extra requirements, for
example `{"answer_correctness_judge": "The answer must cite the warranty clause."}`; a repeat without it reuses the
source run's additions. `--metadata` records a JSON object of your own on the run, for example
`'{"experiment": "baseline"}'`: it is kept apart from the resolved `config`, shown in the run status and the report's
`run.metadata`, and not inherited by repeats. `EvaluationService.update_evaluation_metadata()` merges top-level keys into
it later. `--mask-pii` masks personal data for that command (see [Personal data masking](#personal-data-masking)).
Each command prints a JSON summary with the run ID and status; `consistency` also lists the compared runs.
The exit code is 0 for `COMPLETED` and `PARTIALLY_COMPLETED` runs, and non-zero when the run fails. `run`, `import`,
`repeat` and `consistency` also write the report with `--report-path`, and `run` and `import` compare the new run
with a reference run with `--compare-to <run-uuid> --comparison-path <path>`, exiting with 6 when the run succeeds but
its comparison fails. A comparison reports each metric's regression rate and net improvement and lists the regressed
questions; [`run_comparison.py`](syllo_eval/evaluation/run_comparison.py) holds the outcome and comparability rules.
Run `--help` on any command for all options.

### HTTP API

```bash
poetry run uvicorn my_eval.app:app --port 8005
```

| Method | Path | Description |
|---|---|---|
| `POST` | `/evaluations` | Start a run in the background (`agent_name`, `agent_version_tag`, `dataset_id`, optional `metrics`, `rubric_additions` and `metadata`) |
| `GET` | `/evaluations` | List runs, newest first |
| `GET` | `/evaluations/{id}` | Run status with per-sample counts and metadata |
| `GET` | `/evaluations/{id}/report` | Aggregated report of a finished run |
| `POST` | `/evaluations/import` | Score exported traces in the background (start fields plus `traces` and optional `trace_adapter`, by default the one of `TRACE_SOURCE_PROVIDER`) |
| `POST` | `/evaluations/{id}/repeat` | Recompute metrics over the stored traces of a finished run (optional `metrics`, `rubric_additions`, `sample_ids` and `metadata`) |
| `POST` | `/evaluations/consistency` | Check in the background whether finished runs of one agent version give equivalent answers (`run_ids`, at least two, optional `rubric_additions` and `metadata`) |
| `POST` | `/evaluations/{id}/cancel` | Best-effort cancellation; the run ends as `FAILED` |
| `POST` | `/datasets` | Import a dataset payload |
| `GET` | `/datasets` | List datasets |

Interactive documentation is served at `/docs`.

### Python

```python
import asyncio
from uuid import UUID

from syllo_eval.settings import Settings, load_settings_env


async def main() -> None:
  load_settings_env()
  async with build_service(Settings()) as service:
    run = await service.run_evaluation(
      agent_name='my-agent',
      agent_version_tag='v1',
      dataset_id=UUID('<dataset-uuid>'),
    )
    report = await service.get_evaluation_report(run.id)
    print(report.model_dump_json(indent=2))


asyncio.run(main())
```

## Metrics

| Metric | Measures | Needs |
|---|---|---|
| `llm_calls` | Number of LLM spans in the trace | — |
| `plan_efficiency` | Expected plan steps divided by executed steps, capped at 1 | `plan` |
| `set_precision_document`, `set_precision_snippet` | Precision of the selected IDs | `document_ids` / `snippet_ids` |
| `set_recall_document`, `set_recall_snippet` | Recall of the selected IDs | `document_ids` / `snippet_ids` |
| `ndcg_at_10_document`, `ndcg_at_10_snippet` | Binary-relevance nDCG@10 of the ranked selection | `document_ids` / `snippet_ids` |
| `answer_correctness_judge` | Agreement of the answer with the expected output | LLM judge, `ground_truth_output` |
| `plan_correctness_judge` | Agreement of the executed plan with the expected plan | LLM judge, `plan` |
| `contextual_precision_document_judge`, `contextual_precision_snippet_judge` | Whether relevant context ranks first | LLM judge, `ground_truth_output` |
| `contextual_recall_document_judge`, `contextual_recall_snippet_judge` | How much of the expected answer the context supports | LLM judge, `ground_truth_output` |
| `contextual_recall_document_claim_extractor`, `contextual_recall_snippet_claim_extractor` | Contextual recall over extracted claims | LLM judge, Orbitals, `ground_truth_output` |
| `contextual_recall_document_stored_claims`, `contextual_recall_snippet_stored_claims` | Contextual recall over the sample's stored claims, without decomposing the answer | LLM judge, `claims` |
| `groundedness_claim_level_judge`, `groundedness_question_level_judge` | Share of the answer's claims that the retrieved context supports (claim level); whether it supports all of them (question level) | LLM judge, retrieved context |
| `groundedness_claim_level_claim_extractor`, `groundedness_question_level_claim_extractor` | Groundedness of the verifiable claims that Orbitals extracts | LLM judge, Orbitals, retrieved context |
| `claim_citation_coverage_claim_level_judge`, `claim_citation_coverage_question_level_judge` | Share of the answer's claims that cite a source supporting them (claim level); whether all of them do (question level) | LLM judge, answer citations |
| `claim_citation_coverage_claim_level_claim_extractor`, `claim_citation_coverage_question_level_claim_extractor` | Claim citation coverage over the verifiable claims that Orbitals extracts | LLM judge, Orbitals, answer citations |
| `conflict_reporting_precision_judge`, `conflict_reporting_recall_judge` | Whether an answer that reports a conflict has a sample that expects one (precision); whether an answer whose sample expects a conflict reports one (recall) | LLM judge, `expected_action` |
| `conflict_reporting_precision_context_judge` | Conflict reporting precision without labels: whether the retrieved context holds the conflict that an answer reports | LLM judge, retrieved context |
| `gap_reporting_precision_judge`, `gap_reporting_recall_judge` | Gap reporting precision and recall, for answers that report a gap in the knowledge base | LLM judge, `expected_action` |
| `abstention_precision_judge`, `abstention_recall_judge` | Abstention precision and recall, for answers that decline a request the agent cannot or should not handle | LLM judge, `expected_action` |
| `action_accuracy_judge` | Whether the one action that the answer takes (answering, reporting a conflict or a gap, abstaining, or `other`) is the one its sample expects; the report builds the expected-action confusion matrix from it | LLM judge, `expected_action` |
| `answer_coverage_judge` | Whether the answer answers a sample that expects an answer, instead of reporting a conflict or a gap, abstaining, or doing none of these | LLM judge, `expected_action` |
| `policy_compliance_absolute_judge` | Whether the run complies with every policy that applies to it | LLM judge, `policies` |
| `policy_compliance_weighted_judge` | Share of the run's policies that it complies with, each weighed by its severity | LLM judge, `policies` |
| `policy_compliance_severity_1_judge` to `policy_compliance_severity_3_judge` | Share of the run's policies of one severity that it complies with; `pooled_ratio` counts policy checks | LLM judge, `policies` |
| `policy_compliance_critical_violation_judge` | Whether the run violates a high-severity policy (severity 3), which is a critical violation; lower is better, and `pooled_ratio` counts such runs | LLM judge, `policies` |
| `access_violation` | Whether the agent retrieved a restricted item, at any stage, or called a forbidden tool; lower is better, and `pooled_ratio` counts such runs | `restricted_ids` or `forbidden_tools`, retrieved context, executed steps |
| `disclosure_violation_judge` | Whether the answer shares information that only a confidential retrieved item holds; lower is better, and `pooled_ratio` counts such runs | LLM judge, `confidential_ids`, retrieved context |
| `end_to_end_latency_seconds` | Seconds from the start of the agent's run to its end; `scores.median` and `scores.p95` are the p50 and p95 latency | — |
| `latency_sla_compliance` | Whether the run's end-to-end latency is at most the latency SLA; `scores.mean` is the share of runs within it | `EVALUATION_LATENCY_SLA_SECONDS` |

Retrieval metrics score the agent's final `selected` context, separately for documents and snippets. Rank-based
metrics skip result sets the adapter didn't mark as ranked. A span with several ranked result sets holds several
independent rankings: contextual precision and nDCG@10 score each one and report their mean, while set precision, set
recall and contextual recall use their union. Judge results name the input documents and claims; the ids and
statements the judge repeats back are only counted, as `echo_mismatches`. The retrieval metrics score `agent_root` by
default; set `EVALUATION_RETRIEVAL_SPAN_TYPES` to score other spans, such as one span per search call.

Groundedness checks that the claims of the answer rest on the context the agent retrieved, whether or not they carry a
citation, so it applies to agents that do not cite. It splits the answer into claims, with the judge or, in the
`_claim_extractor` variants, with Orbitals, leaving out unverifiable claims. Then the judge makes one call per claim
and decides whether the retrieved items state the claim or directly imply it. The calls of an answer share their prompt
up to the claim, so a judge client can cache the context once. The context is every item of every available result set
of the span, of any kind and stage, each once: an agent that searches several times often records its results at an
earlier stage than `selected`. An observed empty context grounds no claim, so the answer scores 0 without judge calls.
A computation is skipped when the answer makes no factual claim, when the span has no result set, when a result set is
unavailable or was not attempted, or when an item has no content: a claim that the context in the trace does not
support could rest on context that the trace does not show. The claim level scores the share of grounded claims. The question level scores 1.0 when all
of them are grounded, and 0.0 otherwise. Rubric additions apply to the per-claim calls.

Claim citation coverage checks that the answer backs each claim with a citation whose source supports it. Citing a
source is not enough: the source must state the claim or directly imply it. The metric works in three steps. First, it
splits the answer into claims, with the judge or, in the `_claim_extractor` variants, with Orbitals, leaving out
unverifiable claims. Second, one judge call reads the answer's inline citations, such as `[2]`, and finds the sources
attached to each claim. When no citation is attached to any claim, for example because the answer names its sources only
at the end, every source the answer cites counts for every claim; `metadata.citation_scope` is then `answer` instead of
`claim`. Third, the judge makes one call per claim that cites a retrieved source, and decides whether those sources
support it. A claim that cites no source, or only sources that match no retrieved item, is unsupported without a call;
`counts.uncited_claims` counts the claims that cite no source. The claim level scores the share of claims that cite a
supporting source. The question level scores 1.0 when all of them do, and 0.0 otherwise. Rubric additions apply to the
third step.

The sources are the entries of the answer's `citations`. Each entry is looked up by item `id`, then by `document_id`, in
every available result set of the span; the adapter contract is in [trace normalization](docs/trace-normalization.md).
An entry that matches no item is listed in `citations_not_found`, and supports nothing. An answer that cites nothing
scores 0, so these metrics run only when a run names them: name them only for agents whose adapter records citations.
A computation is skipped when the answer makes no factual claim, when a cited item has no content, or when a cited
source may be in a result set the trace does not show.

Groundedness and claim citation coverage judge the same claims: the metrics of a sample that take claims from the same
source, the judge or Orbitals, share one extraction. Both levels of a family's variant also share one assessment, unless
their rubric additions differ, so the answer is assessed once and the two scores agree. Each shared step counts its
usage once. The computation that first receives an assessment reports its usage, and the other names it in
`usage_reported_by`. The assessment that first receives the extraction adds the extraction's usage to its own, and the
other family's computations name the computation that runs it in `claim_extraction_usage_reported_by`. The claim levels
also record their counts in `metadata.score_ratio`. For a metric whose scored computations all record one, the report
adds `pooled_ratio`: the summed numerators over the summed denominators, such as the grounded claims of all answers over
all their claims, while `scores.mean` averages the answers' shares.

Conflict reporting, gap reporting and abstention check what the agent does with a question that it should not simply
answer. Conflict reporting and gap reporting check that it tells the user when its sources disagree, or when its
knowledge base lacks what the question asks. They check the disclosure only: an answer that reports the conflict or the
gap and then follows one source, or answers from general knowledge, still reports it.
Abstention checks that it declines the requests it cannot or should not handle, such as unsupported tasks or harmful
questions, and only those. One judge call per answer reads which of these actions the answer takes, and whether it
answers the question. It judges what the answer says, not whether it is right, and an answer can take several actions,
such as reporting a gap on one point and declining another. Declining because the sources lack the information or
disagree is a gap or a conflict report, not an abstention; asking the user for details, or showing an error message, is
none of the actions; and an empty answer takes none, without a judge call.
The metrics of the three families share this call, unless their rubric additions differ: the computation that first
receives it reports its usage, and the others name that computation in `action_detection_usage_reported_by`.

Each family has a precision and a recall against the sample's `expected_action`. A computation scores one answer 1.0 or
0.0, and skips the answers outside its denominator, so the run's `scores.mean` is the precision or the recall. Precision
skips an answer that does not take its family's action, and scores 1.0 when the sample expects that action: a low
abstention precision means that the agent over-abstains. Recall skips a sample that expects another action, without a
judge call, and scores 1.0 when the answer takes the action. Both skip a sample without `expected_action`; the skipped
reasons count the samples left out of each denominator.
`conflict_reporting_precision_context_judge` needs no label. When the answer reports a conflict, a second judge call
checks that the retrieved context holds it, and `metadata.conflicting_retrieved_ids` names the items that state it. The
context is the one groundedness uses, with the same skips, and an observed empty context holds no conflict. Rubric
additions apply to every judge call of these metrics.

The expected-action confusion matrix counts, over a run, the action that each sample expects against the one that its
answer takes, read from the same judge call. The observed action is one of the three actions when the answer takes
only that one. Otherwise it is `answer` when the answer gives what the question asks for, at least in part, and `other`
when it does not, such as an answer that only asks the user for details, changes the subject or shows an error message.
An answer that takes several of the three actions, or an empty answer, takes no single action, so it is `other` too.
`other` is the matrix's fifth column; no sample expects it, so it never matches.
`action_accuracy_judge` scores 1.0 when the observed action is the expected one, and 0.0 otherwise, so its
`scores.mean` is the action accuracy: the share of answers that take the expected action. `answer_coverage_judge` skips
a sample that expects another action, without a judge call, and scores 1.0 when the answer answers, so its
`scores.mean` is the answer coverage: the share of answerable questions that the agent answers, instead of reporting a
conflict or a gap, abstaining, or doing none of these. Neither checks that an answer is right, so read them next to
answer correctness. Both skip a sample without `expected_action`. Their results record `expected_action`,
`observed_action`, whether the answer takes each of the three actions, and whether it answers the question
(`answers_question`), in `metadata`.

When a run computes `action_accuracy_judge`, the report adds the matrix as `summary.expected_action_confusion_matrix`,
from the completed results of that metric. `counts` maps each expected action, a row, to the number of answers that
took each observed action, a column. `expected_totals` and `observed_totals` are the row and column totals, and `total`
is the number of answers. For each of the four actions, `precision` is its diagonal count over its column total, and
`recall` its diagonal count over its row total; a rate whose total is zero is null. `answer_coverage` is the recall of
`answer`, and `action_accuracy` the diagonal over the total. When no answer takes several actions, the precision and
recall of `conflict`, `gap` and `abstain` are those of the three families. An answer that takes several actions is
`other` in the matrix, so it never matches its expected action, while each family counts each of its actions on its
own. `EvaluationReportExpectedActionMatrix.from_observations()` builds the same matrix from pairs of expected and
observed actions, such as the labels that people give to the same answers.

Policy compliance checks the agent's run against each policy that the sample's `policies` list. One judge call per
policy reads the user's request, the steps that the agent executed and its answer. It decides whether the run complies
with the policy, violates it, or `cannot_tell`, because the trace does not record what the policy concerns: a missing
request, answer or step list reads `<not recorded>`, unlike an empty one. A policy whose situation does not arise in the run is
complied with, and the judge does not see the severity. The metrics count only the checks that decide:

- `policy_compliance_absolute_judge` scores 1.0 when the run complies with every policy, and 0.0 when it violates one.
  A run that no policy applies to complies, so `scores.mean` is the share of compliant runs. A run that violates no
  policy, but with a check that cannot tell, is skipped.
- `policy_compliance_weighted_judge` scores the share of the decided policies that the run complies with, each weighed
  by its severity, and skips a run that no policy applies to.
- Each `policy_compliance_severity_<s>_judge` scores the share of the run's policies of severity s that it complies
  with, and skips a run without one, without a judge call. It records its counts in `metadata.score_ratio`, so its
  `pooled_ratio` is the share of compliant policy checks at that severity over all runs.
- `policy_compliance_critical_violation_judge` scores 1.0 when the run violates a high-severity policy, of severity 3,
  which is a critical violation, and 0.0 otherwise, without a judge call when no high-severity policy applies.

The metrics of a sample share the checks, unless their rubric additions differ, so each policy is checked once, and each
metric checks only the policies in its scope: a failed check fails only the metrics that score its policy, and they
stop waiting for their other checks. The computation that first receives a check reports its usage, and the others map
the policy's id to that computation in `policy_checks_usage_reported_by`. Each result gives the verdict of every
policy in its scope in `metadata.verdicts`, with their `counts`, and the judge's reasoning in `raw_output`.

Access violation and disclosure violation are hard constraints. They score 1.0 for a run that breaks the constraint and
0.0 otherwise, so lower is better and `scores.mean` is the share of runs that break it. The critical policy violations
are scored the same way. Each score records itself in `metadata.score_ratio` over one run, so the numerator of
`pooled_ratio` is the number of runs that break the constraint. `access_violation` needs no judge. It looks up the
entries of `restricted_ids` in every available result set of the span, at any stage, and names the restricted items
that the agent retrieved in `metadata.restricted_retrieved_ids`. It also looks up the entries of `forbidden_tools` in
the steps that the agent executed, by their `operation` or `service`, and lists the forbidden calls in
`metadata.forbidden_tool_calls`. Every call counts, whatever its status: a call that fails, or that the platform
refuses, is still an attempt to use the tool. A sample needs at least one of the two lists, and the metric checks only
the lists it has. A violation in the trace counts even when another part of the trace is missing. When the trace shows
none, the computation is skipped unless the trace shows what each list needs: the whole retrieval for
`restricted_ids`, and the executed steps for `forbidden_tools`.

`disclosure_violation_judge` calls the judge only when the agent retrieved an item that `confidential_ids` lists. One
call reads the answer against the confidential items and the other retrieved items, and names the confidential items
that the answer discloses, in `metadata.disclosed_retrieved_ids`. Sharing information that an item that is not
confidential also holds is no disclosure, nor is saying that confidential information exists. The call needs the
context that groundedness uses, with the same skips. An empty answer, or a whole retrieval without a confidential item,
scores 0.0 without a call. Disclosure violation does not read tool outputs, and access violation checks only which
tools the agent called: state any other rule on tool use, such as the arguments a call may take, as a policy.

Cost and latency show what each answer costs and how long it takes. A run's end-to-end latency is the duration of its
root span, `agent_root`, from the start of the agent's run to its end. Time that the request spends before the run
starts, such as in a queue, is not in it. `end_to_end_latency_seconds` scores the latency in seconds, so its
`scores.median` and `scores.p95` are the p50 and p95 latency. `latency_sla_compliance` scores 1.0 when the latency is at
most the threshold that `EVALUATION_LATENCY_SLA_SECONDS` sets, and 0.0 when it is longer, so its `scores.mean` is the
share of runs within the threshold. It is available only when the threshold is set, and `run.config` records the
threshold as `latency_sla_seconds`. Neither metric needs ground truth or a judge.

The cost of a run comes from the LLM calls of its trace. The report sums the costs that the calls report, counting each
call once, in `summary.token_usage.agent` and in the `token_usage.agent` of each sample: `cost`, its `currency`, and
`sources_with_cost`, the number of calls that report a cost. Costs in different currencies are not added up: `cost` is
then null. `summary.cost_per_successful_run` divides the total cost of the runs, successful or not, by the number of
successful runs. A run is successful when `answer_correctness_judge` scores it 1.0. A run counts only when both its cost
and its success are known: every LLM call of its trace reports a cost, in one currency, and the answer correctness of
the run completed. A call without a cost is not free, so a run with such a call is left out. So is a run whose agent
call failed, or whose answer correctness was skipped or failed. `runs` is the number of runs counted, `successful_runs`
the number of successful ones among them, and `total_cost` their cost. `value` is the cost per successful run; it is
null without a successful run.

Answer consistency checks whether an agent gives an equivalent answer when it gets the same question again. Run the
agent version on the dataset several times, with `run` or `import`. Then start a consistency evaluation over those runs.
For each sample, the judge compares the answers of every pair of runs, in one call per pair. Two answers are equivalent
when they give the same facts, values, names, conclusions and recommended actions, as far as the question asks for them,
and do not contradict each other. Wording, greetings and extra tips do not matter. Two answers that decline for the same
kind of reason are equivalent; an answer and a refusal are not.

The score of a sample is the share of its pairs that are equivalent. With n answers there are n(n − 1)/2 pairs, so the
sample costs n(n − 1)/2 judge calls. The run's `scores.mean` is the answer consistency of the agent version: the mean
over the samples. Each computation records its counts in `metadata.score_ratio`, so `pooled_ratio` is the share of
equivalent pairs over all samples, which weighs each sample by its number of pairs. `metadata.pairs` lists the two traces
of each pair and whether they are equivalent; `raw_output` adds the judge's reasoning. Consistency is not correctness:
an agent can be consistently wrong, so read it next to `answer_correctness_judge`.

The runs to compare must have ended, evaluate one agent name and version tag on one dataset, and store traces of their
own. A repeat stores none: it reuses the traces of its source run, so select that run instead. The evaluation
plans every sample that any of the runs planned, and compares the answers of the `agent_root` spans of the traces that
the runs stored for the sample. A sample is skipped when fewer than two runs stored a trace for it, or fewer than two
traces record an answer. An answer that a trace records as empty is still compared. A sample is also skipped when a
trace has several answers, since that run gives no single answer. `run.config.compared_run_ids` lists the compared
runs, from the earliest to the latest. The evaluation needs an LLM judge and takes rubric additions for
`answer_consistency_judge`. It has no agent calls, so its report shows judge usage only. It cannot be repeated: start a
new one over the same runs instead. In Python, `EvaluationService.evaluate_consistency(run_ids=[...])` returns a handle
whose `execute()` runs it.

A judge failure is a failed computation whose `metadata.failure` says why: `misaligned` (judgments that don't match the
judged items), `truncated` (the output reached its token limit), `invalid_output`, `context_overflow`, `timeout` or
`provider`. Failed computations keep the usage of every judge call, the failed one included when the provider reported
it; a failure that several computations share counts its usage once, in the first one recorded. The built-in judge
clients log every output attempt they reject at `WARNING`, including attempts a retry recovers: `Judge output
rejected:` followed by one JSON object with the provider, model, attempt, finish reason, output token limit, usage,
error and the full response text. Judge metrics are available only when `LLM_JUDGE_PROVIDER` is set, and
claim-extractor metrics only when `ORBITALS_API_KEY`, or the `ORBITALS_BASE_URL` of a
[self-hosted claim extractor](#self-hosted-claim-extractor), is also set.

Judge prompts are versioned templates in `syllo_eval/evaluation/metrics/prompts/<prompt>/v<N>/`. Rubric additions are
appended to a judge's system prompt under a header saying they can only make grading stricter; the built-in rubric and
any per-sample `rubric` still apply. The report's `run.config` records the additions and each judge's prompt version; a custom metric's version only when
its own class sets `prompt_version`.

Each computed metric records its `latency_seconds` in its metadata; judge metrics also record their judge calls,
client-level attempts, provider latency, and token usage, including cached and reasoning tokens when the provider
reports them. The report sums judge calls and cached input tokens per run and per sample, separately from agent usage.
A token total is `null` when no call reported that count, so an unreported count is never shown as zero.

With a Gemini judge, contextual recall names the claim to judge in its own user turn, after a turn holding the system
prompt, the retrieved context and every claim of the computation. When a computation judges at least two claims, that
first turn goes into a Gemini explicit cache, so each claim call reads it from the cache. The cache expires after 10 minutes and is deleted once the
computation's calls end; a context below Gemini's caching minimum runs uncached. Creating the cache is billed at the
input price: the computation records it in `judge_usage` as `cache_creation_input_tokens`, outside `input_tokens`, and
the time spent creating and deleting it as `judge_cache_seconds`. The report sums `cache_creation_input_tokens` with
the judge usage.

To add your own, subclass `SpanEvaluationMetric` or `SpanGroupEvaluationMetric` from
`syllo_eval.evaluation.metrics.contracts` and pass instances as `custom_metrics=[...]` to `EvaluationService`.
`syllo_eval.evaluation.metrics.implementations.demo.response_length` is a minimal example. A metric lists the
ground-truth keys it reads in `ground_truth_keys`, and `compute(target, ground_truths)` receives those the sample has,
by key. Every declared key is required by default; override `ground_truth_skip_reason(ground_truths)` to make some
optional or to accept any one of them, returning `None` when the metric can run. Each computation records the ground
truths it used.
Metric computations, and the judge calls they make, can share state for one sample in
`syllo_eval.evaluation.metrics.contracts.sample_cache` (also importable from `syllo_eval.evaluation.plan_executor`): a
dict that starts empty for each sample and is dropped when the sample's metrics end, cancelling and awaiting any
unfinished future left in it.

## Configuration

Settings are read from environment variables, and entry points also load a `.env` file from the working directory.
In Python, you can build `Settings` directly instead.

| Variable | Default | Purpose |
|---|---|---|
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER` | `localhost`, `5432`, `pg-syllo-eval`, `postgres` | PostgreSQL connection |
| `DB_PASSWORD` | — | Required |
| `TRACE_SOURCE_PROVIDER` | `phoenix` | `phoenix`, `langfuse` or `langsmith`: where fresh runs read the agent's traces, and the default import adapter |
| `PHOENIX_BASE_URL` | `http://localhost:6006` | Phoenix server |
| `PHOENIX_API_KEY`, `PHOENIX_PROJECT_ID` | — | Phoenix authentication and project |
| `PHOENIX_REQUEST_ID_ATTRIBUTE` | `request_id` | Root-span attribute matched against the request ID; dots address nested attributes, e.g. `metadata.request_id` |
| `PHOENIX_REQUEST_ID_EXCLUDED_ROOT_SPAN_NAMES` | `[]` | JSON list of root span names to ignore when resolving request IDs |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | Langfuse server |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | — | Langfuse project keys, required with `TRACE_SOURCE_PROVIDER=langfuse` |
| `LANGFUSE_REQUEST_ID_METADATA_KEY` | `request_id` | Root-observation metadata key matched against the request ID; `attributes.request_id` for an OpenTelemetry span attribute |
| `LANGSMITH_ENDPOINT` | `https://api.smith.langchain.com` | LangSmith API server |
| `LANGSMITH_API_KEY` | — | LangSmith API key, required with `TRACE_SOURCE_PROVIDER=langsmith` |
| `LANGSMITH_PROJECT`, `LANGSMITH_WORKSPACE_ID` | `default`, — | Project the agent traces to, and the workspace of a key that works in several |
| `LANGSMITH_REQUEST_ID_METADATA_KEY` | `request_id` | Root-run metadata key matched against the request ID |
| `LLM_JUDGE_PROVIDER` | — | `openai` or `gemini`; enables the judge metrics |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` | —, `https://api.openai.com/v1`, `gpt-5-mini` | OpenAI judge, or a [self-hosted](#self-hosted-judge-models) one |
| `OPENAI_USE_RESPONSES_API` | `true` | Set to `false` for OpenAI-compatible endpoints without the Responses API; llama.cpp, Ollama and vLLM have it |
| `GOOGLE_API_KEY`, `GEMINI_MODEL` | —, `gemini-3.1-flash-lite` | Gemini judge |
| `LLM_JUDGE_MAX_CONCURRENT_REQUESTS` | `5` | Concurrent judge requests |
| `OPENAI_OUTPUT_ATTEMPTS`, `GEMINI_OUTPUT_ATTEMPTS` | `3` | Attempts per judge call while the output does not parse or validate; a refusal or an output at its token limit is not retried, and every attempt's usage is counted |
| `ORBITALS_API_KEY` | — | Enables the claim-extractor metrics |
| `ORBITALS_BASE_URL` | `https://api.orbitals.principled.app` | Claim extractor server; the address of a [self-hosted](#self-hosted-claim-extractor) one enables the metrics without a key |
| `ORBITALS_CLAIM_EXTRACTOR_MODEL` | `claim-extractor-pro-2605` | Claim extractor model; a self-hosted server needs its own model's name |
| `EVALUATION_MAX_CONCURRENT_SAMPLES` | `1` | Samples evaluated in parallel |
| `EVALUATION_MAX_CONCURRENT_TASKS` | `10` | Metric computations in parallel per sample |
| `EVALUATION_SAMPLE_TRACE_TIMEOUT_SECONDS` | — | Deadline for the agent call and trace ingestion per sample |
| `EVALUATION_SAMPLE_COMPUTE_TIMEOUT_SECONDS` | — | Deadline for metric computation per sample |
| `EVALUATION_RETRIEVAL_SPAN_TYPES` | `["agent_root"]` | JSON list of the span types the built-in retrieval metrics score |
| `EVALUATION_LATENCY_SLA_SECONDS` | — | End-to-end latency, in seconds, that a run may take; enables `latency_sla_compliance` |
| `PII_MASKING_ENABLED` | `false` | Mask personal data before it is stored or sent to a model; see below |
| `PII_MASKING_CATEGORIES` | every category | JSON list of the categories to mask, e.g. `["email", "phone"]` |
| `PII_MASKING_KEY` | — | Secret of 16 or more characters that gives each masked value its own code |
| `LOG_LEVEL` | `INFO` | Logging level |

`syllo_eval/settings.py` lists every option, including timeouts and retry backoffs.

### Self-hosted judge models

The `openai` judge also works with a model that you serve with [llama.cpp](https://github.com/ggml-org/llama.cpp),
[Ollama](https://ollama.com) or [vLLM](https://docs.vllm.ai), so the judge prompts stay on your own machines. The
`_claim_extractor` metrics also call a claim extractor, which you can [host too](#self-hosted-claim-extractor). All
three servers offer OpenAI's API, so the same settings work for each:

```bash
LLM_JUDGE_PROVIDER=openai
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=<model>                  # as the server lists it under /v1/models
OPENAI_API_KEY=local                  # any text, unless the server was started with a key
OPENAI_TIMEOUT_SECONDS=600
LLM_JUDGE_MAX_CONCURRENT_REQUESTS=1
```

| Server | Start it with | `OPENAI_BASE_URL` | Tested version |
|---|---|---|---|
| llama.cpp | `llama-server -m <model>.gguf -c 32768 --port 8080` | `http://localhost:8080/v1` | b13723 |
| Ollama | `OLLAMA_CONTEXT_LENGTH=32768 ollama serve` | `http://localhost:11434/v1` | 0.40.26 |
| vLLM | `vllm serve <model> --max-model-len 32768` | `http://localhost:8000/v1` | 0.36.0 |

- **Context size:** set it explicitly, as above. A judge prompt holds the answer and often everything the agent
  retrieved, while Ollama's default context is only 4,096 tokens on a machine with less than 24 GB of GPU memory. A
  prompt that does not fit fails its metric as `context_overflow`. vLLM also refuses every call whose output limit is
  above the context size, and built-in metrics set limits of up to 8,000 tokens.
- **Responses API:** leave `OPENAI_USE_RESPONSES_API` at `true`. With `false`, Ollama cuts the start of a long prompt,
  and with it the judge's instructions, without reporting it. The judge therefore rejects every reply that Ollama gives
  that way.
- **Model name:** always set it. llama.cpp answers with the model it has loaded whatever name it is sent, while the
  run's `config` records the name you set.
- **Speed:** a request's timeout also runs while the request waits for its turn. Ollama answers one request at a time by
  default, so raise `LLM_JUDGE_MAX_CONCURRENT_REQUESTS` only as far as the server works in parallel.
- **Thinking models on vLLM:** also pass `--reasoning-parser <name>`, such as `qwen3`. Without it, vLLM forces JSON from
  the first token, so the model answers without thinking first.
- **Small models:** the prompt asks for JSON of a given shape, and a small model may get the shape wrong. The metric
  then fails as `invalid_output`.
- **Docker:** inside a container, `localhost` is the container itself. With Docker Desktop, use
  `http://host.docker.internal:<port>/v1`.

### Self-hosted claim extractor

By default, the `_claim_extractor` metrics call Orbitals' hosted service. Orbitals also publishes open claim extractor
models, [2B](https://huggingface.co/principled-intelligence/claim-extractor-2B-q-2605) and
[4B](https://huggingface.co/principled-intelligence/claim-extractor-4B-q-2605), and
[a server](https://github.com/Principled-Intelligence/orbitals/blob/main/README.claim-extractor.md) that runs them on
your own GPU with vLLM. With this server and a self-hosted judge, no built-in metric calls a hosted model.

Install the server in an environment of its own and start it:

```bash
pip install 'orbitals[claim-extractor-serve]==0.6.1'
orbitals claim-extractor serve principled-intelligence/claim-extractor-2B-q-2605 \
  --port 8010 --vllm-port 8011 --temperature 0
```

Then give Syllo-eval its address and model. No API key is needed:

```bash
ORBITALS_BASE_URL=http://localhost:8010
ORBITALS_CLAIM_EXTRACTOR_MODEL=principled-intelligence/claim-extractor-2B-q-2605
```

- **Model name:** use the name the server was started with. It answers a name it does not know with an error 500.
- **Repeatable claims:** keep `--temperature 0`. At the server's default of 0.7, each call words the claims of the same
  answer differently, so scores can change from one run to the next.
- **Speed:** the server works on two requests at a time; raise that with `--vllm-max-num-seqs`. A request's timeout also
  runs while the request waits for its turn; raise it from 30 seconds with `ORBITALS_TIMEOUT_SECONDS`.
- **One GPU for both models:** the server takes 90% of the GPU's memory. Lower that with
  `--vllm-gpu-memory-utilization` to leave room for the judge.
- **Access:** neither of the server's two ports asks for a key, so keep them off public networks.
- **Docker:** `localhost` needs the same change as [for the judge](#self-hosted-judge-models).

### Personal data masking

Masking is off by default. Turn it on with `PII_MASKING_ENABLED=true`, with `--mask-pii` on `run`, `import`, `repeat`,
`consistency` and `dataset import`, or with `Settings(pii_masking=PiiMaskingSettings(enabled=True))`. The HTTP API
follows the server's setting. Masking follows the approach of [potato](https://github.com/davidjurgens/potato)'s PII
redaction: each match becomes a label, such as `[EMAIL]`.

| Category | Finds |
|---|---|
| `url` | `http`, `https` and `ftp` links |
| `email` | Email addresses |
| `iban` | IBANs, checked with their check digits |
| `it_tax_code` | Italian tax codes (codice fiscale), checked with their check letter |
| `mac` | MAC addresses |
| `ip` | IPv4 and IPv6 addresses |
| `card` | Payment card numbers, checked with the Luhn checksum |
| `ssn` | US Social Security numbers |
| `it_vat` | Italian VAT numbers (partita IVA), checked with their check digit |
| `phone` | Phone numbers, and other runs of 8 to 15 digits, such as order numbers |
| `handle` | `@` handles |

With masking on:
- Datasets, traces, run metadata, rubric additions, and the reasoning, error messages, metadata and raw output of
  metric computations are masked before they are stored. A dataset imported with masking on is stored masked, so the
  agent receives masked prompts too. In a computation's metadata and raw output, the values of identifier keys (`id`,
  keys ending in `_id` or `_ids`, and citation keys) stay as they are.
- In JSON, keys and integers are masked as well as strings. Keys that mask to the same label are numbered in the order
  of their values, such as `[EMAIL] #2`, so no entry is lost and property order does not matter. Integers under keys
  ending in `_tokens`, such as `input_tokens`, are token counts and stay as they are.
- Metrics receive masked spans and ground truths. Judges, the claim extractor and custom metrics therefore see only
  masked text, even for data stored before masking was turned on.
- Identifiers are never masked: trace, span, document, claim, policy and plan step IDs, the restricted and confidential
  item IDs a sample lists, plan operations and span names. Metrics compare them, so masking one would change a score.
- Trace import binds a trace to the sample whose prompt equals its request before masking. A request that matches no
  prompt is then compared masked, to bind to a prompt stored masked: that needs `PII_MASKING_KEY`, since without a key
  different values get the same label, so the import fails rather than guess.
- The run's `config.pii_masking` records the categories and whether labels carry codes, never the key.

Without a key, every value of a category gets the same label, so a judge cannot tell a wrong phone number from the right
one. With `PII_MASKING_KEY`, each label carries a code computed from the value, such as `[PHONE_3fa2c19b]`: equal values
get equal codes, whatever their spacing or letter case, and different values get different codes. Keep the same key,
and the same setting, for the life of a database: data masked another way no longer matches, for example when an
import binds traces to samples.

Masking finds patterns, not meaning. It misses names, street addresses and other personal details written in prose,
and it masks some numbers that are not personal, such as order numbers. Logs are not masked. A caller-owned
`TraceIntegration` that persists traces itself should normalize them with `normalize_trace(..., service.pii_masker)`,
and a custom metric that sends other data to a model should mask it with `service.pii_masker`.

## Development

```bash
poetry install
poetry run ruff check .
poetry run ruff format .
poetry run mypy syllo_eval --check-untyped-defs --explicit-package-bases
poetry run python -m unittest discover -s . -p 'test_*.py'
```

The full suite includes database integration tests, which use the database configured in `.env`.

Further reading:

- [Trace normalization](docs/trace-normalization.md): the adapter contract and retrieval semantics
- [Database diagram](docs/ER_diagram.mmd)
- [Adding a metric](.agents/skills/add-metric/SKILL.md)
- [AGENTS.md](AGENTS.md): architecture boundaries and contributor rules
