# AGENTS.md

Guidance for working on Syllo-eval, an open-source agent evaluation library shared by Python, CLI, and HTTP consumers.
Keep this file focused on working rules, architectural boundaries, and where to look.

## Working rules

- Make the smallest correct change. Reuse existing helpers; avoid speculative abstractions and redundant defensive checks.
- Preserve validation at external boundaries, meaningful error handling, and resource cleanup.
- Use 2-space indentation, single quotes, and a 120-character line limit; Ruff enforces formatting.
- Update affected architecture documentation in the same change. Update this file when a boundary, working rule, or navigation entry changes; put implementation details in the owning documentation or code.
- This repository is public. Never add code, names, fixtures, or configuration specific to a particular agent or deployment to `syllo_eval`; downstream packages supply those through the extension points. Tests and examples use synthetic data.
- `experiments/` reproduces the paper as one such downstream package, in its own Poetry project: it may name the paper's public benchmarks and open-source agents, and `syllo_eval` never imports it. Besides the public extension points it uses the `UnitOfWork` repositories and a few other library internals (both listed in its README); the root suite does not run its tests, so run them when changing either.

## Commands and verification

```bash
poetry install
poetry run ruff check .
poetry run ruff format .
poetry run mypy syllo_eval --check-untyped-defs --explicit-package-bases

# Focused tests (co-located unittest modules)
poetry run python -m unittest syllo_eval.evaluation.test_trace_normalization

# Full suite when the change warrants it; includes database integration tests
poetry run python -m unittest discover -s . -p 'test_*.py'

poetry run syllo-eval --help
poetry run uvicorn syllo_eval.API.app:app --host 0.0.0.0 --port 8005
poetry build
```

After each file edit, run the formatter and mypy commands above. Run focused tests appropriate to the change; do not repeat passing tests without new changes or evidence. Check the configured database before integration tests or migrations: tests may load `.env`.

## Architecture and extension boundaries

Fresh evaluation: **persist run plan → call agent → fetch/normalize/persist trace → plan metrics → compute/persist results**.
Repeat evaluation reuses stored traces and runs only metric planning and computation; it must not require agent credentials or construct callers/trace integrations. Import evaluation normalizes exported traces with an adapter selected by name, binds each to exactly one sample by prompt, persists them, then scores them like a repeat. Consistency evaluation compares, per sample, the traces that several ended runs of one agent version stored themselves (a repeat stores none), and plans only the metrics that compare runs.

- **Public boundary:** `EvaluationService` serves library, CLI, and HTTP consumers. The package is `syllo_eval`, distributed as `syllo-eval`; the CLI entry point is `syllo_eval.API.cli.main`. Downstream packages inject callers, trace clients, adapters, metrics, and a judge-client factory, and pass a `service_factory` to `create_app()` and `main()`.
- **Agent independence:** callers execute agents, source clients fetch records, adapters produce canonical traces, and metrics consume canonical observations. Agent-specific interpretation belongs in downstream adapters or custom metrics. The engine registers no caller by default.
- **Metrics:** built-ins and custom instances can be mixed. Keep built-in inventory in `evaluation/metrics/available.py`; the in-memory registry owns implementations, the planner owns span selection/grouping, and the executor owns computation status and persistence. Preserve custom span types, selection hooks, and group targets.
- **Judge prompts:** built-in wording lives in versioned templates under `evaluation/metrics/prompts/`; change it by adding a new version and bumping the `prompt_version` of every metric that uses it. Keep prompts cache-friendly: fixed text first, sample values last, and run-level rubric additions at the end of the system prompt; a value shared by every call of a computation, such as contextual recall's question, may follow them. Additions only add requirements; never replace the rubric.
- **Traces:** validate identities, parent graphs, timestamps, and semantic references before transactional persistence. Namespace source IDs when necessary. Identical ingestion is idempotent; conflicting snapshots must not overwrite repeat inputs. Missing observations differ from observed empty values; never invent retrieval membership, ranks, step links, or timing.
- **Benchmark semantics:** built-in RAG metrics assess the `selected` retrieval stage, separately by result kind; rank metrics skip result sets not marked `ranked`. Claim citation coverage, groundedness, the label-free conflict reporting precision, access violation and disclosure violation instead use every available result set: coverage looks up there the items an answer cites, groundedness judges the answer's claims against all of its items, conflict reporting checks there a conflict that the answer reports, and access and disclosure control look there for the restricted and confidential items that a sample lists; access violation also looks for the tools and services that a sample forbids among the executed steps. Custom metrics may target other stages/spans. Do not silently concatenate independent rankings. Dataset plans use generic `operation`, `instruction`, and optional JSON parameters.

## Configuration and resource ownership

- Declare configuration in `EnvSettings` blocks with an `env_prefix`; use `validation_alias` for fixed deployment names. Engine settings live in `settings.py`; integration/process settings live with their owner. Never read the environment outside settings blocks, except the documented presence checks in logging.
- Explicit settings override environment values. Blank values are unset; malformed nonblank values must fail validation. Entry points load `.env`; package imports must not. Keep `from_env()` only for process-level behavior that cannot be declarative.
- Code defaults are deployment defaults; update `test_settings.py` when changing a default. CLI defaults must not override configured values accidentally.
- Resources created by the service/prepared execution are owned and closed by it, including on preparation failure or cancellation. Injected pools, callers, clients, and custom metric resources remain caller-owned; injected pools must already be initialized. Do not introduce a process-global database pool. Custom metric instances must support concurrent calls.
- Allocate judge/claim clients only for selected metrics. Cancel and await sibling judge calls on failure/cancellation; preserve usage from completed responses. Judge clients validate structured output before returning it.

## Persistence and execution contracts

- Use repository operations through `UnitOfWork`; use `TransactionalUnitOfWork` for atomic multi-operation changes. Plain `UnitOfWork` does not create a transaction.
- Agent/trace failures fail the sample. Individual metric failures become failed computations; judge metrics return them with a `metadata.failure` class and the usage of every judge call. Orchestration or persistence failures fail the compute phase. Persist missing-target skips so reporting retains metric coverage.
- Trace and compute have separate optional deadlines. The trace deadline includes the agent call; lifecycle persistence stays outside deadlines. On cancellation, persist sample failure with shielding, then propagate cancellation.
- Reports read persisted data. Use saved sample/metric plans for totals and coverage, including missing samples and metrics with zero computations. Keep agent usage separate from judge usage and deduplicate by trace/call identity. A call without a reported cost is not free: cost per successful run counts only runs whose every call reports a cost and whose success is known.
- PII masking (`pii_masking.py`) is off by default. When on, free text is masked before every write and when the planner hands spans and ground truths to metrics. Never mask identifiers or a finished judge prompt, since metrics compare IDs and judges echo them. A new stored text field, or a new path that sends text out, must go through the masker.
- Run comparisons read persisted data too and refuse runs scored differently; [`run_comparison.py`](syllo_eval/evaluation/run_comparison.py) holds their outcome and comparability rules.
- Alembic migrations are raw SQL in `syllo_eval/migrations/`, without ORM autogeneration. Never run them from application startup or the image's command: the Compose `migrate` service applies them before the API starts, and other deployments apply them as their own step. Confirm the database target before `poetry run alembic upgrade head`.

## Where to look

Paths below are relative to `syllo_eval/`, unless linked otherwise. Read only the areas relevant to the task.

| Task | Start here |
|---|---|
| Service/API/CLI assembly | `service.py`, `API/app.py`, `API/cli.py` |
| Execution, cancellation, repeats | `orchestration/evaluation_orchestrator.py`, `execution/sample_executor.py`, `execution/agent_caller/` |
| Canonical models, adapters, ingestion | `model.py`, `trace_semantics.py`, `evaluation/trace_adapter.py`, `evaluation/trace_processor.py`, `evaluation/trace_import.py` |
| Trace source clients (Phoenix, Langfuse, LangSmith) | `infrastructure/arize.py`, `infrastructure/langfuse.py`, `infrastructure/langsmith.py`, shared retries in `infrastructure/http_retry.py`; `TRACE_SOURCE_PROVIDER` selects one |
| Metrics, judges, reporting | `evaluation/metrics/`, `evaluation/metric_planner.py`, `evaluation/plan_executor.py`, `evaluation/judge/`, `evaluation/evaluation_report.py`, `evaluation/run_comparison.py` |
| Datasets, settings, persistence | `datasets/`, `settings.py`, `infrastructure/`, `migrations/` |
| Personal data masking | `pii_masking.py`; behavior in the README's "Personal data masking" |
| Paper experiments (downstream package) | [experiments/README.md](experiments/README.md) |

Read [trace normalization](docs/trace-normalization.md) for adapter contracts and retrieval semantics.
When adding a metric, follow the [add-metric skill](.agents/skills/add-metric/SKILL.md).
See [the database diagram](docs/ER_diagram.mmd) for entity relationships.

Do not append endpoint catalogs, field inventories, provider workarounds, release history, or agent-specific walkthroughs here.
Keep those with their implementation or focused documentation, and link to them when useful.
