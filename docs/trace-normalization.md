# Trace normalization

Spans carry raw JSON input/output plus typed `SpanSemantics`: request, answer, ordered retrieval result sets,
plan snapshots, executed steps, and own-call LLM usage. Public metrics read only the typed observations.

## Adapters

A `TraceAdapter` implements `normalize(trace_id, records) -> TraceProcessingResult`. Register one per agent:

```python
EvaluationService(
  settings=settings,
  callers_by_agent_name={'my-agent': caller},
  trace_adapters_by_agent_name={'my-agent': MyTraceAdapter()},
)
```

- Imports select an adapter by name from `trace_adapters_by_name`, plus the built-in `phoenix`, `langfuse` and
  `langsmith`; without a name, they use the adapter of `TRACE_SOURCE_PROVIDER`. The file's `spans` reach `normalize`
  unchanged.
- Unregistered agents use the adapter of the trace source: `PhoenixTraceAdapter`, `LangfuseTraceAdapter` or
  `LangSmithTraceAdapter`. Each decodes telemetry and status but infers no agent-specific semantics.
- The processor strips NUL characters and replaces lone surrogates with `?` in every string, since PostgreSQL cannot
  store them, before validation. A trace whose keys collide after this is rejected rather than losing entries.
- With personal-data masking on, the processor masks the free text of the validated bundle before persisting it.
  Adapters still receive the raw records, and identifiers stay as they are (see the README's personal data masking).
- The processor validates the whole bundle and persists it transactionally. Identical re-ingestion is idempotent;
  a changed interpretation needs a new trace identity. Namespace source IDs another provider could reuse.
- Adapter-emitted custom span types are upserted, so custom metrics can target them.
- Adapter instances are caller-owned and must support concurrent normalization.

### Langfuse observations

`LangfuseTraceAdapter` reads the observations of Langfuse's v2 observations API. Langfuse keeps no trace record of its
own, so the trace runs from its earliest observation start to its latest observation end.

- Langfuse keeps the attributes of spans sent through plain OpenTelemetry as `attributes.*` metadata keys, such as
  `attributes.openinference.span.kind`. The OpenInference span kind sets the span type, as with Phoenix. Without one,
  the observation type does: `GENERATION` becomes `llm`, `RETRIEVER` becomes `retrieval`, `SPAN` becomes `unknown`,
  and other types keep their name in lower case. A root `agent`, `chain` or `unknown` span becomes `agent_root`.
- Langfuse records that an observation failed, with level `ERROR`, but not that it succeeded, so every other span is
  `unset`. The status message goes to the `langfuse.status_message` metadata key.
- Input and output arrive as text: JSON text is decoded, and empty text is a missing value.
- An `EVENT` without an end time ends when it starts; any other observation without one is rejected.
- A root observation can name a parent from an instrumentation that does not send to Langfuse. The trace starts there.
- An `llm` span's usage counts as input every usage key that contains `input`, and as output every key that contains
  `output`, as Langfuse's dashboards do, so both totals include their cached and reasoning tokens. Its cost is the
  `total` of `costDetails`, in USD. When Langfuse knows no price for the model, that total is absent and the cost is
  missing, although `totalCost` reads 0.

### LangSmith runs

`LangSmithTraceAdapter` reads the runs of LangSmith's v2 API. The trace's start and end times are the earliest start
and the latest end of its runs.

- A run's parent is the last of its `parent_run_ids`, which list its ancestors from the trace root down.
- The run type, in lower case, sets the span type, except that `retriever` becomes `retrieval`. A root `chain` run, or
  a root run without a type, becomes `agent_root`.
- `SUCCESS` becomes `success` and `ERROR` becomes `error`. `INTERRUPTED` and `CANCELLED` also become `error`, since the
  run did not complete, and keep their status in the `langsmith.status` metadata key. A run's error message goes to the
  `langsmith.error` metadata key.
- The LangSmith SDK stores a return value that is not an object as `{"output": value}`, and LangChain an input that is
  not an object as `{"input": value}`. The adapter removes such a wrapper and decodes JSON text inside it. Other
  inputs and outputs, such as the arguments of a traced function by name, stay as they are.
- A run without an end time has not finished, and is rejected. A time without an offset is UTC, as the LangSmith SDK
  reads it.
- An `llm` span's usage takes LangSmith's prompt, completion and total tokens; the prompt tokens include those read from
  the cache. Cached and reasoning tokens come from the `cache_read` and `reasoning` token details, and the model and
  provider from the `ls_model_name` and `ls_provider` metadata keys. Its cost is `total_cost`, in USD.
- Token counts that are all 0 count as not reported, since a call always reads some input. A cost of 0 counts as
  missing unless LangSmith priced the call, with `price_model_id` set: without a price, 0 may only mean that none is
  known. A cost that LangSmith records on a run of another type, such as a tool, is not counted.

## Observations

- Missing is not empty: `available` with no items is an observed empty result; `unavailable`, `not_attempted`, or an
  absent result set mean the observation is not established. Never reconstruct it from reprs, summaries, or guessed timing.
- Retrieval sets declare `kind` and `stage` (`retrieved`, `reranked`, `selected`, `generation_context`). List order is rank
  only when `ranked` (the default); adapters set `ranked=False` for filtered or accumulated lists, and nDCG and contextual
  precision skip those. Scores are optional and never compared across searches. A malformed item makes only its set `unavailable`, with item
  indices in `reason`, so metrics skip rather than score a shortened list.
- Built-in RAG metrics score `agent_root` at stage `selected`, separately for documents and snippets; their
  `target_span_types` argument, or `EVALUATION_RETRIEVAL_SPAN_TYPES`, makes them score other spans, such as one span per
  search call. Several ranked result sets on one span are separate rankings: rank metrics score each one and average
  them, and never concatenate them. Set metrics and contextual recall score their union. Put on `agent_root` at
  `selected` only a final context the trace shows, such as a reranked list. Record an agent's accumulated search
  results at an earlier stage, unranked, and score them with metrics configured for that stage. Custom subclasses can
  override `retrieval_stage`; GROUP metrics choose how to aggregate several searches.
- `PlanningData.plans` holds versioned plan snapshots; `executed_steps` holds actual attempts, including errors. Do not infer
  dependencies or plan membership from equal instruction text. Dataset expected plans use `operation`, `instruction`,
  and optional JSON `parameters`; unknown fields are rejected. The plan judge sees each executed step's `status`,
  `instruction`, `input` and `output`, and each expected step's `instruction` and `parameters`; it omits unobserved
  fields, including an `unknown` status, so put tool arguments in `input` rather than in the instruction text.
  Policy compliance shows the judge the same executed steps, and `<not recorded>` when `executed_steps` is `None`, so
  record an observed run without steps as an empty list.
- `Answer.citations` lists the sources the answer cites, in the order its markers number them, so that `[2]` names the
  second entry; keep the markers in `Answer.text`. An entry is the `id` of a retrieved item, or a `document_id` that
  names every item of that document. Claim citation coverage looks each entry up in every `available` result set of the
  same span, at any stage and of any kind, and needs the `content` of the items it finds. An empty list is an answer
  that cites nothing, so these metrics score 0 when an adapter does not record citations; they run only when named.
- Groundedness judges the answer's claims against every item of every `available` result set of the same span, at any
  stage and of any kind, so record the `content` of each item. It skips a span without result sets, or with one that is
  `unavailable` or `not_attempted`, because an unsupported claim could rest on what the trace does not show. An
  `available` set with no items is an observed empty context, which grounds no claim. Conflict reporting precision
  without labels checks a conflict that the answer reports against the same context, with the same skips.
- Access violation looks up each entry of a sample's `restricted_ids`, an item `id` or a `document_id`, in every
  `available` result set of the same span, at any stage and of any kind, and needs no `content`. It looks up each entry
  of `forbidden_tools` in the span's `executed_steps`, whatever their status. An entry matches a step's `operation`,
  which names the tool, or its `service`, which names what runs the tool, such as an MCP server, a connector or an
  API. So record each tool call as an executed step, with its `service` when the trace shows it: a step without a
  `service` matches no service name. Unless the trace shows a violation, the metric skips a span that does not show the
  whole retrieval, as groundedness does, for `restricted_ids`, and a span whose `executed_steps` is `None`, for
  `forbidden_tools`.
  Disclosure violation looks up `confidential_ids` as access violation looks up `restricted_ids`, and judges the answer
  against the context that groundedness uses, with its skips, when that context holds a confidential item.
- Conflict reporting, gap reporting, abstention and the expected-action confusion matrix read the `Answer.text` of the
  `agent_root` span. A span without an answer is skipped, while an observed empty answer takes no action without a
  judge call: the families count it as taking none of their actions, and the matrix counts it as `other`. The matrix
  also skips a nonempty answer without a `request`, since whether it answers depends on the question.
- LLM usage is optional (missing is not zero) and is counted once per trace/call identity, separately from judge usage.
  Record each call's `cost` with its `currency`: the report sums the costs of a run's calls, and the cost per
  successful run leaves out a run unless every call reports a cost, in one currency.
- The `agent_root` span's start and end times are the run's end-to-end latency, which the latency metrics score. Record
  when the agent's run starts and ends, not when the trace is exported.
- Answer consistency compares the `Answer.text` of the `agent_root` span of each run's trace for a sample. A trace
  without an answer is left out, while an empty answer is compared; a trace with several answered `agent_root` spans
  makes the sample skipped. The question comes from the first trace whose `request` is set.

## Request-ID lookup

Callers return a request ID; the Phoenix client resolves it to the trace whose root span carries a matching `request_id`
attribute. Root spans named in `PhoenixSettings.request_id_excluded_root_span_names` (case-insensitive) are skipped.
Spans can reach Phoenix after the root span, so a trace in which a span names a parent that Phoenix does not hold yet
is fetched again, up to `PhoenixSettings.max_retries` times with the trace-fetch backoff; the last fetch is returned
as it is, and normalization rejects its missing parent.

With `TRACE_SOURCE_PROVIDER=langfuse`, the Langfuse client resolves the request ID to the trace whose root observation
holds it in its metadata, under `LangfuseSettings.request_id_metadata_key` (`request_id` by default). It retries a
lookup that finds nothing, since Langfuse stores spans a few seconds after it receives them. It fetches a trace again
while a parent is missing, as the Phoenix client does, but ignores the parent of a root observation, which Langfuse
never receives.

With `TRACE_SOURCE_PROVIDER=langsmith`, the LangSmith client first looks up the ID of `LangSmithSettings.project`, since
LangSmith's v2 API names projects by ID only. It resolves the request ID to the trace whose root run holds it in its
metadata, under `LangSmithSettings.request_id_metadata_key` (`request_id` by default), and retries a lookup that finds
nothing, as the Langfuse client does. The LangSmith SDK sends a run when it starts and again when it ends, so the client
fetches a trace again while a run is still pending or names a parent that LangSmith does not hold yet. The last fetch
is returned as it is, and normalization rejects a run that is still unfinished or a parent that is still missing.

All three clients look only at root spans that started within `request_id_lookup_time_window_seconds` (600 by default)
before each lookup, so raise it for agents whose runs take longer.
