"""Trace normalization boundary. Agent adapters return validated, provider-neutral data."""

import json
from datetime import datetime, timezone
from graphlib import TopologicalSorter
from typing import Any, Literal, Protocol

from pydantic import BaseModel, TypeAdapter, model_validator

from syllo_eval.model import Span, Trace
from syllo_eval.trace_semantics import LlmUsage, SpanSemantics


class TraceProcessingResult(BaseModel):
  trace: Trace
  spans: list[Span]

  @model_validator(mode='after')
  def validate_trace(self) -> 'TraceProcessingResult':
    if self.trace.schema_version != 1:
      raise ValueError('Unsupported canonical trace schema version')
    if not self.spans:
      raise ValueError('A trace must contain spans')
    spans = {
      span.external_id: span for span in sorted(self.spans, key=lambda span: (span.start_time, span.external_id))
    }
    if len(spans) != len(self.spans):
      raise ValueError('Span IDs must be unique within a trace')
    for span in self.spans:
      if span.trace_id != self.trace.external_id:
        raise ValueError('Span belongs to a different trace')
      if span.end_time < span.start_time:
        raise ValueError('Span end_time precedes start_time')
      if span.parent_span_id is not None and span.parent_span_id not in spans:
        raise ValueError(f'Missing parent span: {span.parent_span_id}')
    graph = {key: [span.parent_span_id] if span.parent_span_id else [] for key, span in spans.items()}
    self.spans = [spans[key] for key in TopologicalSorter(graph).static_order()]
    if self.trace.end_time < self.trace.start_time:
      raise ValueError('Trace end_time precedes start_time')
    observed_plans = [plan for span in self.spans if span.semantics.planning for plan in span.semantics.planning.plans]
    plans = {plan.id: plan for plan in observed_plans}
    if len(plans) != len(observed_plans):
      raise ValueError('Plan snapshot IDs must be unique within a trace')
    TopologicalSorter(
      {key: [plan.supersedes_plan_id] if plan.supersedes_plan_id else [] for key, plan in plans.items()}
    ).prepare()
    for plan in plans.values():
      if plan.supersedes_plan_id is not None and plan.supersedes_plan_id not in plans:
        raise ValueError(f'Missing superseded plan: {plan.supersedes_plan_id}')
    for span in self.spans:
      planning = span.semantics.planning
      for step in (planning.executed_steps or []) if planning else []:
        if not set(step.span_ids) <= spans.keys():
          raise ValueError(f'Unknown execution span in step {step.id}')
        if step.plan_id is not None and step.plan_id not in plans:
          raise ValueError(f'Unknown plan in step {step.id}')
        if step.planned_step_id is not None:
          if step.plan_id is None or step.planned_step_id not in {s.id for s in plans[step.plan_id].steps}:
            raise ValueError(f'Unknown planned step in execution step {step.id}')
    return self


class TraceAdapter(Protocol):
  def normalize(self, trace_id: str, records: list[dict[str, Any]]) -> TraceProcessingResult: ...


def decode_payload(value: Any) -> Any:
  """Decode JSON when supplied as text; ordinary text stays text."""
  if isinstance(value, str):
    try:
      return json.loads(value)
    except json.JSONDecodeError:
      return value
  return value


class PhoenixTraceAdapter:
  """Decode Phoenix transport fields without interpreting agent-specific payloads."""

  def normalize(self, trace_id: str, records: list[dict[str, Any]]) -> TraceProcessingResult:
    spans = [self._span(trace_id, record) for record in records]
    if not spans:
      raise ValueError(f'No spans found for trace_id={trace_id}')
    return TraceProcessingResult(
      trace=Trace(
        external_id=trace_id,
        start_time=min(span.start_time for span in spans),
        end_time=max(span.end_time for span in spans),
        source='phoenix',
        adapter='phoenix:1',
      ),
      spans=spans,
    )

  def _span(self, trace_id: str, record: dict[str, Any]) -> Span:
    parent_id = record.get('parent_id')
    kind = str(record.get('attributes.openinference.span.kind') or record.get('span_kind') or 'unknown').lower()
    kind = {'retriever': 'retrieval'}.get(kind, kind)
    if parent_id is None and kind in {'agent', 'chain', 'unknown'}:
      kind = 'agent_root'
    metadata = {key: decode_payload(value) for key, value in record.items() if key.startswith('attributes.')}
    status: Literal['success', 'error', 'unset'] = 'unset'
    if record.get('status_code') == 'OK':
      status = 'success'
    elif record.get('status_code') == 'ERROR':
      status = 'error'
    if record.get('status_message'):
      metadata['phoenix.status_message'] = record['status_message']
    usage = None
    if kind == 'llm':
      # OpenInference reports the call's total cost in US dollars.
      cost = record.get('attributes.llm.cost.total')
      usage = LlmUsage(
        call_id=str(record['context.span_id']),
        model=record.get('attributes.llm.model_name'),
        provider=record.get('attributes.llm.provider'),
        input_tokens=record.get('attributes.llm.token_count.prompt'),
        output_tokens=record.get('attributes.llm.token_count.completion'),
        total_tokens=record.get('attributes.llm.token_count.total'),
        cached_input_tokens=record.get('attributes.llm.token_count.prompt_details.cache_read'),
        cost=cost,
        currency='USD' if cost is not None else None,
      )
    return Span(
      external_id=str(record['context.span_id']),
      trace_id=trace_id,
      parent_span_id=str(parent_id) if parent_id is not None else None,
      span_type=kind,
      status=status,
      name=str(record.get('name') or record['context.span_id']),
      start_time=record['start_time'],
      end_time=record['end_time'],
      input_data=decode_payload(record.get('attributes.input.value')),
      output_data=decode_payload(record.get('attributes.output.value')),
      metadata=metadata,
      semantics=SpanSemantics(usage=usage),
    )


class LangfuseTraceAdapter:
  """Decode the observations of Langfuse's v2 observations API without interpreting agent-specific payloads.

  Spans that an agent instrumented with OpenInference sends to Langfuse get the span types, input, output and
  `attributes.*` metadata keys that ``PhoenixTraceAdapter`` gives them.
  """

  # Span types for OpenInference span kinds, or else for Langfuse observation types, that differ from the lowered name.
  _SPAN_TYPES = {'retriever': 'retrieval', 'generation': 'llm', 'span': 'unknown'}

  def normalize(self, trace_id: str, records: list[dict[str, Any]]) -> TraceProcessingResult:
    observation_ids = {record['id'] for record in records}
    spans = [self._span(trace_id, record, observation_ids) for record in records]
    if not spans:
      raise ValueError(f'No observations found for trace_id={trace_id}')
    return TraceProcessingResult(
      trace=Trace(
        external_id=trace_id,
        start_time=min(span.start_time for span in spans),
        end_time=max(span.end_time for span in spans),
        source='langfuse',
        adapter='langfuse:1',
      ),
      spans=spans,
    )

  def _span(self, trace_id: str, record: dict[str, Any], observation_ids: set[Any]) -> Span:
    observation_id = str(record['id'])
    metadata = {key: decode_payload(value) for key, value in (record.get('metadata') or {}).items()}
    parent_id = record.get('parentObservationId') or None
    # An app root can name a parent from an instrumentation that does not send to Langfuse; the trace starts there.
    if record.get('isRootObservation') and parent_id not in observation_ids:
      parent_id = None
    kind = str(metadata.get('attributes.openinference.span.kind') or record.get('type') or 'unknown').lower()
    kind = self._SPAN_TYPES.get(kind, kind)
    if parent_id is None and kind in {'agent', 'chain', 'unknown'}:
      kind = 'agent_root'
    # Langfuse records that an observation failed, but not that it succeeded.
    status: Literal['success', 'error', 'unset'] = 'error' if record.get('level') == 'ERROR' else 'unset'
    if record.get('statusMessage'):
      metadata['langfuse.status_message'] = record['statusMessage']
    end_time = record.get('endTime')
    if end_time is None:
      if record.get('type') != 'EVENT':
        raise ValueError(f'Observation {observation_id} has no end time')
      # An event is a point in time.
      end_time = record['startTime']
    return Span(
      external_id=observation_id,
      trace_id=trace_id,
      parent_span_id=str(parent_id) if parent_id is not None else None,
      span_type=kind,
      status=status,
      name=str(record.get('name') or observation_id),
      start_time=record['startTime'],
      end_time=end_time,
      input_data=_langfuse_payload(record.get('input')),
      output_data=_langfuse_payload(record.get('output')),
      metadata=metadata,
      semantics=SpanSemantics(usage=_langfuse_usage(observation_id, record, metadata) if kind == 'llm' else None),
    )


def _langfuse_payload(value: Any) -> Any:
  """Langfuse returns input and output as text, which is empty when none was recorded."""
  return None if value is None or value == '' else decode_payload(value)


def _langfuse_usage(call_id: str, record: dict[str, Any], metadata: dict[str, Any]) -> LlmUsage:
  usage: dict[str, Any] = record.get('usageDetails') or {}
  # Read the total from the breakdown: `totalCost` is 0, not null, when Langfuse knows no price for the model.
  cost = (record.get('costDetails') or {}).get('total')
  return LlmUsage(
    call_id=call_id,
    model=record.get('model'),
    provider=metadata.get('attributes.llm.provider'),
    # Counted as Langfuse's dashboards count them, so input and output include their cached and reasoning tokens.
    input_tokens=_usage_sum(usage, 'input'),
    output_tokens=_usage_sum(usage, 'output'),
    total_tokens=usage.get('total'),
    cached_input_tokens=_usage_sum(usage, 'cached', 'cache_read'),
    reasoning_tokens=_usage_sum(usage, 'reasoning'),
    cost=cost,
    currency='USD' if cost is not None else None,
  )


def _usage_sum(usage: dict[str, Any], *names: str) -> int | None:
  """Sum the usage counts whose key contains one of ``names``; None when none does, since missing is not zero."""
  counts = [count for key, count in usage.items() if any(name in key.lower() for name in names)]
  return sum(counts) if counts else None


class LangSmithTraceAdapter:
  """Decode the runs of LangSmith's v2 API without interpreting agent-specific payloads."""

  # An interrupted or cancelled run did not complete, so it counts as failed.
  _STATUSES: dict[str, Literal['success', 'error', 'unset']] = {
    'SUCCESS': 'success',
    'ERROR': 'error',
    'INTERRUPTED': 'error',
    'CANCELLED': 'error',
  }

  def normalize(self, trace_id: str, records: list[dict[str, Any]]) -> TraceProcessingResult:
    spans = [self._span(trace_id, record) for record in records]
    if not spans:
      raise ValueError(f'No runs found for trace_id={trace_id}')
    return TraceProcessingResult(
      trace=Trace(
        external_id=trace_id,
        start_time=min(span.start_time for span in spans),
        end_time=max(span.end_time for span in spans),
        source='langsmith',
        adapter='langsmith:1',
      ),
      spans=spans,
    )

  def _span(self, trace_id: str, record: dict[str, Any]) -> Span:
    run_id = str(record['id'])
    # v2 lists a run's ancestors from the trace root down, so the last one is its parent.
    parent_ids = record.get('parent_run_ids') or []
    parent_id = str(parent_ids[-1]) if parent_ids else None
    kind = str(record.get('run_type') or 'unknown').lower()
    kind = {'retriever': 'retrieval'}.get(kind, kind)
    if parent_id is None and kind in {'chain', 'unknown'}:
      kind = 'agent_root'
    metadata = dict(record.get('metadata') or {})
    status_name = str(record.get('status') or '').upper()
    if status_name in {'INTERRUPTED', 'CANCELLED'}:
      metadata['langsmith.status'] = status_name.lower()
    if record.get('error'):
      metadata['langsmith.error'] = record['error']
    end_time = record.get('end_time')
    if end_time is None:
      raise ValueError(f'Run {run_id} has not finished')
    return Span(
      external_id=run_id,
      trace_id=trace_id,
      parent_span_id=parent_id,
      span_type=kind,
      status=self._STATUSES.get(status_name, 'unset'),
      name=str(record.get('name') or run_id),
      start_time=_langsmith_time(record['start_time']),
      end_time=_langsmith_time(end_time),
      input_data=_langsmith_payload(record.get('inputs'), 'input'),
      output_data=_langsmith_payload(record.get('outputs'), 'output'),
      metadata=metadata,
      semantics=SpanSemantics(usage=_langsmith_usage(run_id, record, metadata) if kind == 'llm' else None),
    )


_DATETIME: TypeAdapter[datetime] = TypeAdapter(datetime)


def _langsmith_time(value: Any) -> datetime:
  """A run time, read as UTC when it has no offset: LangSmith can send its UTC times without one, as its SDK expects."""
  time = _DATETIME.validate_python(value)
  return time if time.tzinfo is not None else time.replace(tzinfo=timezone.utc)


def _langsmith_payload(value: Any, wrapper_key: str) -> Any:
  """Unwrap ``{wrapper_key: value}``, the object in which LangSmith stores a payload that is not an object itself.

  The LangSmith SDK stores a plain return value as ``{"output": value}``, and LangChain a plain input as
  ``{"input": value}``. Unwrapped text that holds JSON is decoded, as for the other sources; other objects stay as
  they are.
  """
  if isinstance(value, dict) and value.keys() == {wrapper_key}:
    return decode_payload(value[wrapper_key])
  return value


def _langsmith_usage(call_id: str, record: dict[str, Any], metadata: dict[str, Any]) -> LlmUsage:
  counts = {name: record.get(name) for name in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
  # A call always reads some input, so counts that are all 0 were not reported, whether LangSmith sends 0 or nothing.
  if not any(counts.values()):
    counts = dict.fromkeys(counts)
  cost = record.get('total_cost')
  # Without a LangSmith price for the model, a cost of 0 may only mean that none is known, and an unknown cost is not 0.
  if cost == 0 and not record.get('price_model_id'):
    cost = None
  prompt_details = (record.get('prompt_token_details') or {}).get('raw') or {}
  completion_details = (record.get('completion_token_details') or {}).get('raw') or {}
  return LlmUsage(
    call_id=call_id,
    model=metadata.get('ls_model_name'),
    provider=metadata.get('ls_provider'),
    # LangSmith's prompt count includes the tokens read from the cache, as LlmUsage expects.
    input_tokens=counts['prompt_tokens'],
    output_tokens=counts['completion_tokens'],
    total_tokens=counts['total_tokens'],
    cached_input_tokens=prompt_details.get('cache_read'),
    reasoning_tokens=completion_details.get('reasoning'),
    cost=cost,
    currency='USD' if cost is not None else None,
  )
