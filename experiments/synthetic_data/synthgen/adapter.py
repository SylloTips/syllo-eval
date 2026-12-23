"""The trace adapter of the synthetic runs, and a service factory that registers it for ``syllo-eval import``.

The adapter reads the OTLP/JSON spans that ``otlp.build_otlp`` writes. It interprets their OpenInference attributes as
this one agent writes them: the root's input is the request and its output the answer with its citations; each
RETRIEVER span is a result set; RETRIEVER and TOOL spans are the executed steps. The root also gets every result set
of the run, since the metrics read the root. The agent records every search and tool call, so a run without a
retriever span read nothing: its root gets an empty result set, an observed empty context.

    poetry run syllo-eval --service-factory synthgen.adapter:create_service import \\
      --agent-name <agent> --agent-version-tag <tag> --dataset-id <uuid> --trace-adapter synthetic-otel <traces...>
"""

import json
from datetime import datetime, timezone
from typing import Any, Literal

from openinference.semconv.trace import DocumentAttributes, OpenInferenceSpanKindValues, SpanAttributes

from syllo_eval.evaluation.trace_adapter import TraceProcessingResult, decode_payload
from syllo_eval.infrastructure.llm_judge import GeminiLlmJudgeClient
from syllo_eval.model import Span, Trace
from syllo_eval.service import EvaluationService
from syllo_eval.settings import LlmJudgeSettings, Settings
from syllo_eval.trace_semantics import (
  Answer,
  ExecutionStep,
  LlmUsage,
  PlanningData,
  RetrievalItem,
  RetrievalResult,
  SpanSemantics,
)

from config import JudgeConfig, load_config
from judge import ConfiguredTemperatureJudgeClient, build_chat_model
from synthgen.otlp import SEARCH_SPAN

ADAPTER_NAME = 'synthetic-otel'
_KINDS = {
  OpenInferenceSpanKindValues.LLM.value: 'llm',
  OpenInferenceSpanKindValues.RETRIEVER.value: 'retrieval',
  OpenInferenceSpanKindValues.TOOL.value: 'tool',
  OpenInferenceSpanKindValues.AGENT.value: 'agent',
}
_STATUS: dict[int, Literal['unset', 'success', 'error']] = {0: 'unset', 1: 'success', 2: 'error'}
_STEP_STATUS: dict[str, Literal['completed', 'error']] = {'success': 'completed', 'error': 'error'}


class SyntheticTraceAdapter:
  def normalize(self, trace_id: str, records: list[dict[str, Any]]) -> TraceProcessingResult:
    spans = [_span(trace_id, record) for record in records]
    roots = [span for span in spans if span.parent_span_id is None]
    if len(roots) != 1 or roots[0].span_type != 'agent_root':
      raise ValueError(f'Trace {trace_id} must have one root span, of kind AGENT')
    root = roots[0]
    output = root.output_data if isinstance(root.output_data, dict) else {}
    answer, citations = output.get('answer'), output.get('citations')
    if not isinstance(root.input_data, str) or not isinstance(answer, str) or not isinstance(citations, list):
      raise ValueError(f'Trace {trace_id} root must hold the request, and the answer and citations as JSON')
    steps = sorted(
      (span for span in spans if span.span_type in {'retrieval', 'tool'}), key=lambda s: (s.start_time, s.external_id)
    )
    retrieval = [result for span in steps for result in span.semantics.retrieval]
    root = root.model_copy(
      update={
        'semantics': SpanSemantics(
          request=root.input_data,
          answer=Answer(text=answer, citations=[str(citation) for citation in citations]),
          retrieval=retrieval or [RetrievalResult(kind='document', stage='retrieved', ranked=False)],
          planning=PlanningData(executed_steps=[_step(span) for span in steps]),
        )
      }
    )
    spans = [root if span.parent_span_id is None else span for span in spans]
    return TraceProcessingResult(
      trace=Trace(
        external_id=trace_id,
        start_time=min(span.start_time for span in spans),
        end_time=max(span.end_time for span in spans),
        source='synthgen',
        adapter=f'{ADAPTER_NAME}:1',
      ),
      spans=spans,
    )


class SyntheticJudgeClient(ConfiguredTemperatureJudgeClient):
  def __init__(self, judge: JudgeConfig, config: LlmJudgeSettings):
    self._chat_model = build_chat_model(judge, config.gemini)
    super().__init__(
      GeminiLlmJudgeClient(config.gemini, config.max_concurrent_requests, self._chat_model), judge.temperature
    )

  async def aclose(self) -> None:
    await self._chat_model.async_client.aclose()


def create_service(settings: Settings) -> EvaluationService:
  """The ``--service-factory`` of the synthetic runs: their adapter, and the judge of ``configs/models.yaml``."""
  judge = load_config().models.judge
  gemini = settings.llm_judge.gemini.model_copy(
    update=judge.model_dump(include={'model', 'timeout_seconds', 'max_retries', 'output_attempts'})
  )
  llm_judge = LlmJudgeSettings(
    provider=judge.provider, max_concurrent_requests=judge.max_concurrent_requests, gemini=gemini
  )
  return EvaluationService(
    settings.model_copy(update={'llm_judge': llm_judge}),
    trace_adapters_by_name={ADAPTER_NAME: SyntheticTraceAdapter()},
    judge_client_factory=lambda config: SyntheticJudgeClient(judge, config),
  )


def _span(trace_id: str, record: dict[str, Any]) -> Span:
  if record.get('traceId') != trace_id:
    raise ValueError(f'Span {record.get("spanId")} belongs to trace {record.get("traceId")}, not {trace_id}')
  attributes = {item['key']: _value(item['value']) for item in record.get('attributes', [])}
  parent_id = record.get('parentSpanId') or None
  kind = _KINDS.get(str(attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)), 'unknown')
  if kind == 'agent' and parent_id is None:
    kind = 'agent_root'
  semantics = SpanSemantics()
  if kind == 'llm':
    semantics = SpanSemantics(
      usage=LlmUsage(call_id=record['spanId'], model=attributes.get(SpanAttributes.LLM_MODEL_NAME))
    )
  elif kind == 'retrieval':
    semantics = SpanSemantics(retrieval=[_result(record['name'], attributes)])
  return Span(
    external_id=record['spanId'],
    trace_id=trace_id,
    parent_span_id=parent_id,
    span_type=kind,
    status=_STATUS.get(int((record.get('status') or {}).get('code', 0)), 'unset'),
    name=record['name'],
    start_time=_time(record['startTimeUnixNano']),
    end_time=_time(record['endTimeUnixNano']),
    input_data=decode_payload(attributes.get(SpanAttributes.INPUT_VALUE)),
    output_data=decode_payload(attributes.get(SpanAttributes.OUTPUT_VALUE)),
    metadata=attributes,
    semantics=semantics,
  )


def _result(name: str, attributes: dict[str, Any]) -> RetrievalResult:
  """A search returns ranked results; opening a document by its id returns that document alone."""
  prefix = f'{SpanAttributes.RETRIEVAL_DOCUMENTS}.'
  indexes = sorted({int(key[len(prefix) :].split('.', 1)[0]) for key in attributes if key.startswith(prefix)})
  items = []
  for index in indexes:
    base = f'{prefix}{index}.'
    metadata = json.loads(attributes.get(base + DocumentAttributes.DOCUMENT_METADATA) or '{}')
    items.append(
      RetrievalItem(
        id=attributes[base + DocumentAttributes.DOCUMENT_ID],
        document_id=metadata.get('document_id'),
        title=metadata.get('title'),
        location=metadata.get('source'),
        content=attributes.get(base + DocumentAttributes.DOCUMENT_CONTENT),
        score=attributes.get(base + DocumentAttributes.DOCUMENT_SCORE),
      )
    )
  search = name == SEARCH_SPAN
  return RetrievalResult(
    kind='document',
    stage='retrieved',
    query=attributes.get(SpanAttributes.INPUT_VALUE) if search else None,
    items=items,
    ranked=search,
  )


def _step(span: Span) -> ExecutionStep:
  output: Any = span.output_data
  if span.span_type == 'retrieval':
    output = [
      {'document_id': item.document_id, 'title': item.title, 'content': item.content}
      for item in span.semantics.retrieval[0].items
    ]
  return ExecutionStep(
    id=span.external_id,
    operation=(span.metadata or {}).get(SpanAttributes.TOOL_NAME) or span.name,
    service=json.loads((span.metadata or {}).get(SpanAttributes.METADATA) or '{}').get('mcp_server'),
    status=_STEP_STATUS.get(span.status, 'unknown'),
    input=span.input_data,
    output=output,
    start_time=span.start_time,
    end_time=span.end_time,
    span_ids=[span.external_id],
  )


def _value(value: dict[str, Any]) -> Any:
  if 'stringValue' in value:
    return value['stringValue']
  if 'intValue' in value:
    return int(value['intValue'])
  if 'doubleValue' in value:
    return float(value['doubleValue'])
  if 'boolValue' in value:
    return bool(value['boolValue'])
  if 'arrayValue' in value:
    return [_value(item) for item in value['arrayValue'].get('values', [])]
  raise ValueError(f'Unsupported attribute value: {value}')


def _time(nanos: str | int) -> datetime:
  seconds, remainder = divmod(int(nanos), 10**9)
  return datetime.fromtimestamp(seconds, tz=timezone.utc).replace(microsecond=remainder // 1000)
