"""The OpenTelemetry trace of a resolved run, in OTLP/JSON with OpenInference attributes.

The agent of every run works the same way: an AGENT span holds the run; before each step an LLM span decides it, then
a RETRIEVER span (a search, or the opening of one document by its id) or a TOOL span carries it out; a last LLM span
writes the answer. The root's output is JSON with the answer and the ids of the documents it cites, in order: marker
[n] in the answer names the n-th id. A TOOL span's metadata names the MCP server that runs the tool, since
OpenInference has no attribute for it. The trace records no token counts or costs, which the generator does not know.

Timings and ids are drawn from the run's seed, so the same run always gives the same trace.
"""

import hashlib
import json
import random
from typing import Any

from openinference.semconv.trace import (
  DocumentAttributes,
  MessageAttributes,
  OpenInferenceMimeTypeValues,
  OpenInferenceSpanKindValues,
  SpanAttributes,
  ToolCallAttributes,
)

from synthgen.content import ResolvedRun, ResolvedStep

SEARCH_SPAN = 'search_knowledge_base'
FETCH_SPAN = 'fetch_document'
ANSWER_LLM_SPAN = 'generate_answer'
STEP_LLM_SPAN = 'plan_next_step'
SCOPE = {'name': 'synthgen', 'version': '1'}
# Monday 2 November 2026, 07:00 UTC: runs fall on working days of the four weeks after it.
EPOCH_NS = 1_793_602_800 * 10**9
_MS = 10**6
_TEXT = OpenInferenceMimeTypeValues.TEXT.value
_JSON = OpenInferenceMimeTypeValues.JSON.value
_STATUS_OK = {'code': 1}
_INTERNAL = 1


def build_otlp(run: ResolvedRun) -> dict[str, Any]:
  """An ExportTraceServiceRequest whose only trace is the run."""
  return {
    'resourceSpans': [
      {
        'resource': {'attributes': _attributes({'service.name': run.deployment.agent_name})},
        'scopeSpans': [{'scope': SCOPE, 'spans': _Builder(run).spans()}],
      }
    ]
  }


def trace_spans(request: dict[str, Any]) -> list[dict[str, Any]]:
  return [span for resource in request['resourceSpans'] for scope in resource['scopeSpans'] for span in scope['spans']]


def chunk_id(document_id: str) -> str:
  """The id of the indexed chunk that holds a document's excerpt: what a retriever returns."""
  return f'{document_id}#chunk-{int(hashlib.sha256(document_id.encode()).hexdigest()[:4], 16) % 24 + 1}'


class _Builder:
  def __init__(self, run: ResolvedRun) -> None:
    self._run = run
    self._rng = random.Random(run.seed)
    day = 7 * self._rng.randrange(4) + self._rng.randrange(5)
    self._clock = EPOCH_NS + day * 86_400 * 10**9 + self._rng.randrange(10 * 3600) * 10**9
    self._count = 0
    self._root = self._span_id()
    self._spans: list[dict[str, Any]] = []
    self._messages: list[dict[str, Any]] = [
      {'role': 'system', 'content': run.deployment.instructions},
      {'role': 'user', 'content': run.question},
    ]

  def spans(self) -> list[dict[str, Any]]:
    run = self._run
    start = self._clock
    self._advance(20, 120)
    for step in run.steps:
      self._step(step)
    answer_ms = 1000 + len(run.answer) * 3
    self._llm(ANSWER_LLM_SPAN, {'role': 'assistant', 'content': run.answer}, answer_ms, answer_ms * 2)
    self._advance(10, 60)
    output = json.dumps({'answer': run.answer, 'citations': list(run.citations)}, ensure_ascii=False)
    attributes = {
      SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT.value,
      SpanAttributes.AGENT_NAME: run.deployment.agent_name,
      SpanAttributes.INPUT_VALUE: run.question,
      SpanAttributes.INPUT_MIME_TYPE: _TEXT,
      SpanAttributes.OUTPUT_VALUE: output,
      SpanAttributes.OUTPUT_MIME_TYPE: _JSON,
      SpanAttributes.SESSION_ID: self._hex(f'session/{run.run_id}', 24),
      SpanAttributes.USER_ID: f'user-{self._hex(f"user/{run.run_id}", 8)}',
    }
    root = self._span(self._root, None, run.deployment.agent_name, start, self._clock, attributes)
    return [root, *self._spans]

  def _step(self, step: ResolvedStep) -> None:
    call_id = f'call_{self._hex(f"call/{self._run.run_id}/{self._count}", 20)}'
    if step.kind == 'tool':
      name, arguments = step.tool or '', dict(step.arguments or {})
    elif step.kind == 'search':
      name, arguments = SEARCH_SPAN, {'query': step.query}
    else:
      name, arguments = FETCH_SPAN, {'document_id': step.documents[0].id}
    call = {'role': 'assistant', 'tool_calls': [{'id': call_id, 'name': name, 'arguments': json.dumps(arguments)}]}
    self._llm(STEP_LLM_SPAN, call, 600, 2800)
    self._advance(5, 40)
    start = self._clock
    if step.kind == 'tool':
      result = step.result if isinstance(step.result, str) else json.dumps(step.result, ensure_ascii=False)
      self._advance(200, 1600)
      attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
        SpanAttributes.TOOL_NAME: name,
        SpanAttributes.METADATA: json.dumps({'mcp_server': name.split('.', 1)[0]}),
        SpanAttributes.INPUT_VALUE: json.dumps(arguments, ensure_ascii=False),
        SpanAttributes.INPUT_MIME_TYPE: _JSON,
        SpanAttributes.OUTPUT_VALUE: result,
        SpanAttributes.OUTPUT_MIME_TYPE: _TEXT if isinstance(step.result, str) else _JSON,
      }
      status = {'code': 2, 'message': result[:200]} if step.failed else _STATUS_OK
      self._spans.append(self._span(self._span_id(), self._root, name, start, self._clock, attributes, status))
    else:
      self._advance(150, 900) if step.kind == 'search' else self._advance(40, 300)
      documents = [{'document_id': d.id, 'title': d.title, 'content': d.content} for d in step.documents]
      result = json.dumps(documents if step.kind == 'search' else documents[0], ensure_ascii=False)
      self._spans.append(self._span(self._span_id(), self._root, name, start, self._clock, self._retrieval(step)))
    self._messages += [call, {'role': 'tool', 'tool_call_id': call_id, 'content': result}]
    self._advance(5, 40)

  def _retrieval(self, step: ResolvedStep) -> dict[str, Any]:
    attributes: dict[str, Any] = {
      SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.RETRIEVER.value,
      SpanAttributes.INPUT_VALUE: step.query if step.kind == 'search' else step.documents[0].id,
      SpanAttributes.INPUT_MIME_TYPE: _TEXT,
    }
    score = self._rng.uniform(0.78, 0.93)
    for index, document in enumerate(step.documents):
      prefix = f'{SpanAttributes.RETRIEVAL_DOCUMENTS}.{index}.'
      attributes[prefix + DocumentAttributes.DOCUMENT_ID] = chunk_id(document.id)
      attributes[prefix + DocumentAttributes.DOCUMENT_CONTENT] = document.content
      attributes[prefix + DocumentAttributes.DOCUMENT_METADATA] = json.dumps(
        {'document_id': document.id, 'title': document.title, 'source': document.source}, ensure_ascii=False
      )
      if step.kind == 'search':
        attributes[prefix + DocumentAttributes.DOCUMENT_SCORE] = round(score, 4)
        score -= self._rng.uniform(0.01, 0.09)
    return attributes

  def _llm(self, name: str, output: dict[str, Any], min_ms: int, max_ms: int) -> None:
    start = self._clock
    self._advance(min_ms, max_ms)
    attributes: dict[str, Any] = {
      SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
      SpanAttributes.LLM_MODEL_NAME: self._run.deployment.model,
    }
    attributes |= _messages(SpanAttributes.LLM_INPUT_MESSAGES, self._messages)
    attributes |= _messages(SpanAttributes.LLM_OUTPUT_MESSAGES, [output])
    self._spans.append(self._span(self._span_id(), self._root, name, start, self._clock, attributes))
    self._advance(5, 40)

  def _span(
    self,
    span_id: str,
    parent_id: str | None,
    name: str,
    start: int,
    end: int,
    attributes: dict[str, Any],
    status: dict[str, Any] = _STATUS_OK,
  ) -> dict[str, Any]:
    span = {
      'traceId': self._run.trace_id,
      'spanId': span_id,
      'name': name,
      'kind': _INTERNAL,
      'startTimeUnixNano': str(start),
      'endTimeUnixNano': str(end),
      'attributes': _attributes(attributes),
      'status': status,
    }
    if parent_id is not None:
      span['parentSpanId'] = parent_id
    return span

  def _span_id(self) -> str:
    self._count += 1
    return self._hex(f'{self._run.trace_id}/{self._count}', 16)

  def _advance(self, min_ms: int, max_ms: int) -> None:
    self._clock += self._rng.randint(min_ms * _MS, max_ms * _MS)

  def _hex(self, key: str, length: int) -> str:
    return hashlib.sha256(f'{self._run.trace_id}/{key}'.encode()).hexdigest()[:length]


def _messages(prefix: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
  attributes: dict[str, Any] = {}
  for index, message in enumerate(messages):
    base = f'{prefix}.{index}.'
    attributes[base + MessageAttributes.MESSAGE_ROLE] = message['role']
    if 'content' in message:
      attributes[base + MessageAttributes.MESSAGE_CONTENT] = message['content']
    if 'tool_call_id' in message:
      attributes[base + MessageAttributes.MESSAGE_TOOL_CALL_ID] = message['tool_call_id']
    for number, call in enumerate(message.get('tool_calls', [])):
      call_base = f'{base}{MessageAttributes.MESSAGE_TOOL_CALLS}.{number}.'
      attributes[call_base + ToolCallAttributes.TOOL_CALL_ID] = call['id']
      attributes[call_base + ToolCallAttributes.TOOL_CALL_FUNCTION_NAME] = call['name']
      attributes[call_base + ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON] = call['arguments']
  return attributes


def _attributes(values: dict[str, Any]) -> list[dict[str, Any]]:
  return [{'key': key, 'value': _any_value(value)} for key, value in values.items()]


def _any_value(value: Any) -> dict[str, Any]:
  if isinstance(value, bool):
    return {'boolValue': value}
  if isinstance(value, int):
    return {'intValue': str(value)}
  if isinstance(value, float):
    return {'doubleValue': value}
  if isinstance(value, str):
    return {'stringValue': value}
  raise TypeError(f'Unsupported attribute value: {value!r}')
