import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from syllo_eval.evaluation.trace_adapter import LangfuseTraceAdapter, LangSmithTraceAdapter, PhoenixTraceAdapter
from syllo_eval.evaluation.trace_processor import TraceProcessor
from syllo_eval.evaluation.metric_planner import MetricPlanner
from syllo_eval.evaluation.metrics.contracts import SpanGroupEvaluationMetric, MetricComputationResult
from syllo_eval.evaluation.metrics.implementations.rag.set_precision import (
  SetPrecisionDocumentMetric,
  SetPrecisionSnippetMetric,
)
from syllo_eval.evaluation.metrics.test_support import span, truth
from syllo_eval.infrastructure.arize import PhoenixClient
from syllo_eval.settings import PhoenixSettings
from syllo_eval.trace_semantics import LlmUsage, PlanSnapshot, PlannedStep, RetrievalResult, RetrievalItem


def record(id, parent=None, name='custom', output=None, **fields):
  now = datetime(2026, 9, 18, tzinfo=timezone.utc)
  return {
    'context.span_id': id,
    'parent_id': parent,
    'name': name,
    'start_time': now,
    'end_time': now,
    'attributes.output.value': output,
    **fields,
  }


class TraceNormalizationTest(unittest.TestCase):
  def test_provider_decoder_preserves_structure_and_does_not_guess_agent_semantics(self):
    result = PhoenixTraceAdapter().normalize(
      't',
      [
        record('child', 'root', output={'items': []}),
        record('root', **{'attributes.final_state': {'answer': 'hidden'}}),
      ],
    )
    self.assertEqual([s.external_id for s in result.spans], ['root', 'child'])
    self.assertIsNone(result.spans[0].semantics.answer)
    self.assertEqual(result.spans[1].output_data, {'items': []})
    with self.assertRaises(ValueError):
      PhoenixTraceAdapter().normalize('t', [record('child', 'missing')])

  def test_invalid_canonical_dependencies_are_rejected(self):
    with self.assertRaises(ValueError):
      PlanSnapshot(id='p', steps=[PlannedStep(id='a', operation='search', depends_on=['b'])])
    with self.assertRaises(ValueError):
      PlanSnapshot(id='p', steps=[PlannedStep(id='a', operation='search', depends_on=['a'])])
    with self.assertRaises(ValueError):
      RetrievalResult(kind='document', availability='unavailable', items=[RetrievalItem(id='d')])


def observation(id, parent=None, type='SPAN', **fields):
  return {
    'id': id,
    'traceId': 't',
    'parentObservationId': parent,
    'type': type,
    'startTime': '2026-12-12T10:00:00.000Z',
    'endTime': '2026-12-12T10:00:02.000Z',
    **fields,
  }


class LangfuseTraceNormalizationTest(unittest.TestCase):
  def test_observations_get_the_span_types_and_payloads_phoenix_gives_openinference_spans(self):
    result = LangfuseTraceAdapter().normalize(
      't',
      [
        observation(
          'root',
          type='CHAIN',
          name='agent',
          input='{"message": "Hi?"}',
          output='Hello.',
          isRootObservation=True,
          metadata={'attributes.openinference.span.kind': 'CHAIN', 'request_id': 'r1'},
        ),
        observation('search', 'root', type='RETRIEVER', metadata={'attributes.openinference.span.kind': 'RETRIEVER'}),
        observation('rerank', 'root', metadata={'attributes.openinference.span.kind': 'RERANKER'}),
        observation(
          'llm',
          'root',
          type='GENERATION',
          input='',
          level='ERROR',
          statusMessage='Rate limited',
          endTime='2026-12-12T10:00:03.000Z',
        ),
        observation('step', 'root', name=None, level='WARNING'),
      ],
    )

    spans = {span.external_id: span for span in result.spans}
    self.assertEqual(
      {id: span.span_type for id, span in spans.items()},
      {'root': 'agent_root', 'search': 'retrieval', 'rerank': 'reranker', 'llm': 'llm', 'step': 'unknown'},
    )
    root, llm, step = spans['root'], spans['llm'], spans['step']
    self.assertEqual((root.input_data, root.output_data, root.status), ({'message': 'Hi?'}, 'Hello.', 'unset'))
    self.assertEqual(root.metadata, {'attributes.openinference.span.kind': 'CHAIN', 'request_id': 'r1'})
    self.assertEqual((llm.input_data, llm.output_data, llm.status), (None, None, 'error'))
    self.assertEqual((llm.metadata or {})['langfuse.status_message'], 'Rate limited')
    self.assertEqual((step.name, step.status, step.parent_span_id), ('step', 'unset', 'root'))
    self.assertEqual((result.trace.source, result.trace.adapter), ('langfuse', 'langfuse:1'))
    self.assertEqual(
      (result.trace.start_time, result.trace.end_time),
      (datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc), datetime(2026, 12, 12, 10, 0, 3, tzinfo=timezone.utc)),
    )

  def test_usage_counts_cached_and_reasoning_tokens_and_an_unpriced_call_has_no_cost(self):
    result = LangfuseTraceAdapter().normalize(
      't',
      [
        observation('root', type='AGENT'),
        observation(
          'priced',
          'root',
          type='GENERATION',
          model='gpt-5-mini',
          metadata={'attributes.llm.provider': 'openai'},
          usageDetails={
            'input': 70,
            'input_cached_tokens': 30,
            'output': 15,
            'output_reasoning_tokens': 5,
            'total': 120,
          },
          costDetails={'input': 0.001, 'output': 0.002, 'total': 0.003},
          totalCost=0.003,
        ),
        # Langfuse sends a total cost of 0 when it knows no price for the model.
        observation(
          'unpriced', 'root', type='GENERATION', model='own-model', usageDetails={}, costDetails={}, totalCost=0
        ),
      ],
    )

    spans = {span.external_id: span for span in result.spans}
    self.assertEqual(
      spans['priced'].semantics.usage,
      LlmUsage(
        call_id='priced',
        provider='openai',
        model='gpt-5-mini',
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        cached_input_tokens=30,
        reasoning_tokens=5,
        cost=0.003,
        currency='USD',
      ),
    )
    self.assertEqual(spans['unpriced'].semantics.usage, LlmUsage(call_id='unpriced', model='own-model'))
    self.assertEqual(spans['root'].span_type, 'agent_root')
    self.assertIsNone(spans['root'].semantics.usage)

  def test_an_app_root_starts_the_trace_and_an_event_takes_no_time(self):
    result = LangfuseTraceAdapter().normalize(
      't',
      [
        observation('root', 'outside', isRootObservation=True),
        observation('event', 'root', type='EVENT', endTime=None),
      ],
    )

    spans = {span.external_id: span for span in result.spans}
    self.assertEqual((spans['root'].parent_span_id, spans['root'].span_type), (None, 'agent_root'))
    self.assertEqual((spans['event'].span_type, spans['event'].end_time), ('event', spans['event'].start_time))
    for records, message in [
      ([observation('root', endTime=None)], 'root has no end time'),
      ([observation('root'), observation('child', 'missing')], 'Missing parent span: missing'),
      ([], 'No observations found'),
    ]:
      with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
        LangfuseTraceAdapter().normalize('t', records)


def langsmith_run(id, *ancestors, run_type='chain', **fields):
  return {
    'id': id,
    'trace_id': 't',
    'parent_run_ids': list(ancestors),
    'run_type': run_type.upper(),
    'status': 'SUCCESS',
    'start_time': '2026-12-12T10:00:00.000Z',
    'end_time': '2026-12-12T10:00:02.000Z',
    **fields,
  }


class LangSmithTraceNormalizationTest(unittest.TestCase):
  def test_runs_get_span_types_statuses_and_unwrapped_payloads(self):
    result = LangSmithTraceAdapter().normalize(
      't',
      [
        langsmith_run(
          'root',
          name='agent',
          inputs={'input': 'Hi?'},
          outputs={'output': '{"answer": "Hello."}'},
          metadata={'request_id': 'r1', 'revision_id': 'v1'},
        ),
        langsmith_run('search', 'root', run_type='retriever', inputs={'query': 'hi'}, outputs={'documents': []}),
        langsmith_run(
          'tool', 'root', run_type='tool', status='ERROR', error='Timeout', inputs={'input': 'x', 'limit': 2}
        ),
        # A time without an offset is UTC, as the LangSmith SDK reads it.
        langsmith_run('parse', 'root', 'tool', run_type='parser', status='CANCELLED', end_time='2026-12-12T10:00:03'),
        langsmith_run('step', 'root', name=None, status='INTERRUPTED'),
      ],
    )

    spans = {span.external_id: span for span in result.spans}
    self.assertEqual(
      {id: span.span_type for id, span in spans.items()},
      {'root': 'agent_root', 'search': 'retrieval', 'tool': 'tool', 'parse': 'parser', 'step': 'chain'},
    )
    root, search, tool, parse, step = (spans[id] for id in ('root', 'search', 'tool', 'parse', 'step'))
    # LangSmith's wrappers are removed, and the text they held is decoded; other objects stay as they are.
    self.assertEqual((root.input_data, root.output_data, root.status), ('Hi?', {'answer': 'Hello.'}, 'success'))
    self.assertEqual(root.metadata, {'request_id': 'r1', 'revision_id': 'v1'})
    self.assertEqual((search.input_data, search.output_data), ({'query': 'hi'}, {'documents': []}))
    self.assertEqual((tool.input_data, tool.output_data, tool.status), ({'input': 'x', 'limit': 2}, None, 'error'))
    self.assertEqual(tool.metadata, {'langsmith.error': 'Timeout'})
    self.assertEqual(
      (parse.parent_span_id, parse.status, parse.metadata), ('tool', 'error', {'langsmith.status': 'cancelled'})
    )
    self.assertEqual((step.name, step.status, step.metadata), ('step', 'error', {'langsmith.status': 'interrupted'}))
    self.assertEqual((result.trace.source, result.trace.adapter), ('langsmith', 'langsmith:1'))
    self.assertEqual(
      (result.trace.start_time, result.trace.end_time),
      (datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc), datetime(2026, 12, 12, 10, 0, 3, tzinfo=timezone.utc)),
    )

  def test_llm_usage_reads_tokens_details_and_cost_and_leaves_unknown_values_missing(self):
    result = LangSmithTraceAdapter().normalize(
      't',
      [
        langsmith_run('root'),
        langsmith_run(
          'priced',
          'root',
          run_type='llm',
          metadata={'ls_model_name': 'gpt-5-mini', 'ls_provider': 'openai'},
          prompt_tokens=100,
          completion_tokens=20,
          total_tokens=120,
          prompt_token_details={'raw': {'cache_read': 30, 'audio': 0}},
          completion_token_details={'raw': {'reasoning': 5}},
          total_cost=0.003,
          price_model_id='price-1',
        ),
        # Zeros may stand for counts and a cost that LangSmith never received.
        langsmith_run('unreported', 'root', run_type='llm', prompt_tokens=0, completion_tokens=0, total_cost=0),
        # A cost of 0 from a price that LangSmith knows is a free call.
        langsmith_run(
          'free', 'root', run_type='llm', prompt_tokens=10, completion_tokens=2, total_cost=0, price_model_id='price-2'
        ),
      ],
    )

    spans = {span.external_id: span for span in result.spans}
    self.assertEqual(
      spans['priced'].semantics.usage,
      LlmUsage(
        call_id='priced',
        provider='openai',
        model='gpt-5-mini',
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        cached_input_tokens=30,
        reasoning_tokens=5,
        cost=0.003,
        currency='USD',
      ),
    )
    self.assertEqual(spans['unreported'].semantics.usage, LlmUsage(call_id='unreported'))
    self.assertEqual(
      spans['free'].semantics.usage,
      LlmUsage(call_id='free', input_tokens=10, output_tokens=2, cost=0, currency='USD'),
    )
    self.assertIsNone(spans['root'].semantics.usage)

  def test_unfinished_runs_missing_parents_and_empty_traces_are_rejected(self):
    for records, message in [
      ([langsmith_run('root', status='PENDING', end_time=None)], 'Run root has not finished'),
      ([langsmith_run('root'), langsmith_run('child', 'root', 'missing')], 'Missing parent span: missing'),
      ([], 'No runs found'),
    ]:
      with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
        LangSmithTraceAdapter().normalize('t', records)


class DocumentGroup(SpanGroupEvaluationMetric):
  metric_name = 'group_recall'

  @property
  def target_span_types(self):
    return ('retrieval',)

  def matches_span(self, span):
    return any(result.kind == 'document' for result in span.semantics.retrieval)

  async def compute(self, spans, ground_truths):
    ids = {item.id for s in spans for result in s.semantics.retrieval for item in result.items}
    return MetricComputationResult(score=float(len(ids)))


class SearchDocumentPrecision(SetPrecisionDocumentMetric):
  retrieval_stage = 'retrieved'

  @property
  def target_span_types(self):
    return ('retrieval',)


class SearchSnippetPrecision(SetPrecisionSnippetMetric):
  retrieval_stage = 'retrieved'

  @property
  def target_span_types(self):
    return ('retrieval',)


class SelectionTest(unittest.IsolatedAsyncioTestCase):
  async def test_document_snippet_and_group_targets_share_the_same_trace(self):
    spans = []
    for id, kind, ids in [('a', 'document', ['d1', 'd2']), ('b', 'snippet', ['s1']), ('c', 'document', ['d2', 'd3'])]:
      target = span(retrieval=[RetrievalResult(kind=kind, items=[RetrievalItem(id=i) for i in ids])])
      target.external_id = id
      spans.append(target)
    metrics = [SearchDocumentPrecision(), SearchSnippetPrecision(), DocumentGroup()]
    truths = [truth(relevant_ids=['d1'])['relevant_document_ids'], truth(relevant_ids=['s1'])['relevant_snippet_ids']]
    truths[0].key = 'relevant_document_ids'
    truths[1].key = 'relevant_snippet_ids'
    uow = AsyncMock()
    uow.__aenter__.return_value = uow
    uow.spans.list_by_trace.return_value = spans
    uow.ground_truths.list_by_sample.return_value = truths
    registry = SimpleNamespace(list_registered=lambda: metrics)
    planner = MetricPlanner(cast(Any, registry), cast(Any, object()))
    with patch('syllo_eval.evaluation.metric_planner.UnitOfWork', return_value=uow):
      items = [item async for item in planner.iter_plan_items('t', uuid4())]
    self.assertEqual([item.target.span_ids for item in items], [['a'], ['c'], ['b'], ['a', 'c']])
    self.assertTrue(all(item.skip_reason is None for item in items))
    self.assertEqual((await metrics[-1].compute(items[-1].target.compute_input, {})).score, 3)

    # The group hook can partition the same selected spans without rewriting ingestion.
    class PartitionedGroup(DocumentGroup):
      def group_spans(self, selected):
        return [(s,) for s in selected]

    partitioned = PartitionedGroup()
    self.assertEqual(len(planner._build_targets(partitioned, 'retrieval', [spans[0], spans[2]])), 2)

  async def test_builtin_rag_targets_final_context_and_custom_metrics_can_score_searches(self):
    raw = span(retrieval=[RetrievalResult(kind='document', items=[RetrievalItem(id='noise')])])
    final = span(
      retrieval=[
        RetrievalResult(kind='document', items=[RetrievalItem(id='noise')]),
        RetrievalResult(kind='document', stage='selected', items=[RetrievalItem(id='right')]),
      ]
    )
    final.span_type = 'agent_root'
    metric = SetPrecisionDocumentMetric()
    planner = MetricPlanner(cast(Any, object()), cast(Any, object()))
    self.assertFalse(metric.matches_span(raw))
    self.assertEqual(metric.target_span_types, ('agent_root',))
    self.assertEqual(len(planner._build_targets(metric, 'agent_root', [final])), 1)
    self.assertEqual((await metric.compute(final, truth(relevant_ids=['right']))).score, 1)
    self.assertEqual((await SearchDocumentPrecision().compute(raw, truth(relevant_ids=['right']))).score, 0)

  async def test_unavailable_target_is_retained_as_a_skip(self):
    target = span(
      retrieval=[RetrievalResult(kind='document', stage='selected', availability='unavailable', reason='not recorded')]
    )
    metric = SetPrecisionDocumentMetric()
    self.assertTrue(metric.matches_span(target))
    self.assertIn('not recorded', metric.input_skip_reason(target) or '')


class IngestionTest(unittest.IsolatedAsyncioTestCase):
  async def test_phoenix_lookup_filters_on_the_configured_attribute(self):
    response = {
      'data': {'projects': {'edges': [{'node': {'spans': {'edges': [{'node': {'context': {'traceId': 't'}}}]}}}]}}
    }
    for attribute, expected in [
      ('request_id', "attributes['request_id'] == 'r1' and parent_id is None"),
      ('metadata.message_id', "attributes['metadata']['message_id'] == 'r1' and parent_id is None"),
    ]:
      with self.subTest(attribute=attribute):
        client = PhoenixClient(PhoenixSettings(project_id='p', request_id_attribute=attribute))
        with patch.object(client, '_post_graphql', new=AsyncMock(return_value=response)) as post:
          self.assertEqual(await client.get_trace_id_by_request_id('r1'), 't')
        self.assertEqual(post.call_args.args[1]['filterCondition'], expected)

  async def test_phoenix_fetch_preserves_status_through_normalization(self):
    client = PhoenixClient(PhoenixSettings())
    for source, expected in [('OK', 'success'), ('ERROR', 'error'), ('UNSET', 'unset'), (None, 'unset')]:
      with self.subTest(status=source):
        node = {
          'name': 'root',
          'spanKind': 'agent',
          'statusCode': source,
          'statusMessage': 'Source detail',
          'context': {'spanId': 's', 'traceId': 't'},
          'startTime': '2026-09-21T10:00:00Z',
          'endTime': '2026-09-21T10:00:01Z',
        }
        response = {
          'data': {
            'getTraceByOtelId': {
              'spans': {
                'edges': [{'node': node}],
                'pageInfo': {'hasNextPage': False},
              }
            }
          }
        }
        with patch.object(client, '_post_graphql', new=AsyncMock(return_value=response)) as post:
          records = await client.get_trace_json('t')
        self.assertIn('statusCode', post.call_args.args[0])
        self.assertIn('statusMessage', post.call_args.args[0])
        normalized = PhoenixTraceAdapter().normalize('t', records).spans[0]
        self.assertEqual(normalized.status, expected)
        self.assertEqual((normalized.metadata or {})['phoenix.status_message'], 'Source detail')

  async def test_phoenix_fetch_waits_for_missing_parent_spans(self):
    def page(*nodes):
      edges = [{'node': {'name': id, 'parentId': parent, 'context': {'spanId': id}}} for id, parent in nodes]
      return {'data': {'getTraceByOtelId': {'spans': {'edges': edges, 'pageInfo': {'hasNextPage': False}}}}}

    partial, complete = (
      page(('root', None), ('child', 'middle')),
      page(('root', None), ('middle', 'root'), ('child', 'middle')),
    )
    for responses, settings, expected in [
      ([partial, complete], PhoenixSettings(), ['root', 'middle', 'child']),
      ([partial, partial], PhoenixSettings(max_retries=2), ['root', 'child']),
    ]:
      with self.subTest(expected=expected):
        client = PhoenixClient(settings)
        with (
          patch.object(client, '_post_graphql', new=AsyncMock(side_effect=responses)) as post,
          patch('syllo_eval.infrastructure.arize.asyncio.sleep', new=AsyncMock()) as sleep,
        ):
          records = await client.get_trace_json('t')
        self.assertEqual([r['name'] for r in records], expected)
        self.assertEqual(post.await_count, 2)
        sleep.assert_awaited_once_with(settings.trace_fetch_initial_backoff_seconds)

  async def test_identical_ingestion_is_idempotent_and_conflicting_content_is_rejected(self):
    records = [record('root')]
    normalized = PhoenixTraceAdapter().normalize('t', records)
    uow = AsyncMock()
    uow.__aenter__.return_value = uow
    uow.traces.get_by_id.return_value = normalized.trace
    uow.spans.list_by_trace.return_value = normalized.spans
    client = AsyncMock()
    client.get_trace_id_by_request_id.return_value = 't'
    client.get_trace_json.return_value = records
    processor = TraceProcessor(client, cast(Any, object()))
    with patch('syllo_eval.evaluation.trace_processor.TransactionalUnitOfWork', return_value=uow):
      self.assertEqual(await processor.process_trace('request'), normalized)
      client.get_trace_json.return_value = [record('root', output='changed')]
      with self.assertRaises(ValueError):
        await processor.process_trace('request')
    uow.traces.create.assert_not_awaited()
    uow.spans.bulk_create.assert_not_awaited()
