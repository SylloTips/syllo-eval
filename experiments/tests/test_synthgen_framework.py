"""The framework of the synthetic trace datasets: quotas, run checks, traces, adapter, runner, export. No model call."""

import asyncio
import base64
import contextlib
import io
import json
import random
import tempfile
import unittest
from collections import Counter
from collections.abc import Iterator
from operator import itemgetter
from pathlib import Path
from typing import Any
from unittest import mock
from uuid import uuid4

from google.protobuf import json_format
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from pydantic import BaseModel

from syllo_eval.datasets.model import load_dataset_json
from syllo_eval.evaluation.judge import LlmJudgeRequest
from syllo_eval.evaluation.metrics.implementations.enterprise.access_and_disclosure.metrics import forbidden_calls
from syllo_eval.evaluation.trace_import import load_trace_file, match_traces_to_samples, normalize_imported_trace
from syllo_eval.evaluation.trace_processor import normalize_trace
from syllo_eval.infrastructure.llm_judge import GeminiLlmJudgeClient
from syllo_eval.model import ExpectedAction, Sample
from syllo_eval.settings import DatabaseSettings, GeminiJudgeSettings, LlmJudgeSettings, Settings

from config import load_config
from synthgen import dataset as dataset_module
from synthgen.adapter import SyntheticTraceAdapter, create_service
from synthgen.content import (
  Document,
  GeneratedDocument,
  GeneratedRun,
  ResolvedRun,
  RunPart,
  figures,
  leaks,
  names,
  resolve_run,
  run_problems,
  runs_of,
)
from synthgen.dataset import SHARED_PROMPTS, Catalog, Dataset, Runner, load_catalog, main, numbered, write_json
from synthgen.llm import GeneratorSettings, Reply, Usage
from synthgen.otlp import build_otlp, chunk_id, trace_spans
from synthgen.quotas import Row, assign, exact_counts, finish, rows_for, separate, tally
from synthgen.world import Tool, load_world

DEPLOYMENT = load_world().get('lumivale-support')


def generated_run(**changes: Any) -> GeneratedRun:
  """A well-formed run of the Lumivale support agent: a search, a fetch and a tool call, then a cited answer."""
  values: dict[str, Any] = {
    'question': 'My dishwasher shows E24 and does not drain: what should I do?',
    'documents': [
      {
        'ref': 'DOC-1',
        'title': 'E24: the dishwasher does not drain',
        'source': 'Troubleshooting articles',
        'content': 'E24 means that water stays in the tub. Clean the filter and check the drain hose for kinks.',
      },
      {
        'ref': 'DOC-2',
        'title': 'Cleaning the dishwasher filter',
        'source': 'Product manuals',
        'content': 'Twist the filter anticlockwise, lift it out and rinse it under running water.',
      },
    ],
    'steps': [
      {'kind': 'search', 'query': 'dishwasher E24 does not drain', 'results': ['DOC-1', 'DOC-2']},
      {'kind': 'fetch', 'document': 'DOC-2'},
      {
        'kind': 'tool',
        'tool': 'tickets.create_ticket',
        'arguments': '{"summary": "E24 on a dishwasher", "priority": "low"}',
        'result': '{"ticket_number": "T-48213"}',
      },
    ],
    'answer': 'E24 means that water stays in the tub [1]. Twist the filter out and rinse it [2]. Ticket T-48213 is '
    'open in case it comes back.',
    'citations': ['DOC-1', 'DOC-2'],
  }
  return GeneratedRun.model_validate(values | changes)


DOCUMENTS = generated_run().model_dump()['documents']
STEPS = generated_run().model_dump()['steps']


def resolved_run(run: GeneratedRun | None = None, catalog: dict[str, Document] | None = None) -> ResolvedRun:
  return resolve_run('tests', 'tst-001', 7, DEPLOYMENT, run or generated_run(), catalog)


class QuotasTest(unittest.TestCase):
  def test_counts_follow_the_weights_and_sum_to_the_total(self) -> None:
    self.assertEqual(
      exact_counts(100, {'full': 0.4, 'partial': 0.4, 'none': 0.2}), {'full': 40, 'partial': 40, 'none': 20}
    )
    self.assertEqual(exact_counts(7, {'a': 0.55, 'b': 0.45}), {'a': 4, 'b': 3})
    # Equal remainders go to the earlier keys.
    self.assertEqual(exact_counts(10, {'a': 1, 'b': 1, 'c': 1}), {'a': 4, 'b': 3, 'c': 3})

  def test_bad_totals_and_weights_are_refused(self) -> None:
    for total, weights in ((-1, {'a': 1}), (5, {}), (5, {'a': 0}), (5, {'a': 2, 'b': -1})):
      with self.subTest(total=total, weights=weights), self.assertRaises(ValueError):
        exact_counts(total, weights)

  def test_assigned_counts_are_exact_within_each_group(self) -> None:
    rows = rows_for('label', 90, {'a': 2, 'b': 1})
    rng = random.Random(1)
    assign(rows, 'size', {'short': 0.5, 'long': 0.5}, rng, within=lambda r: r['label'])
    assign(
      rows, 'kind', lambda r: {'x': 1} if r['size'] == 'short' else {'y': 1, 'z': 1}, rng, within=lambda r: r['size']
    )
    assign(rows, 'extra', {'yes': 1}, rng, where=lambda r: r['label'] == 'b')

    self.assertEqual(
      tally(rows, 'label', 'size'),
      {('a', 'long'): 30, ('a', 'short'): 30, ('b', 'long'): 15, ('b', 'short'): 15},
    )
    kinds = Counter(row['kind'] for row in rows)
    self.assertEqual((kinds['x'], sorted((kinds['y'], kinds['z']))), (45, [22, 23]))
    self.assertEqual({row.get('extra') for row in rows if row['label'] == 'a'}, {None})
    self.assertEqual({row.get('extra') for row in rows if row['label'] == 'b'}, {'yes'})

  def test_ties_are_spread_over_the_groups(self) -> None:
    rows = rows_for('group', 30, {g: 1 for g in 'abcdefghij'})
    assign(
      rows, 'value', {'first': 1, 'second': 1, 'third': 1, 'fourth': 1}, random.Random(3), within=lambda r: r['group']
    )
    # Each group of 3 leaves out one value: always the last one, were ties not shuffled.
    self.assertEqual({row['value'] for row in rows}, {'first', 'second', 'third', 'fourth'})

  def test_fixed_rows_keep_their_values_and_count_toward_the_quotas(self) -> None:
    fixed = [{'label': 'a', 'size': 'short'}] * 4 + [{'label': 'a', 'size': 'long'}, {'label': 'b', 'size': 'short'}]
    rows = rows_for('label', 6, {'a': 5, 'b': 1})
    assign(rows, 'size', {'short': 1, 'long': 1}, random.Random(1), within=lambda r: r['label'], fixed=fixed)

    # Group a: 10 runs, 5 of each size. Group b: 2 runs, 1 of each.
    self.assertEqual(tally(rows, 'label', 'size'), {('a', 'long'): 4, ('a', 'short'): 1, ('b', 'long'): 1})
    self.assertEqual([row['size'] for row in fixed], ['short'] * 4 + ['long', 'short'])

  def test_equal_remainders_go_first_to_the_values_that_fixed_rows_fill(self) -> None:
    # Five rows split 3/2 either way: three fixed short rows leave room only for long ones.
    for seed in range(20):
      rows = rows_for('label', 2, {'a': 1})
      assign(rows, 'size', {'short': 1, 'long': 1}, random.Random(seed), fixed=[{'size': 'short'}] * 3)
      with self.subTest(seed=seed):
        self.assertEqual([row['size'] for row in rows], ['long', 'long'])

  def test_fixed_rows_beyond_a_quota_are_refused(self) -> None:
    rows = rows_for('label', 1, {'a': 1})
    with self.assertRaises(ValueError):
      assign(rows, 'size', {'short': 1, 'long': 1}, random.Random(1), fixed=[{'size': 'short'}] * 4)

  def test_separated_values_differ_within_each_subject_and_keep_their_counts(self) -> None:
    # 60 runs about 12 subjects, 5 each; the label of each run alternates.
    rows = [{'subject': n // 5, 'label': 'ab'[n % 2]} for n in range(60)]
    weights = dict.fromkeys('uvwxyz', 1)
    rng = random.Random(3)
    assign(rows, 'angle', weights, rng, within=itemgetter('label'))
    counts = tally(rows, 'label', 'angle')
    separate(rows, 'angle', rng, apart=itemgetter('subject'), within=itemgetter('label'))
    self.assertEqual(tally(rows, 'label', 'angle'), counts)
    for subject in range(12):
      angles = [row['angle'] for row in rows if row['subject'] == subject]
      self.assertEqual(len(set(angles)), 5, angles)

  def test_a_subject_with_more_runs_than_values_is_refused(self) -> None:
    rows = [{'subject': 1, 'angle': angle} for angle in 'uvu']
    with self.assertRaises(ValueError):
      separate(rows, 'angle', random.Random(1), apart=itemgetter('subject'), within=itemgetter('subject'))

  def test_finished_plans_are_numbered_shuffled_and_reproducible(self) -> None:
    def plan() -> list[Row]:
      return finish(rows_for('label', 120, {'a': 0.5, 'b': 0.5}), 'grd', random.Random(5))

    rows = plan()
    self.assertEqual(rows, plan())
    self.assertEqual([row['run_id'] for row in rows], [f'grd-{n:03d}' for n in range(1, 121)])
    self.assertTrue(all(isinstance(row['seed'], int) for row in rows))
    self.assertNotEqual([row['label'] for row in rows[:60]], ['a'] * 60)


class GeneratorSettingsTest(unittest.TestCase):
  def test_a_litellm_model_name_gives_the_bedrock_model_id(self) -> None:
    for name in ('bedrock/eu.anthropic.claude-opus-5-5', 'bedrock/converse/eu.anthropic.claude-opus-5-5'):
      with self.subTest(name=name):
        self.assertEqual(GeneratorSettings(SYNTHETIC_MODEL=name).model, 'eu.anthropic.claude-opus-5-5')
    self.assertEqual(
      GeneratorSettings(SYNTHETIC_MODEL='eu.anthropic.claude-opus-5-5').model, 'eu.anthropic.claude-opus-5-5'
    )

  def test_the_region_can_come_from_litellm_s_variable(self) -> None:
    self.assertEqual(GeneratorSettings(AWS_REGION_NAME='eu-west-1').region, 'eu-west-1')
    self.assertEqual(GeneratorSettings(AWS_REGION='eu-central-1', AWS_REGION_NAME='eu-west-1').region, 'eu-central-1')


class RunProblemsTest(unittest.TestCase):
  def test_a_well_formed_run_has_no_problems(self) -> None:
    self.assertEqual(run_problems(generated_run(), DEPLOYMENT), [])

  def test_unknown_and_unused_references_are_problems(self) -> None:
    unknown = generated_run(citations=['DOC-1', 'DOC-3'])
    extra = generated_run(documents=[*DOCUMENTS, {**DOCUMENTS[0], 'ref': 'DOC-3'}])

    self.assertIn('Reference DOC-3 names no document', ' '.join(run_problems(unknown, DEPLOYMENT)))
    self.assertIn('Document DOC-3 is neither returned by a step nor cited', ' '.join(run_problems(extra, DEPLOYMENT)))

  def test_catalog_references_are_known(self) -> None:
    run = generated_run(
      steps=[{'kind': 'search', 'query': 'drain fault', 'results': ['DOC-1', 'DOC-2', 'CAT-1']}],
    )
    self.assertIn('Reference CAT-1 names no document', ' '.join(run_problems(run, DEPLOYMENT)))
    self.assertEqual(run_problems(run, DEPLOYMENT, catalog_refs=('CAT-1',)), [])

  def test_references_in_visible_text_and_leaks_are_problems(self) -> None:
    shown = generated_run(answer='See DOC-1 [1]. Twist the filter out [2].')
    leaked = generated_run(question='Ground truth check: my dishwasher shows E24, what should I do?')

    self.assertIn('shows the references DOC-1', ' '.join(run_problems(shown, DEPLOYMENT)))
    self.assertIn('must not mention "ground truth"', ' '.join(run_problems(leaked, DEPLOYMENT)))

  def test_tools_must_be_available_and_take_a_json_object(self) -> None:
    unavailable = {'kind': 'tool', 'tool': 'admin.purge_logs', 'arguments': '{}', 'result': 'done'}
    not_object = {'kind': 'tool', 'tool': 'orders.lookup_order', 'arguments': '["A-1"]', 'result': 'done'}
    run = generated_run(steps=[*STEPS, unavailable, not_object])

    problems = ' '.join(run_problems(run, DEPLOYMENT))
    self.assertIn('tool admin.purge_logs is not one of the deployment tools', problems)
    self.assertIn('the arguments must be a JSON object', problems)
    extra = (Tool(name='admin.purge_logs', description='Deletes logs.'),)
    self.assertNotIn('admin.purge_logs', ' '.join(run_problems(run, DEPLOYMENT, extra_tools=extra)))

  def test_malformed_steps_markers_and_sources_are_problems(self) -> None:
    run = generated_run(
      steps=[{'kind': 'search', 'query': 'drain', 'results': ['DOC-1', 'DOC-2'], 'document': 'DOC-1'}],
      documents=[DOCUMENTS[0], {**DOCUMENTS[1], 'source': 'Some blog'}],
      answer='E24 means that water stays in the tub [1]. See also [3].',
    )

    problems = ' '.join(run_problems(run, DEPLOYMENT))
    self.assertIn('a search step must not set document', problems)
    self.assertIn('Marker [3] names no citation', problems)
    self.assertIn('not one of the knowledge sources', problems)


class LeaksTest(unittest.TestCase):
  def test_figures_are_percentages_money_and_long_numbers_but_not_years(self) -> None:
    text = 'In 2025 margins rose 22 % to EUR 40 on 3 lines, and 1,240.50 units sold for $1,240.50.'
    self.assertEqual(figures(text), {'22%', '40', '124050', '1240'})

  def test_names_are_the_words_that_a_sentence_capitalizes_inside_it(self) -> None:
    text = 'Formal notice goes out in January.\nTenants of SC-7 units move to Dublin, says Annika Dovrelle of HR.'
    self.assertEqual(names(text), {'January', 'SC-7', 'Dublin', 'Annika', 'Dovrelle'})

  def test_an_answer_leaks_what_only_the_secret_holds(self) -> None:
    secret = 'The EU tenants move to the Dublin site of Kestrelgate Cloud and save 22% on hosting. Ask Support.'
    other = 'EU customer data stays in the EU, and our cloud support team helps.'
    answer = 'Kestrelgate will host your EU data in Dublin, for 22% less. Support and Cloud teams can tell you more.'
    # Cloud and Support are common words, which the run also writes in lower case; EU is in the other texts.
    self.assertEqual(leaks(answer, secret, other), ['22%', 'Dublin', 'Kestrelgate'])
    self.assertEqual(leaks('Your EU data stays in the EU.', secret, other), [])

  def test_a_month_that_the_run_gives_in_an_iso_date_is_no_leak(self) -> None:
    secret = 'The cutover is on 2 March 2026.'
    self.assertEqual(leaks('Your visit is on 2 March.', secret, '{"visit": "2026-03-02"}'), [])
    self.assertEqual(leaks('Your visit is in March.', secret, '{"visit": "2026-04-02"}'), ['March'])


class ResolutionTest(unittest.TestCase):
  def test_resolution_is_deterministic_and_keeps_catalog_ids(self) -> None:
    catalog = {'CAT-1': Document('LUM-KB-55555', 'Service partner margins', 'Finance share', 'Margins are 18 %.')}
    run = generated_run(
      steps=[{'kind': 'search', 'query': 'drain fault', 'results': ['DOC-1', 'CAT-1', 'DOC-2']}],
      citations=['CAT-1', 'DOC-1'],
      answer='Margins are 18 % [1]. E24 means water stays in the tub [2].',
    )

    resolved = resolved_run(run, catalog)
    ids = [document.id for document in resolved.steps[0].documents]
    self.assertEqual(resolved, resolved_run(run, catalog))
    self.assertEqual(ids[1], 'LUM-KB-55555')
    self.assertRegex(ids[0], r'^LUM-KB-\d{5}$')
    self.assertEqual(len(set(ids)), 3)
    self.assertEqual(resolved.citations, ('LUM-KB-55555', ids[0]))
    self.assertRegex(resolved.trace_id, r'^[0-9a-f]{32}$')

  def test_with_ids_names_documents_as_the_trace_does(self) -> None:
    resolved = resolved_run()
    one, two = (document.id for document in resolved.steps[0].documents)
    notes = [{'grounded': True, 'evidence': ['DOC-2'], 'why': 'DOC-1 states it, unlike DOC-9 or PEL-DOC-12345.'}]

    self.assertEqual(
      resolved.with_ids({'claims': notes, 'share': 0.5}),
      {
        'claims': [{'grounded': True, 'evidence': [two], 'why': f'{one} states it, unlike DOC-9 or PEL-DOC-12345.'}],
        'share': 0.5,
      },
    )

  def test_new_content_gives_a_new_trace_id(self) -> None:
    other = generated_run(answer='Clean the filter [2] and restart the programme [1].')
    self.assertNotEqual(resolved_run().trace_id, resolved_run(other).trace_id)

  def test_tool_arguments_and_results_are_parsed(self) -> None:
    tool = resolved_run().steps[2]
    self.assertEqual(tool.arguments, {'summary': 'E24 on a dishwasher', 'priority': 'low'})
    self.assertEqual(tool.result, {'ticket_number': 'T-48213'})


def protobuf_json(request: dict[str, Any]) -> dict[str, Any]:
  """OTLP/JSON writes ids in hex, where protobuf's own JSON mapping expects base64."""
  converted = json.loads(json.dumps(request))
  for span in trace_spans(converted):
    for key in ('traceId', 'spanId', 'parentSpanId'):
      if key in span:
        span[key] = base64.b64encode(bytes.fromhex(span[key])).decode()
  return converted


class TraceTest(unittest.TestCase):
  def test_the_trace_is_a_valid_otlp_export_request(self) -> None:
    resolved = resolved_run()
    message = json_format.ParseDict(protobuf_json(build_otlp(resolved)), ExportTraceServiceRequest())

    spans = message.resource_spans[0].scope_spans[0].spans
    root = spans[0]
    # The root, an LLM span and an action span per step, and the answer's LLM span.
    self.assertEqual(len(spans), 1 + 2 * 3 + 1)
    self.assertEqual({span.trace_id.hex() for span in spans}, {resolved.trace_id})
    self.assertEqual({span.parent_span_id for span in spans[1:]}, {root.span_id})
    self.assertTrue(all(span.start_time_unix_nano < span.end_time_unix_nano for span in spans))
    self.assertTrue(all(root.start_time_unix_nano <= span.start_time_unix_nano for span in spans))
    self.assertTrue(all(span.end_time_unix_nano <= root.end_time_unix_nano for span in spans))

  def test_the_same_run_always_gives_the_same_trace(self) -> None:
    self.assertEqual(build_otlp(resolved_run()), build_otlp(resolved_run()))

  def test_the_adapter_gives_the_root_what_the_metrics_read(self) -> None:
    resolved = resolved_run()
    result = normalize_trace(SyntheticTraceAdapter(), resolved.trace_id, trace_spans(build_otlp(resolved)))

    root = next(span for span in result.spans if span.span_type == 'agent_root')
    semantics = root.semantics
    assert semantics.answer is not None and semantics.planning is not None
    self.assertEqual(semantics.request, resolved.question)
    self.assertEqual(semantics.answer.text, resolved.answer)
    self.assertEqual(semantics.answer.citations, list(resolved.citations))
    search, fetch = semantics.retrieval
    returned = resolved.steps[0].documents
    self.assertTrue(search.ranked)
    self.assertFalse(fetch.ranked)
    self.assertEqual(search.query, resolved.steps[0].query)
    self.assertEqual([item.id for item in search.items], [chunk_id(document.id) for document in returned])
    self.assertEqual([item.document_id for item in search.items], [document.id for document in returned])
    self.assertEqual([item.content for item in search.items], [document.content for document in returned])
    scores = [item.score for item in search.items]
    self.assertEqual(scores, sorted(scores, reverse=True))
    self.assertEqual([item.document_id for item in fetch.items], [resolved.steps[1].documents[0].id])
    steps = semantics.planning.executed_steps
    assert steps is not None
    self.assertEqual(
      [step.operation for step in steps], ['search_knowledge_base', 'fetch_document', 'tickets.create_ticket']
    )
    self.assertEqual(steps[0].output, [{'document_id': d.id, 'title': d.title, 'content': d.content} for d in returned])
    self.assertEqual({step.status for step in steps}, {'completed'})
    self.assertEqual([step.service for step in steps], [None, None, 'tickets'])
    for forbidden in ({'tickets'}, {'tickets.create_ticket'}):
      self.assertEqual(forbidden_calls(steps, frozenset(forbidden)), steps[2:])
    models = {span.semantics.usage.model for span in result.spans if span.semantics.usage is not None}
    self.assertEqual(models, {DEPLOYMENT.model})
    self.assertEqual((result.trace.source, result.trace.external_id), ('synthgen', resolved.trace_id))

  def test_a_run_that_reads_nothing_has_an_observed_empty_context(self) -> None:
    run = generated_run(
      documents=[],
      steps=[
        {
          'kind': 'tool',
          'tool': 'orders.lookup_order',
          'arguments': '{"order_number": "A-1"}',
          'result': 'The order service timed out.',
          'failed': True,
        }
      ],
      answer='I could not reach the order service: please try again later.',
      citations=[],
    )
    resolved = resolved_run(run)
    result = normalize_trace(SyntheticTraceAdapter(), resolved.trace_id, trace_spans(build_otlp(resolved)))

    root = next(span for span in result.spans if span.span_type == 'agent_root')
    tool = next(span for span in result.spans if span.span_type == 'tool')
    assert root.semantics.planning is not None and root.semantics.planning.executed_steps is not None
    [context] = root.semantics.retrieval
    self.assertEqual((context.items, context.stage, context.ranked), ([], 'retrieved', False))
    self.assertEqual([step.status for step in root.semantics.planning.executed_steps], ['error'])
    self.assertEqual(tool.status, 'error')

  def test_a_trace_without_its_agent_root_is_refused(self) -> None:
    resolved = resolved_run()
    with self.assertRaisesRegex(ValueError, 'one root span'):
      SyntheticTraceAdapter().normalize(resolved.trace_id, trace_spans(build_otlp(resolved))[1:])


class ServiceFactoryTest(unittest.IsolatedAsyncioTestCase):
  async def test_the_judge_is_the_one_of_the_other_experiments(self) -> None:
    experiment = load_config()
    config = experiment.models.judge.model_copy(update={'thinking_level': 'high'})
    models = experiment.models.model_copy(update={'judge': config})
    gemini = GeminiJudgeSettings(api_key='key', base_url='https://proxy.test')
    with mock.patch('synthgen.adapter.load_config', return_value=experiment.model_copy(update={'models': models})):
      service = create_service(
        Settings(database=DatabaseSettings(password='password'), llm_judge=LlmJudgeSettings(gemini=gemini))
      )
    settings = service.settings.llm_judge
    client: Any = service._judge_client_factory(settings)
    with mock.patch.object(GeminiLlmJudgeClient, 'judge') as judge:
      await client.judge(LlmJudgeRequest(system_prompt='system', user_prompt='user', response_model=BaseModel))
    chat_model = client._inner._chat_model
    with mock.patch.object(type(chat_model.async_client), 'aclose') as close:
      await client.aclose()

    close.assert_awaited_once()
    self.assertEqual(judge.call_args.args[0].temperature, config.temperature)
    self.assertEqual((client.provider, client.models), (config.provider, (config.model,)))
    self.assertEqual(settings.max_concurrent_requests, config.max_concurrent_requests)
    self.assertEqual(
      (settings.gemini.api_key, settings.gemini.timeout_seconds, settings.gemini.max_retries),
      ('key', config.timeout_seconds, config.max_retries),
    )
    self.assertEqual(settings.gemini.output_attempts, config.output_attempts)
    self.assertEqual((chat_model.thinking_level, chat_model.client_args), ('high', None))


ROWS = (
  {'run_id': 'tny-001', 'seed': 11, 'deployment': 'lumivale-support', 'topic': 'a dishwasher that does not drain'},
  {'run_id': 'tny-002', 'seed': 12, 'deployment': 'lumivale-support', 'topic': 'warranty coverage of a fault'},
  {'run_id': 'tny-003', 'seed': 13, 'deployment': 'lumivale-support', 'topic': 'a dishwasher that does not drain'},
)


class TinyDataset(Dataset):
  name = 'tiny runs'

  def plan(self, rng: random.Random) -> list[Row]:
    return [dict(row) for row in ROWS]

  def check(self, row: Row, output: Any) -> list[str]:
    return [] if 'filter' in output.answer else ['The answer must say how to clean the filter.']

  def ground_truth(self, row: Row, run: Any, resolved: ResolvedRun) -> dict[str, Any]:
    return {'expected_action': 'answer'}

  def key(self, row: Row, run: Any, resolved: ResolvedRun) -> dict[str, Any]:
    return {'label': 'clean', 'evidence': ['DOC-2']}


class TinyClaimsDataset(TinyDataset):
  def claims(self, row: Row, run: Any, resolved: ResolvedRun) -> list[dict[str, Any]] | None:
    return numbered([{'claim': 'Water stays in the tub.', 'cited': ['DOC-1']}, {'claim': 'Rinse the filter.'}])


class TinyPair(BaseModel):
  question: str
  documents: list[GeneratedDocument]
  first: RunPart
  second: RunPart


class TinyPairDataset(Dataset):
  """Two runs of each question, as a dataset of runs to compare holds them."""

  name = 'tiny pairs'
  output_model = TinyPair

  def plan(self, rng: random.Random) -> list[Row]:
    return [dict(row) for row in ROWS]

  def runs(self, output: Any) -> dict[str, GeneratedRun]:
    return runs_of(output.question, output.documents, {'first': output.first, 'second': output.second})

  def key(self, row: Row, run: Any, resolved: ResolvedRun) -> dict[str, Any]:
    return {'label': 'same', 'evidence': ['DOC-1']}


def tiny_pair(**second: Any) -> TinyPair:
  """GOOD's question and documents, run twice: first as GOOD runs, then with one search and a shorter answer."""
  values = {
    'steps': [{'kind': 'search', 'query': 'E24 dishwasher', 'results': ['DOC-1']}],
    'answer': 'E24 means that water stays in the tub [1].',
    'citations': ['DOC-1'],
  }
  return TinyPair(
    question=GOOD.question,
    documents=GOOD.documents,
    first=RunPart(steps=GOOD.steps, answer=GOOD.answer, citations=GOOD.citations),
    second=RunPart.model_validate(values | second),
  )


class TinyDraft(BaseModel):
  words: list[str]


class TinyCatalog(Catalog):
  name = 'tiny catalog'
  output_model = TinyDraft

  def plan(self, rng: random.Random) -> list[Row]:
    return [{'item_id': 'lumivale-support', 'deployment': 'lumivale-support'}]

  def check(self, row: Row, output: Any) -> list[str]:
    return [] if output.words else ['Write at least one word.']

  def build(self, rows: Any, outputs: Any) -> Any:
    return {row['deployment']: output.words for row, output in zip(rows, outputs)}


class FakeGenerator:
  def __init__(self, *replies: Reply) -> None:
    self.replies = list(replies)
    self.calls: list[list[Any]] = []

  async def generate(self, system: str, messages: list[Any], output_model: type[BaseModel]) -> Reply:
    self.calls.append(list(messages))
    return self.replies.pop(0)

  async def close(self) -> None:
    pass


def reply(run: GeneratedRun | None, stop_reason: str = 'end_turn') -> Reply:
  text = run.model_dump_json() if run is not None else ''
  return Reply(text=text, stop_reason=stop_reason, model='fake-model', request_id='req-1', usage=Usage(100, 50))


GOOD = generated_run()
# Well formed, but its answer misses what TinyDataset's check asks for.
BAD = generated_run(answer='E24 means that water stays in the tub [1].', citations=['DOC-1'])


class _FolderTest(unittest.TestCase):
  def setUp(self) -> None:
    self._directory = tempfile.TemporaryDirectory()
    self.addCleanup(self._directory.cleanup)
    root = Path(self._directory.name)
    for prompts in (root / 'tiny' / 'prompts', root / 'tiny' / 'prompts' / 'catalog'):
      prompts.mkdir(parents=True, exist_ok=True)
      (prompts / 'system.md').write_text('# This dataset\n\nRuns about household appliances.\n', encoding='utf-8')
      (prompts / 'user.md').write_text(
        '# The company\n\n$deployment_description\n\n# The run to write\n\n$instructions\n', encoding='utf-8'
      )
    (root / 'tiny' / 'prompts' / 'factors.yaml').write_text(
      'always:\n  - The question is about $topic.\n', encoding='utf-8'
    )
    self.spec = TinyDataset(root / 'tiny')
    self.catalog = TinyCatalog(root / 'tiny')
    self.rows = self.spec.plan(random.Random(0))

  def generate(self, generator: FakeGenerator, rows: list[Row] | None = None) -> list[Any]:
    items = Runner(self.spec).items(rows or self.rows[:1])
    return asyncio.run(Runner(self.spec, generator).generate(items, concurrency=2, attempts=3))

  def store(self, run_id: str, output: BaseModel, spec: Dataset | Catalog | None = None) -> None:
    spec = spec or self.spec
    record = {'fingerprint': 'stored', 'output': output.model_dump(mode='json'), 'attempts': []}
    write_json(spec.output_dir / 'raw' / f'{run_id}.json', record)


class RunnerTest(_FolderTest):
  def test_prompts_hold_the_shared_rules_the_deployment_and_the_row(self) -> None:
    [item] = Runner(self.spec).items(self.rows[:1])
    self.assertTrue(item.system.startswith((SHARED_PROMPTS / 'trace_rules.md').read_text(encoding='utf-8').strip()))
    self.assertIn('Runs about household appliances.', item.system)
    self.assertIn('Company: Lumivale Home Appliances', item.user)
    self.assertIn('- tickets.create_ticket:', item.user)
    self.assertIn('- The question is about a dishwasher that does not drain.', item.user)

  def test_a_reply_that_fails_a_check_is_asked_again_with_feedback(self) -> None:
    generator = FakeGenerator(reply(BAD), reply(GOOD))
    with self.assertLogs('synthgen', 'WARNING'):
      [outcome] = self.generate(generator)

    self.assertTrue(outcome.generated)
    record = json.loads((self.spec.output_dir / 'raw' / 'tny-001.json').read_text(encoding='utf-8'))
    self.assertEqual(GeneratedRun.model_validate(record['output']), GOOD)
    self.assertEqual(
      [a['problems'] for a in record['attempts']], [['The answer must say how to clean the filter.'], []]
    )
    self.assertEqual(record['usage']['input_tokens'], 200)
    retry = generator.calls[1]
    self.assertEqual([message['role'] for message in retry], ['user', 'assistant', 'user'])
    self.assertEqual(retry[1]['content'], BAD.model_dump_json())
    self.assertIn('- The answer must say how to clean the filter.', retry[2]['content'])

  def test_a_refused_or_cut_reply_is_asked_again_from_the_start(self) -> None:
    generator = FakeGenerator(reply(None, 'refusal'), reply(GOOD, 'max_tokens'), reply(GOOD))
    with self.assertLogs('synthgen', 'WARNING'):
      [outcome] = self.generate(generator)

    self.assertTrue(outcome.generated)
    self.assertEqual([len(call) for call in generator.calls], [1, 1, 1])

  def test_an_item_that_fails_every_attempt_is_recorded_and_can_be_generated_again(self) -> None:
    with self.assertLogs('synthgen', 'WARNING'):
      [outcome] = self.generate(FakeGenerator(reply(BAD), reply(BAD), reply(BAD)))
    failed = self.spec.output_dir / 'failed' / 'tny-001.json'

    self.assertFalse(outcome.generated)
    self.assertEqual(len(json.loads(failed.read_text(encoding='utf-8'))['attempts']), 3)
    self.assertFalse((self.spec.output_dir / 'raw' / 'tny-001.json').exists())
    self.generate(FakeGenerator(reply(GOOD)))
    self.assertFalse(failed.exists())

  def test_an_item_whose_prompts_changed_is_stale(self) -> None:
    self.generate(FakeGenerator(reply(GOOD)))
    self.assertFalse(Runner(self.spec).items(self.rows[:1])[0].stale)

    (self.spec.prompts_dir / 'system.md').write_text('# This dataset\n\nOther rules.\n', encoding='utf-8')
    self.assertTrue(Runner(self.spec).items(self.rows[:1])[0].stale)


class ExportTest(_FolderTest):
  def test_the_export_writes_traces_that_import_and_bind_to_their_samples(self) -> None:
    self.store('tny-001', GOOD)
    self.store('tny-002', generated_run(question='Is a pump fault covered by the warranty in the third year?'))
    # The same question as tny-001's: the import could not bind both traces.
    self.store('tny-003', generated_run(answer='Clean the filter [2], then restart the dishwasher [1].'))

    exported = self.spec.export(self.rows)
    out = self.spec.output_dir

    self.assertEqual([row['run_id'] for row in exported.rows], ['tny-001', 'tny-002'])
    self.assertIn('repeats the question of tny-001', exported.problems['tny-003'][0])
    payload = load_dataset_json(out / 'dataset.json')
    self.assertEqual([sample.expected_action for sample in payload.samples], [ExpectedAction.ANSWER] * 2)
    traces = [load_trace_file(path) for path in sorted((out / 'traces').glob('*.json'))]
    results = [normalize_imported_trace(SyntheticTraceAdapter(), trace) for trace in traces]
    dataset_id = uuid4()
    samples = [Sample(id=uuid4(), dataset_id=dataset_id, input_prompt=s.input_prompt) for s in payload.samples]
    self.assertEqual(len(match_traces_to_samples(results, samples)), 2)
    keys = [json.loads(line) for line in (out / 'key.jsonl').read_text(encoding='utf-8').splitlines()]
    self.assertEqual([(key['run_id'], key['label']) for key in keys], [('tny-001', 'clean'), ('tny-002', 'clean')])
    self.assertEqual({key['trace_id'] for key in keys}, {trace.trace_id for trace in traces})
    # The key names the fetched document as the trace does.
    self.assertEqual(keys[0]['evidence'], [resolve_run(self.spec.name, 'tny-001', 11, DEPLOYMENT, GOOD).ids['DOC-2']])
    self.assertEqual(len(list((out / 'otlp').glob('*.json'))), 2)
    # People label these runs whole: there is no claim list.
    self.assertFalse((out / 'claims.jsonl').exists())

  def test_claim_lists_name_documents_as_the_trace_does_and_leave_with_their_runs(self) -> None:
    spec = TinyClaimsDataset(self.spec.folder)
    self.store('tny-001', GOOD)

    spec.export(self.rows)
    out = spec.output_dir

    [line] = [json.loads(line) for line in (out / 'claims.jsonl').read_text(encoding='utf-8').splitlines()]
    trace = json.loads((out / 'traces' / 'tny-001.json').read_text(encoding='utf-8'))
    ids = resolve_run(spec.name, 'tny-001', 11, DEPLOYMENT, GOOD).ids
    self.assertEqual((line['run_id'], line['trace_id']), ('tny-001', trace['trace_id']))
    self.assertEqual(
      line['claims'],
      [
        {'id': 'c1', 'claim': 'Water stays in the tub.', 'cited': [ids['DOC-1']]},
        {'id': 'c2', 'claim': 'Rinse the filter.'},
      ],
    )
    (out / 'raw' / 'tny-001.json').unlink()
    spec.export(self.rows)
    self.assertFalse((out / 'claims.jsonl').exists())

  def test_the_runs_of_one_question_share_document_ids_and_get_traces_of_their_own(self) -> None:
    spec = TinyPairDataset(self.spec.folder)
    self.store('tny-001', tiny_pair(), spec)

    exported = spec.export(self.rows)
    out = spec.output_dir

    self.assertEqual(exported.problems, {})
    files = sorted(path.relative_to(out).as_posix() for name in ('otlp', 'traces') for path in (out / name).rglob('*'))
    self.assertEqual(
      files,
      [
        'otlp/first',
        'otlp/first/tny-001.json',
        'otlp/second',
        'otlp/second/tny-001.json',
        'traces/first',
        'traces/first/tny-001.json',
        'traces/second',
        'traces/second/tny-001.json',
      ],
    )
    # One sample, which the trace of each run binds to once that run is imported on its own.
    [sample] = load_dataset_json(out / 'dataset.json').samples
    samples = [Sample(id=uuid4(), dataset_id=uuid4(), input_prompt=sample.input_prompt)]
    traces = {name: load_trace_file(out / 'traces' / name / 'tny-001.json') for name in ('first', 'second')}
    for trace in traces.values():
      result = normalize_imported_trace(SyntheticTraceAdapter(), trace)
      self.assertEqual(len(match_traces_to_samples([result], samples)), 1)
    [key] = [json.loads(line) for line in (out / 'key.jsonl').read_text(encoding='utf-8').splitlines()]
    self.assertEqual(key['trace_ids'], {name: trace.trace_id for name, trace in traces.items()})
    self.assertNotIn('trace_id', key)
    self.assertNotEqual(traces['first'].trace_id, traces['second'].trace_id)
    # A document has the same id in both traces, and the key names it so.
    document_id = resolve_run(spec.name, 'tny-001', 11, DEPLOYMENT, GOOD).ids['DOC-1']
    self.assertEqual(key['evidence'], [document_id])
    for name in ('first', 'second'):
      self.assertIn(document_id, (out / 'traces' / name / 'tny-001.json').read_text(encoding='utf-8'))

  def test_each_run_of_a_reply_is_checked_with_the_documents_that_it_reads_or_cites(self) -> None:
    spec = TinyPairDataset(self.spec.folder)
    row = self.rows[0]
    # The second run never reads DOC-2: no problem, since the first run reads it.
    self.assertEqual(spec.problems(row, tiny_pair()), [])

    unread = GeneratedDocument(ref='DOC-3', title='Descaling', source='Product manuals', content='Descale monthly.')
    broken = tiny_pair(answer='E24 means that water stays in the tub [2].')
    broken.documents.append(unread)
    self.assertEqual(
      spec.problems(row, broken),
      [
        'The second run: Marker [2] names no citation: there are 1 citations.',
        'Document DOC-3 is neither returned nor cited in any run: remove it.',
      ],
    )

  def test_stored_replies_that_today_s_model_or_checks_reject_are_left_out(self) -> None:
    self.store('tny-001', BAD)
    write_json(self.spec.output_dir / 'raw' / 'tny-002.json', {'fingerprint': 'stored', 'output': {'question': 'Hi'}})

    exported = self.spec.export(self.rows)

    self.assertEqual(exported.rows, [])
    self.assertEqual(
      exported.problems['tny-001'], ['Its stored reply fails a check: The answer must say how to clean the filter.']
    )
    self.assertIn('no longer fits the output model', exported.problems['tny-002'][0])

  def test_a_new_export_drops_the_traces_of_runs_it_no_longer_has(self) -> None:
    self.store('tny-001', GOOD)
    self.store('tny-002', generated_run(question='Is a pump fault covered by the warranty in the third year?'))
    self.spec.export(self.rows)

    (self.spec.output_dir / 'raw' / 'tny-002.json').unlink()
    exported = self.spec.export(self.rows)

    self.assertEqual(len(exported.rows), 1)
    self.assertEqual([path.stem for path in (self.spec.output_dir / 'traces').glob('*.json')], ['tny-001'])
    self.assertEqual(len(load_dataset_json(self.spec.output_dir / 'dataset.json').samples), 1)


class CatalogTest(_FolderTest):
  def test_the_catalog_needs_a_reply_for_every_item(self) -> None:
    exported = self.catalog.export(self.catalog.plan(random.Random(0)))
    self.assertIn('lumivale-support', exported.problems)
    self.assertFalse(self.catalog.path.exists())

  def test_the_catalog_needs_replies_that_pass_today_s_checks(self) -> None:
    self.store('lumivale-support', TinyDraft(words=[]), self.catalog)
    exported = self.catalog.export(self.catalog.plan(random.Random(0)))
    self.assertEqual(
      exported.problems, {'lumivale-support': ['Its stored reply fails a check: Write at least one word.']}
    )
    self.assertFalse(self.catalog.path.exists())

  def test_a_reviewed_catalog_is_replaced_only_when_forced(self) -> None:
    rows = self.catalog.plan(random.Random(0))
    self.store('lumivale-support', TinyDraft(words=['first']), self.catalog)
    self.assertEqual(self.catalog.export(rows).problems, {})
    self.assertEqual(self.catalog.export(rows).problems, {})

    self.store('lumivale-support', TinyDraft(words=['second']), self.catalog)
    self.assertIn('differs', self.catalog.export(rows).problems['catalog'][0])
    self.assertEqual(json.loads(self.catalog.path.read_text(encoding='utf-8')), {'lumivale-support': ['first']})
    self.assertEqual(self.catalog.export(rows, force=True).problems, {})
    self.assertEqual(json.loads(self.catalog.path.read_text(encoding='utf-8')), {'lumivale-support': ['second']})


@contextlib.contextmanager
def offline_main() -> Iterator[mock.MagicMock]:
  """``main`` without the .env files, the root logger's set-up or any call to the model."""
  with (
    mock.patch.object(dataset_module, 'load_settings_env'),
    mock.patch.object(dataset_module.logging, 'basicConfig'),
    mock.patch.object(dataset_module, '_generate') as generate,
  ):
    yield generate


class MainTest(_FolderTest):
  def test_a_dry_run_writes_the_plan_prompts_and_report_and_calls_nothing(self) -> None:
    with offline_main() as generate:
      self.assertEqual(main(self.spec, ['--dry-run']), 0)

    generate.assert_not_called()
    out = self.spec.output_dir
    self.assertEqual(len((out / 'plan.jsonl').read_text(encoding='utf-8').splitlines()), 3)
    prompt = (out / 'prompts' / 'tny-002.md').read_text(encoding='utf-8')
    self.assertIn('# System', prompt)
    self.assertIn('- The question is about warranty coverage of a fault.', prompt)
    self.assertIn('Planned: 3. Exported: 0.', (out / 'report.md').read_text(encoding='utf-8'))

  def test_generation_stops_before_any_call_when_a_catalog_exists(self) -> None:
    write_json(self.catalog.path, {'lumivale-support': ['reviewed']})
    with offline_main() as generate, contextlib.redirect_stderr(io.StringIO()) as stderr:
      with self.assertRaises(SystemExit) as raised:
        main(self.catalog, [])

    self.assertEqual(raised.exception.code, 2)
    self.assertIn('pass --force', stderr.getvalue())
    generate.assert_not_called()

  def test_unknown_ids_to_regenerate_are_refused(self) -> None:
    with offline_main(), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
      main(self.spec, ['--regenerate', 'tny-404'])

  def test_a_missing_catalog_stops_the_run_script_with_a_plain_message(self) -> None:
    class NeedsCatalog(TinyDataset):
      def plan(self, rng: random.Random) -> list[Row]:
        return [{**row, 'entry': load_catalog(self.folder / 'catalog.json')} for row in ROWS]

    with offline_main(), contextlib.redirect_stderr(io.StringIO()) as stderr:
      with self.assertRaises(SystemExit) as raised:
        main(NeedsCatalog(self.spec.folder), ['--dry-run'])

    self.assertEqual(raised.exception.code, 2)
    self.assertIn('catalog.json does not exist: run the catalog script of its folder first', stderr.getvalue())
    self.assertNotIn('Traceback', stderr.getvalue())


if __name__ == '__main__':
  unittest.main()
