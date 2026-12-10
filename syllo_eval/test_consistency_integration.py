"""Database test of a consistency evaluation: import runs of one agent version, compare their answers, report."""

import unittest
from typing import Any
from uuid import UUID, uuid4

from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.trace_adapter import PhoenixTraceAdapter, TraceProcessingResult
from syllo_eval.evaluation.trace_import import ImportedTrace
from syllo_eval.infrastructure import UnitOfWork
from syllo_eval.model import (
  Dataset,
  EvaluationRun,
  EvaluationSampleStatus,
  EvaluationStatus,
  MetricComputationStatus,
  Sample,
)
from syllo_eval.service import EvaluationService, RepeatNotAllowedError, RunSelectionError
from syllo_eval.settings import LlmJudgeSettings, Settings
from syllo_eval.testing_database import setup_test_database
from syllo_eval.trace_semantics import Answer

_TOO_FEW_TRACES = 'Fewer than two runs have a stored trace for this sample.'


class _AnswerAdapter:
  """Read the request and the answer of the root span from its input and output, as a downstream adapter would."""

  def normalize(self, trace_id: str, records: list[dict[str, Any]]) -> TraceProcessingResult:
    result = PhoenixTraceAdapter().normalize(trace_id, records)
    for span in result.spans:
      if span.span_type == 'agent_root':
        span.semantics.request = str(span.input_data)
        span.semantics.answer = Answer(text=str(span.output_data))
    return result


class _SameTextJudge:
  """Judge two answers equivalent when their text is the same."""

  def __init__(self) -> None:
    self.user_prompts: list[str] = []

  async def judge(self, request: LlmJudgeRequest[Any]) -> LlmJudgeResponse[Any]:
    self.user_prompts.append(request.user_prompt)
    first, second = request.user_prompt.split('Answer A:\n', 1)[1].split('\n\nAnswer B:\n', 1)
    equivalent = first.strip() == second.strip()
    return LlmJudgeResponse(
      provider='test',
      model='same-text',
      output=request.response_model(score=1.0 if equivalent else 0.0, reasoning='Compared the answer texts.'),
      usage={'input_tokens': 10, 'output_tokens': 2},
    )

  async def aclose(self) -> None:
    pass


class ConsistencyEvaluationDatabaseTest(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self) -> None:
    try:
      self.db_manager = await setup_test_database()
    except RuntimeError as error:
      self.skipTest(str(error))

    suffix = uuid4().hex[:10]
    self.suffix = suffix
    self.agent_name = f'consistency_agent_{suffix}'
    self.trace_ids: list[str] = []
    self.agent_ids: set[UUID] = set()
    async with UnitOfWork(self.db_manager) as uow:
      self.metrics_before = {metric.name for metric in await uow.metrics.list_all()}
      self.span_types_before = {span_type.name for span_type in await uow.span_types.list_all()}
      self.dataset = await uow.datasets.create(Dataset(id=uuid4(), name=f'consistency_dataset_{suffix}'))
      self.samples = [
        await uow.samples.create(
          Sample(id=uuid4(), dataset_id=self.dataset.id, input_prompt=f'Question {index} of {suffix}?')
        )
        for index in range(4)
      ]
    self.judge = _SameTextJudge()
    self.service = EvaluationService(
      settings=Settings(llm_judge=LlmJudgeSettings(provider='openai')),
      db_manager=self.db_manager,
      trace_adapters_by_name={'answers': _AnswerAdapter()},
      judge_client_factory=lambda _: self.judge,
    )

  async def asyncTearDown(self) -> None:
    if not hasattr(self, 'db_manager'):
      return

    async with UnitOfWork(self.db_manager) as uow:
      # Deleting the dataset deletes its samples and runs, and with them run samples and metric computations.
      await uow.datasets.delete(self.dataset.id)
      for agent_id in self.agent_ids:
        await uow.agents.delete(agent_id)
      for trace_id in self.trace_ids:
        await uow.traces.delete(trace_id)
      for metric in {metric.name for metric in await uow.metrics.list_all()} - self.metrics_before:
        await uow.metrics.delete(metric)
      for span_type in {span_type.name for span_type in await uow.span_types.list_all()} - self.span_types_before:
        await uow.span_types.delete(span_type)
    await self.db_manager.close_async()

  async def _import_run(self, run_index: int, answers: dict[int, str]) -> EvaluationRun:
    traces = []
    for sample_index, answer in answers.items():
      trace_id = f'consistency_{self.suffix}_run{run_index}_sample{sample_index}'
      self.trace_ids.append(trace_id)
      day = f'2026-01-0{run_index + 1}'
      traces.append(
        ImportedTrace(
          trace_id=trace_id,
          spans=[
            {
              'name': 'agent',
              'span_kind': 'chain',
              'parent_id': None,
              'start_time': f'{day}T00:00:0{sample_index}+00:00',
              'end_time': f'{day}T00:00:0{sample_index + 1}+00:00',
              'context.span_id': f'{trace_id}_root',
              'attributes.input.value': self.samples[sample_index].input_prompt,
              'attributes.output.value': answer,
            }
          ],
        )
      )
    started = await self.service.import_evaluation(
      agent_name=self.agent_name,
      agent_version_tag='v1',
      dataset_id=self.dataset.id,
      traces=traces,
      trace_adapter_name='answers',
      selected_metric_names=['end_to_end_latency_seconds'],
    )
    run = await started.execute()
    self.agent_ids.add(run.agent_id)
    self.assertEqual(run.status, EvaluationStatus.COMPLETED)
    return run

  async def test_consistency_evaluation_compares_the_stored_answers_of_several_runs(self) -> None:
    # Every run gives the same answer to sample 0; one run differs on sample 1; the two runs that answer sample 2
    # differ; only the first run answers sample 3.
    runs = [
      await self._import_run(0, {0: 'Fifteen days a year.', 1: 'Ask the HR desk.', 2: 'Yes, remotely.', 3: 'No.'}),
      await self._import_run(1, {0: 'Fifteen days a year.', 1: 'Ask the HR desk.', 2: 'Only on Fridays.'}),
      await self._import_run(2, {0: 'Fifteen days a year.', 1: 'Ask your manager.'}),
    ]

    started = await self.service.evaluate_consistency(
      run_ids=[runs[2].id, runs[0].id, runs[1].id],
      rubric_additions={'answer_consistency_judge': 'Ignore greetings.'},
    )
    self.assertEqual((started.agent_name, started.agent_version_tag), (self.agent_name, 'v1'))
    consistency = await started.execute()

    self.assertEqual(consistency.status, EvaluationStatus.COMPLETED)
    self.assertEqual((consistency.agent_id, consistency.dataset_id), (runs[0].agent_id, self.dataset.id))
    self.assertIsNone(consistency.source_run_id)
    config = consistency.config or {}
    # The compared runs are recorded from the earliest to the latest, whatever order the request gave.
    self.assertEqual(config['compared_run_ids'], [str(run.id) for run in runs])
    self.assertEqual(config['rubric_additions'], {'answer_consistency_judge': 'Ignore greetings.'})
    self.assertEqual(len(self.judge.user_prompts), 7)
    self.assertIn(
      f'Question:\n{self.samples[1].input_prompt}\n\nAnswer A:\nAsk the HR desk.\n\nAnswer B:\nAsk your manager.',
      '\n---\n'.join(self.judge.user_prompts),
    )

    async with UnitOfWork(self.db_manager) as uow:
      run_samples = await uow.evaluation_run_samples.list_by_evaluation_run(consistency.id)
      computations = {
        run_sample.sample_id: await uow.span_metric_computations.list_by_evaluation_run_sample(run_sample.id)
        for run_sample in run_samples
      }
    self.assertEqual(
      {(run_sample.status, run_sample.trace_id) for run_sample in run_samples},
      {(EvaluationSampleStatus.COMPLETED, None)},
    )
    by_sample = {sample_id: computation for sample_id, (computation,) in computations.items()}
    self.assertEqual(len(by_sample), 4)
    first = by_sample[self.samples[0].id]
    self.assertEqual(first.span_ids, [f'consistency_{self.suffix}_run{index}_sample0_root' for index in range(3)])
    self.assertEqual((first.status, first.score), (MetricComputationStatus.COMPLETED, 1.0))
    second = by_sample[self.samples[1].id]
    self.assertAlmostEqual(second.score or 0, 1 / 3)
    self.assertEqual(
      [pair['equivalent'] for pair in (second.metadata or {})['pairs']],
      [True, False, False],
    )
    self.assertEqual(by_sample[self.samples[2].id].score, 0.0)
    last = by_sample[self.samples[3].id]
    self.assertEqual(
      (last.status, last.span_ids, last.error_message), (MetricComputationStatus.SKIPPED, [], _TOO_FEW_TRACES)
    )

    report = await self.service.get_evaluation_report(consistency.id)
    (metric,) = report.metrics
    self.assertEqual(metric.name, 'answer_consistency_judge')
    self.assertAlmostEqual(metric.scores.mean or 0, (1 + 1 / 3 + 0) / 3)
    self.assertEqual(
      metric.pooled_ratio.model_dump() if metric.pooled_ratio else None,
      {'numerator': 4, 'denominator': 7, 'value': 4 / 7},
    )
    self.assertEqual(metric.coverage.skipped_reasons, {_TOO_FEW_TRACES: 1})
    self.assertEqual(report.summary.samples.total, 4)
    self.assertEqual((report.summary.token_usage.judge.calls, report.summary.token_usage.judge.input_tokens), (7, 70))
    self.assertEqual(report.summary.token_usage.agent.sources_total, 0)

    repeat = await (await self.service.repeat_evaluation(source_run_id=runs[0].id)).execute()
    with self.assertRaisesRegex(RunSelectionError, 'share trace'):
      await self.service.evaluate_consistency(run_ids=[runs[0].id, repeat.id])
    with self.assertRaisesRegex(RepeatNotAllowedError, 'consistency evaluation'):
      await self.service.repeat_evaluation(source_run_id=consistency.id)
