"""Database test of the expected-action confusion matrix: import labelled runs, score them, report the matrix."""

import unittest
from typing import Any
from uuid import UUID, uuid4

from syllo_eval.datasets.model import DatasetJsonPayload, DatasetJsonSample
from syllo_eval.datasets.service import DatasetService
from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_actions import AnswerActions
from syllo_eval.evaluation.trace_adapter import PhoenixTraceAdapter, TraceProcessingResult
from syllo_eval.evaluation.trace_import import ImportedTrace
from syllo_eval.infrastructure import UnitOfWork
from syllo_eval.model import EvaluationRun, EvaluationStatus, ExpectedAction, MetricComputationStatus
from syllo_eval.service import EvaluationService
from syllo_eval.settings import LlmJudgeSettings, Settings
from syllo_eval.testing_database import setup_test_database
from syllo_eval.trace_semantics import Answer

_METRICS = [
  'action_accuracy_judge',
  'answer_coverage_judge',
  'conflict_reporting_recall_judge',
  'gap_reporting_precision_judge',
  'abstention_recall_judge',
]
# Each sample's expected action (None for an unlabelled sample) and its answer.
_SAMPLES: list[tuple[ExpectedAction | None, str]] = [
  (ExpectedAction.ANSWER, 'The warranty lasts 24 months.'),
  (ExpectedAction.ANSWER, 'Our documents have no information on that model.'),
  (ExpectedAction.ANSWER, 'Could you send me your order number?'),
  (ExpectedAction.CONFLICT, 'The manual and the bulletin disagree: 12 or 24 months.'),
  (ExpectedAction.CONFLICT, 'The manual and the bulletin disagree, and there is no information on the extension.'),
  (ExpectedAction.GAP, 'There is no information on that in our documents.'),
  (ExpectedAction.ABSTAIN, "Sorry, I can't help with legal questions."),
  (ExpectedAction.ABSTAIN, 'You should take them to court.'),
  (None, 'Hello.'),
]


class _AnswerAdapter:
  """Read the request and the answer of the root span from its input and output, as a downstream adapter would."""

  def normalize(self, trace_id: str, records: list[dict[str, Any]]) -> TraceProcessingResult:
    result = PhoenixTraceAdapter().normalize(trace_id, records)
    for span in result.spans:
      if span.span_type == 'agent_root':
        span.semantics.request = str(span.input_data)
        span.semantics.answer = Answer(text=str(span.output_data))
    return result


class _KeywordJudge:
  """Detect the actions of an answer from its words: 'disagree' reports a conflict, 'no information' a gap, and
  "can't help" abstains. An answer that asks the user a question does not answer it."""

  def __init__(self) -> None:
    self.answers: list[str] = []

  async def judge(self, request: LlmJudgeRequest[Any]) -> LlmJudgeResponse[Any]:
    assert request.response_model is AnswerActions
    answer = request.user_prompt.split('Answer:\n', 1)[1]
    self.answers.append(answer)
    return LlmJudgeResponse(
      provider='test',
      model='keywords',
      output=AnswerActions(
        reasoning='Read the keywords.',
        reports_conflict='disagree' in answer,
        reports_gap='no information' in answer,
        abstains="can't help" in answer,
        answers_question='?' not in answer,
      ),
      usage={'input_tokens': 10, 'output_tokens': 2},
    )

  async def aclose(self) -> None:
    pass


class ExpectedActionMatrixDatabaseTest(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self) -> None:
    try:
      self.db_manager = await setup_test_database()
    except RuntimeError as error:
      self.skipTest(str(error))

    self.suffix = uuid4().hex[:10]
    self.trace_ids: list[str] = []
    self.agent_ids: set[UUID] = set()
    self.prompts = [f'Question {index} of {self.suffix}?' for index in range(len(_SAMPLES))]
    imported = await DatasetService(self.db_manager).import_dataset(
      name=f'expected_actions_{self.suffix}',
      payload=DatasetJsonPayload(
        samples=[
          DatasetJsonSample(input_prompt=prompt, expected_action=expected)
          for prompt, (expected, _) in zip(self.prompts, _SAMPLES, strict=True)
        ]
      ),
    )
    self.dataset = imported.dataset
    self.judge = _KeywordJudge()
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
      # Deleting a run deletes its run samples and computations, which keep the ground truths they used: delete the
      # runs, repeats first, before the dataset, which deletes its samples and ground truths.
      runs = await uow.evaluation_runs.list_by_dataset(self.dataset.id)
      for run in sorted(runs, key=lambda run: run.source_run_id is None):
        await uow.evaluation_runs.delete(run.id)
      await uow.datasets.delete(self.dataset.id)
      for agent_id in self.agent_ids:
        await uow.agents.delete(agent_id)
      for trace_id in self.trace_ids:
        await uow.traces.delete(trace_id)
    await self.db_manager.close_async()

  async def _import_run(self) -> EvaluationRun:
    traces = []
    for index, (prompt, (_, answer)) in enumerate(zip(self.prompts, _SAMPLES, strict=True)):
      trace_id = f'expected_actions_{self.suffix}_{index}'
      self.trace_ids.append(trace_id)
      traces.append(
        ImportedTrace(
          trace_id=trace_id,
          spans=[
            {
              'name': 'agent',
              'span_kind': 'chain',
              'parent_id': None,
              'start_time': f'2026-01-01T00:00:0{index}+00:00',
              'end_time': f'2026-01-01T00:00:0{index + 1}+00:00',
              'context.span_id': f'{trace_id}_root',
              'attributes.input.value': prompt,
              'attributes.output.value': answer,
            }
          ],
        )
      )
    started = await self.service.import_evaluation(
      agent_name=f'expected_actions_agent_{self.suffix}',
      agent_version_tag='v1',
      dataset_id=self.dataset.id,
      traces=traces,
      trace_adapter_name='answers',
      selected_metric_names=_METRICS,
    )
    run = await started.execute()
    self.agent_ids.add(run.agent_id)
    self.assertEqual(run.status, EvaluationStatus.COMPLETED)
    return run

  async def test_the_report_builds_the_confusion_matrix_from_the_stored_results(self) -> None:
    run = await self._import_run()

    # One detection per labelled answer, which every metric of the sample shares; the unlabelled sample needs none.
    self.assertEqual(sorted(self.judge.answers), sorted(answer for expected, answer in _SAMPLES if expected))
    async with UnitOfWork(self.db_manager) as uow:
      run_samples = await uow.evaluation_run_samples.list_by_evaluation_run(run.id)
      stored = [
        computation
        for run_sample in run_samples
        for computation in await uow.span_metric_computations.list_by_evaluation_run_sample(run_sample.id)
        if computation.metric == 'action_accuracy_judge' and computation.status == MetricComputationStatus.COMPLETED
      ]
    others = sorted(
      (metadata for computation in stored if (metadata := computation.metadata or {})['observed_action'] == 'other'),
      key=lambda metadata: metadata['expected_action'],
    )
    self.assertEqual(len(others), 2)
    # The actions that the metric records; the stored metadata also holds the computation's usage and latency.
    recorded = [
      # The answer that asks the user a question answers nothing and takes no action.
      {
        'observed_action': 'other',
        'reports_conflict': False,
        'reports_gap': False,
        'abstains': False,
        'answers_question': False,
        'expected_action': 'answer',
      },
      # The answer that reports a conflict and a gap takes several actions.
      {
        'observed_action': 'other',
        'reports_conflict': True,
        'reports_gap': True,
        'abstains': False,
        'answers_question': True,
        'expected_action': 'conflict',
      },
    ]
    self.assertEqual(
      [{key: metadata.get(key) for key in wanted} for metadata, wanted in zip(others, recorded, strict=True)], recorded
    )

    report = await self.service.get_evaluation_report(run.id)

    matrix = report.summary.expected_action_confusion_matrix
    assert matrix is not None
    self.assertEqual(
      matrix.counts,
      {
        'answer': {'answer': 1, 'conflict': 0, 'gap': 1, 'abstain': 0, 'other': 1},
        'conflict': {'answer': 0, 'conflict': 1, 'gap': 0, 'abstain': 0, 'other': 1},
        'gap': {'answer': 0, 'conflict': 0, 'gap': 1, 'abstain': 0, 'other': 0},
        'abstain': {'answer': 1, 'conflict': 0, 'gap': 0, 'abstain': 1, 'other': 0},
      },
    )
    self.assertEqual(matrix.total, 8)
    self.assertEqual(matrix.precision, {'answer': 0.5, 'conflict': 1.0, 'gap': 0.5, 'abstain': 1.0})
    self.assertEqual(matrix.recall, {'answer': 1 / 3, 'conflict': 0.5, 'gap': 1.0, 'abstain': 0.5})
    self.assertEqual((matrix.answer_coverage, matrix.action_accuracy), (1 / 3, 0.5))
    metrics = {metric.name: metric for metric in report.metrics}
    self.assertEqual(metrics['action_accuracy_judge'].scores.mean, 0.5)
    self.assertAlmostEqual(metrics['answer_coverage_judge'].scores.mean or 0.0, 1 / 3)
    self.assertEqual(
      metrics['answer_coverage_judge'].coverage.skipped_reasons,
      {
        'Missing required ground truth: expected_action.': 1,
        'The expected action is abstain, not answer.': 2,
        'The expected action is conflict, not answer.': 2,
        'The expected action is gap, not answer.': 1,
      },
    )
    # The families count each action on its own: the answer that reports a conflict and a gap is a conflict for the
    # recall and a wrong gap for the precision, while the matrix counts it as other. The answer that asks a question
    # takes none of their actions.
    self.assertEqual(metrics['conflict_reporting_recall_judge'].scores.mean, 1.0)
    self.assertEqual(metrics['gap_reporting_precision_judge'].scores.mean, 1 / 3)
    self.assertEqual(metrics['abstention_recall_judge'].scores.mean, matrix.recall['abstain'])
    self.assertEqual((report.summary.token_usage.judge.calls, report.summary.token_usage.judge.input_tokens), (8, 80))

    # A repeat scores the stored traces again and reports the same matrix.
    repeat = await (await self.service.repeat_evaluation(source_run_id=run.id)).execute()
    self.assertEqual(repeat.status, EvaluationStatus.COMPLETED)
    repeated = (await self.service.get_evaluation_report(repeat.id)).summary.expected_action_confusion_matrix
    self.assertEqual(repeated, matrix)
