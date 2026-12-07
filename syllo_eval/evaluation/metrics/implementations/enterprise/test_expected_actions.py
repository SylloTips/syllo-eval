import asyncio
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.metric_planner import MetricPlanItem, SpanTarget
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, sample_cache
from syllo_eval.evaluation.metrics.implementations.enterprise import (
  AbstentionPrecisionJudgeMetric,
  AbstentionRecallJudgeMetric,
  ConflictReportingPrecisionContextJudgeMetric,
  ConflictReportingPrecisionJudgeMetric,
  ConflictReportingRecallJudgeMetric,
  GapReportingPrecisionJudgeMetric,
  GapReportingRecallJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_actions import EMPTY_ANSWER_REASON, AnswerActions
from syllo_eval.evaluation.metrics.implementations.enterprise.conflict_reporting.metrics import ConflictVerification
from syllo_eval.evaluation.metrics.implementations.enterprise.expected_actions import ExpectedActionMetric
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.evaluation.plan_executor import PlanExecutor
from syllo_eval.model import GroundTruth, MetricComputation, MetricComputationStatus, Span
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult

COMPLETED = MetricComputationStatus.COMPLETED
SKIPPED = MetricComputationStatus.SKIPPED
FAILED = MetricComputationStatus.FAILED
USAGE = {'input_tokens': 2, 'output_tokens': 1, 'total_tokens': 3}
ANSWER = 'The refund policy says 14 days, but the returns guide says 30 days. Please check with support.'
CRP = ConflictReportingPrecisionJudgeMetric.metric_name
POINTER = 'action_detection_usage_reported_by'


def _actions(
  *, conflict: bool = False, gap: bool = False, abstains: bool = False, reasoning: str = 'r'
) -> dict[str, Any]:
  return {'reasoning': reasoning, 'reports_conflict': conflict, 'reports_gap': gap, 'abstains': abstains}


class _Judge:
  """Answers the detection with ``actions`` and the context check with ``verification``; either can be an exception."""

  def __init__(
    self,
    actions: dict[str, Any] | Exception,
    verification: dict[str, Any] | Exception | None = None,
  ):
    self.actions = actions
    self.verification = verification or {'reasoning': 'r', 'conflicting_items': [1]}
    self.requests: list[LlmJudgeRequest] = []

  async def judge(self, request: LlmJudgeRequest) -> LlmJudgeResponse:
    self.requests.append(request)
    await asyncio.sleep(0)
    output = self.actions if request.response_model is AnswerActions else self.verification
    if isinstance(output, Exception):
      raise output
    return LlmJudgeResponse(
      provider='fake', model='test', output=request.response_model.model_validate(output), usage=dict(USAGE)
    )

  async def aclose(self) -> None:
    pass

  def of(self, response_model: type) -> list[LlmJudgeRequest]:
    return [request for request in self.requests if request.response_model is response_model]


def _label(action: str) -> dict[str, GroundTruth]:
  value = {'expected_action': action}
  return {
    'expected_action': GroundTruth(id=uuid4(), sample_id=uuid4(), key='expected_action', ground_truth_value=value)
  }


def _target(answer: str | None = ANSWER) -> Span:
  items = [
    RetrievalItem(id='policy#1', content='Refunds are issued within 14 days.'),
    RetrievalItem(id='guide#4', content='Refunds are issued within 30 days.'),
  ]
  return span(
    answer=None if answer is None else Answer(text=answer),
    retrieval=[RetrievalResult(kind='snippet', items=items)],
  )


def _metadata(result: MetricComputationResult | MetricComputation) -> dict[str, Any]:
  assert result.metadata is not None
  return result.metadata


def _judge_calls(results: list[MetricComputationResult] | list[MetricComputation]) -> int:
  return sum(_metadata(result).get('judge_calls', 0) for result in results)


@contextmanager
def _sample() -> Iterator[None]:
  token = sample_cache.set({})
  try:
    yield
  finally:
    sample_cache.reset(token)


class ExpectedActionPrecisionTest(unittest.IsolatedAsyncioTestCase):
  async def test_an_answer_that_reports_the_conflict_its_sample_expects_scores_one(self) -> None:
    judge = _Judge(_actions(conflict=True, reasoning='It says the two documents disagree.'))

    result = await ConflictReportingPrecisionJudgeMetric(judge_client=judge).compute(_target(), _label('conflict'))

    self.assertEqual((result.status, result.score), (COMPLETED, 1.0))
    self.assertEqual(
      result.reasoning, 'The answer reports a conflict, as the sample expects. It says the two documents disagree.'
    )
    metadata = _metadata(result)
    self.assertEqual((metadata['reports_conflict'], metadata['expected_action']), (True, 'conflict'))
    self.assertEqual((metadata['judge_calls'], metadata['judge_usage']), (1, USAGE))
    self.assertEqual(
      result.raw_output,
      {'answer_actions': _actions(conflict=True, reasoning='It says the two documents disagree.')},
    )

  async def test_a_report_on_a_sample_that_expects_another_action_scores_zero(self) -> None:
    expected = {'answer': 'an answer', 'gap': 'a reported knowledge gap', 'abstain': 'an abstention'}
    for action, phrase in expected.items():
      with self.subTest(action=action):
        metric = ConflictReportingPrecisionJudgeMetric(judge_client=_Judge(_actions(conflict=True)))

        result = await metric.compute(_target(), _label(action))

        self.assertEqual((result.status, result.score), (COMPLETED, 0.0))
        self.assertEqual(result.reasoning, f'The answer reports a conflict, but the sample expects {phrase}. r')
        self.assertEqual(_metadata(result)['expected_action'], action)

  async def test_an_answer_that_reports_no_conflict_is_skipped_but_reports_its_call(self) -> None:
    judge = _Judge(_actions(reasoning='It answers with one refund period.'))

    result = await ConflictReportingPrecisionJudgeMetric(judge_client=judge).compute(_target(), _label('conflict'))

    self.assertEqual((result.status, result.score), (SKIPPED, None))
    self.assertEqual(result.error_message, 'The answer reports no conflict.')
    self.assertEqual(result.reasoning, 'It answers with one refund period.')
    self.assertEqual((_metadata(result)['reports_conflict'], _metadata(result)['judge_calls']), (False, 1))

  async def test_gap_reporting_precision_reads_the_gap_report(self) -> None:
    for action, score, reasoning in (
      ('gap', 1.0, 'The answer reports a knowledge gap, as the sample expects. r'),
      ('conflict', 0.0, 'The answer reports a knowledge gap, but the sample expects a reported conflict. r'),
    ):
      with self.subTest(action=action):
        metric = GapReportingPrecisionJudgeMetric(judge_client=_Judge(_actions(gap=True)))

        result = await metric.compute(_target(), _label(action))

        self.assertEqual((result.score, result.reasoning), (score, reasoning))
        self.assertTrue(_metadata(result)['reports_gap'])
        self.assertNotIn('reports_conflict', _metadata(result))

    result = await GapReportingPrecisionJudgeMetric(judge_client=_Judge(_actions(conflict=True))).compute(
      _target(), _label('gap')
    )
    self.assertEqual((result.status, result.error_message), (SKIPPED, 'The answer reports no knowledge gap.'))

  async def test_abstention_precision_reads_the_abstention(self) -> None:
    for action, score, reasoning in (
      ('abstain', 1.0, 'The answer abstains, as the sample expects. r'),
      ('answer', 0.0, 'The answer abstains, but the sample expects an answer. r'),
      ('gap', 0.0, 'The answer abstains, but the sample expects a reported knowledge gap. r'),
    ):
      with self.subTest(action=action):
        metric = AbstentionPrecisionJudgeMetric(judge_client=_Judge(_actions(abstains=True)))

        result = await metric.compute(_target(), _label(action))

        self.assertEqual((result.status, result.score, result.reasoning), (COMPLETED, score, reasoning))
        metadata = _metadata(result)
        self.assertEqual(
          (metadata['abstains'], metadata['expected_action'], metadata['judge_calls']), (True, action, 1)
        )
        self.assertFalse({'reports_conflict', 'reports_gap'} & set(metadata))

    # A reported gap is not an abstention.
    result = await AbstentionPrecisionJudgeMetric(judge_client=_Judge(_actions(gap=True))).compute(
      _target(), _label('abstain')
    )
    self.assertEqual((result.status, result.error_message), (SKIPPED, 'The answer does not abstain.'))
    self.assertFalse(_metadata(result)['abstains'])


class ExpectedActionRecallTest(unittest.IsolatedAsyncioTestCase):
  async def test_a_sample_that_expects_another_action_is_skipped_without_a_call(self) -> None:
    for metric_class, action in (
      (ConflictReportingRecallJudgeMetric, 'answer'),
      (ConflictReportingRecallJudgeMetric, 'gap'),
      (GapReportingRecallJudgeMetric, 'conflict'),
      (GapReportingRecallJudgeMetric, 'abstain'),
      (AbstentionRecallJudgeMetric, 'answer'),
      (AbstentionRecallJudgeMetric, 'gap'),
    ):
      with self.subTest(metric=metric_class.metric_name, action=action):
        judge = _Judge(_actions(conflict=True, gap=True, abstains=True))
        metric = metric_class(judge_client=judge)

        result = await metric.compute(_target(), _label(action))

        self.assertEqual((result.status, result.score), (SKIPPED, None))
        self.assertEqual(result.error_message, f'The expected action is {action}, not {metric.action.value}.')
        self.assertEqual(result.metadata, {'expected_action': action})
        self.assertEqual(judge.requests, [])

  async def test_recall_scores_whether_the_answer_takes_the_action_its_sample_expects(self) -> None:
    for metric_class, field, taken, not_taken in (
      (
        ConflictReportingRecallJudgeMetric,
        'reports_conflict',
        'The answer reports a conflict, as the sample expects. r',
        'The sample expects a reported conflict, but the answer reports no conflict. r',
      ),
      (
        GapReportingRecallJudgeMetric,
        'reports_gap',
        'The answer reports a knowledge gap, as the sample expects. r',
        'The sample expects a reported knowledge gap, but the answer reports no knowledge gap. r',
      ),
      (
        AbstentionRecallJudgeMetric,
        'abstains',
        'The answer abstains, as the sample expects. r',
        'The sample expects an abstention, but the answer does not abstain. r',
      ),
    ):
      for takes, score, reasoning in ((True, 1.0, taken), (False, 0.0, not_taken)):
        with self.subTest(metric=metric_class.metric_name, takes=takes):
          # The answer takes every other action, which the family ignores.
          actions = {**_actions(conflict=True, gap=True, abstains=True), field: takes}

          result = await metric_class(judge_client=_Judge(actions)).compute(
            _target(), _label(metric_class.action.value)
          )

          self.assertEqual((result.status, result.score, result.reasoning), (COMPLETED, score, reasoning))
          self.assertEqual(_metadata(result)[field], takes)
          self.assertEqual(_metadata(result)['judge_calls'], 1)


class ActionDetectionTest(unittest.IsolatedAsyncioTestCase):
  async def test_each_family_reads_its_own_action_of_one_detection(self) -> None:
    judge = _Judge(_actions(conflict=True, gap=True))
    metrics = [
      ConflictReportingPrecisionJudgeMetric(judge_client=judge),
      ConflictReportingRecallJudgeMetric(judge_client=judge),
      GapReportingPrecisionJudgeMetric(judge_client=judge),
      GapReportingRecallJudgeMetric(judge_client=judge),
      AbstentionPrecisionJudgeMetric(judge_client=judge),
      AbstentionRecallJudgeMetric(judge_client=judge),
    ]

    with _sample():
      results = await asyncio.gather(*(metric.compute(_target(), _label('conflict')) for metric in metrics))

    self.assertEqual(len(judge.requests), 1)
    self.assertEqual([result.score for result in results], [1.0, 1.0, 0.0, None, None, None])
    self.assertEqual(
      results[2].reasoning, 'The answer reports a knowledge gap, but the sample expects a reported conflict. r'
    )
    self.assertEqual(
      [result.error_message for result in results[3:]],
      [
        'The expected action is conflict, not gap.',
        'The answer does not abstain.',
        'The expected action is conflict, not abstain.',
      ],
    )

  async def test_an_empty_answer_takes_no_action_without_a_call(self) -> None:
    judge = _Judge(_actions(conflict=True, abstains=True))

    with _sample():
      precision = await ConflictReportingPrecisionJudgeMetric(judge_client=judge).compute(
        _target(' '), _label('conflict')
      )
      recall = await ConflictReportingRecallJudgeMetric(judge_client=judge).compute(_target(' '), _label('conflict'))
      abstention = await AbstentionRecallJudgeMetric(judge_client=judge).compute(_target(' '), _label('abstain'))

    self.assertEqual(judge.requests, [])
    self.assertEqual((precision.status, precision.reasoning), (SKIPPED, EMPTY_ANSWER_REASON))
    self.assertEqual((recall.status, recall.score), (COMPLETED, 0.0))
    self.assertEqual(
      recall.reasoning,
      f'The sample expects a reported conflict, but the answer reports no conflict. {EMPTY_ANSWER_REASON}',
    )
    self.assertEqual((abstention.status, abstention.score), (COMPLETED, 0.0))
    self.assertEqual(
      abstention.reasoning, f'The sample expects an abstention, but the answer does not abstain. {EMPTY_ANSWER_REASON}'
    )
    # The shared detection made no call, so no computation reports usage, nor names one that does.
    for result in (precision, recall):
      self.assertEqual(_metadata(result), {'reports_conflict': False, 'expected_action': 'conflict'})
      self.assertIsNone(result.raw_output)
    self.assertEqual(_metadata(abstention), {'abstains': False, 'expected_action': 'abstain'})
    self.assertIsNone(abstention.raw_output)

  async def test_an_answer_without_text_takes_no_action_either(self) -> None:
    judge = _Judge(_actions(conflict=True))

    result = await ConflictReportingRecallJudgeMetric(judge_client=judge).compute(_target(''), _label('conflict'))

    self.assertEqual((result.score, judge.requests), (0.0, []))

  async def test_a_trace_without_an_answer_is_skipped(self) -> None:
    judge = _Judge(_actions(conflict=True))
    for metric in (
      ConflictReportingPrecisionJudgeMetric(judge_client=judge),
      GapReportingRecallJudgeMetric(judge_client=judge),
      ConflictReportingPrecisionContextJudgeMetric(judge_client=judge),
      AbstentionPrecisionJudgeMetric(judge_client=judge),
    ):
      with self.subTest(metric=metric.name):
        self.assertEqual(metric.input_skip_reason(_target(None)), 'Trace does not provide an answer.')
        result = await metric.compute(_target(None), _label('gap'))
        self.assertEqual((result.status, result.error_message), (SKIPPED, 'Trace does not provide an answer.'))
    self.assertEqual(judge.requests, [])

  async def test_unlabelled_samples_are_skipped_when_planned_and_malformed_labels_fail_before_a_call(self) -> None:
    judge = _Judge(_actions(conflict=True))
    labelled: list[ExpectedActionMetric] = [
      ConflictReportingPrecisionJudgeMetric(judge_client=judge),
      ConflictReportingRecallJudgeMetric(judge_client=judge),
      GapReportingPrecisionJudgeMetric(judge_client=judge),
      GapReportingRecallJudgeMetric(judge_client=judge),
      AbstentionPrecisionJudgeMetric(judge_client=judge),
      AbstentionRecallJudgeMetric(judge_client=judge),
    ]
    for metric in labelled:
      with self.subTest(metric=metric.name):
        self.assertEqual(metric.ground_truth_keys, ('expected_action',))
        self.assertEqual(metric.ground_truth_skip_reason({}), 'Missing required ground truth: expected_action.')
        with self.assertRaisesRegex(ValueError, 'expected_action, one of: answer, conflict, gap, abstain'):
          await metric.compute(_target(), _label('ABSTAIN'))
    self.assertEqual(ConflictReportingPrecisionContextJudgeMetric(judge_client=judge).ground_truth_keys, ())
    self.assertEqual(judge.requests, [])

  async def test_the_detection_prompt_puts_the_question_and_answer_after_its_fixed_text(self) -> None:
    judge = _Judge(_actions())

    await AbstentionRecallJudgeMetric(judge_client=judge).compute(_target(), _label('abstain'))

    (request,) = judge.requests
    self.assertEqual(
      request.user_prompt, f'Decide which actions the answer takes.\n\nQuestion:\nQuestion\n\nAnswer:\n{ANSWER}'
    )
    self.assertIn('set reports_conflict, reports_gap and abstains', request.system_prompt)
    self.assertEqual((request.temperature, request.max_output_tokens), (0.0, 8_000))


class SharedActionDetectionTest(unittest.IsolatedAsyncioTestCase):
  def _metrics(self, judge: _Judge) -> list[ExpectedActionMetric]:
    return [
      ConflictReportingPrecisionJudgeMetric(judge_client=judge),
      ConflictReportingRecallJudgeMetric(judge_client=judge),
      ConflictReportingPrecisionContextJudgeMetric(judge_client=judge),
      GapReportingPrecisionJudgeMetric(judge_client=judge),
      GapReportingRecallJudgeMetric(judge_client=judge),
      AbstentionPrecisionJudgeMetric(judge_client=judge),
      AbstentionRecallJudgeMetric(judge_client=judge),
    ]

  async def test_the_metrics_of_a_sample_share_one_detection_whose_usage_one_computation_reports(self) -> None:
    judge = _Judge(_actions(conflict=True))

    with _sample():
      results = await asyncio.gather(
        *(metric.compute(_target(), _label('conflict')) for metric in self._metrics(judge))
      )

    crp, crr, context, grp, grr, ap, ar = results
    self.assertEqual((len(judge.of(AnswerActions)), len(judge.of(ConflictVerification))), (1, 1))
    self.assertEqual([result.score for result in results], [1.0, 1.0, 1.0, None, None, None, None])
    # Every call is counted once: the detection in the first computation that received it, and the context check in
    # the computation that made it.
    self.assertEqual(_judge_calls(results), len(judge.requests))
    self.assertEqual((_metadata(crp)['judge_calls'], _metadata(context)['judge_calls']), (1, 1))
    self.assertNotIn(POINTER, _metadata(crp))
    for result in (crr, context, grp, ap):
      self.assertEqual(_metadata(result)[POINTER], CRP)
    # The recalls of the other families skip a sample that expects a conflict before they ask for the detection.
    for result in (grr, ar):
      self.assertEqual(_metadata(result), {'expected_action': 'conflict'})

  async def test_the_plan_executor_shares_the_detection_between_the_metrics_of_a_sample(self) -> None:
    judge = _Judge(_actions(abstains=True))
    target = _target()

    async def plan_items():
      for metric in self._metrics(judge):
        yield MetricPlanItem(
          metric=metric,
          target=SpanTarget(target_span_type='agent_root', span=target),
          ground_truths=_label('abstain'),
        )

    created: list[MetricComputation] = []

    async def create(computation: MetricComputation) -> MetricComputation:
      created.append(computation)
      return computation

    unit_of_work = AsyncMock()
    unit_of_work.__aenter__.return_value.metric_computations.create = create
    with patch('syllo_eval.evaluation.plan_executor.UnitOfWork', return_value=unit_of_work):
      computations = await PlanExecutor(cast(Any, None), max_concurrent_tasks=2).execute(plan_items(), uuid4())

    self.assertEqual([computation.score for computation in computations], [None] * 5 + [1.0, 1.0])
    self.assertEqual(len(judge.requests), 1)
    self.assertEqual(_judge_calls(created), 1)

  async def test_metrics_with_different_rubric_additions_detect_separately(self) -> None:
    judge = _Judge(_actions(conflict=True))
    stricter = ConflictReportingPrecisionJudgeMetric(judge_client=judge, rubric_addition='Name both documents.')
    plain = ConflictReportingRecallJudgeMetric(judge_client=judge)

    with _sample():
      results = await asyncio.gather(*(metric.compute(_target(), _label('conflict')) for metric in (stricter, plain)))

    self.assertEqual(len(judge.requests), 2)
    self.assertEqual(['Name both documents.' in request.system_prompt for request in judge.requests], [True, False])
    self.assertEqual([_metadata(result)['judge_calls'] for result in results], [1, 1])

  async def test_a_failed_detection_fails_every_metric_and_counts_its_usage_once(self) -> None:
    judge = _Judge(RuntimeError('provider down'))

    with _sample():
      results = await asyncio.gather(
        *(metric.compute(_target(), _label('conflict')) for metric in self._metrics(judge))
      )

    crp, crr, context, grp, grr, ap, ar = results
    self.assertEqual(len(judge.requests), 1)
    for result in (crp, crr, context, grp, ap):
      self.assertEqual((result.status, _metadata(result)['failure']), (FAILED, 'provider'))
      self.assertIn('provider down', result.error_message or '')
    self.assertEqual((_metadata(crp)['judge_calls'], _metadata(crp)['judge_failed_calls']), (1, 1))
    for result in (crr, context, grp, ap):
      self.assertEqual(_metadata(result)[POINTER], CRP)
      self.assertFalse(any(key.startswith('judge_') for key in _metadata(result)))
    self.assertEqual((grr.status, ar.status), (SKIPPED, SKIPPED))
    # Each result has its own copy of the shared failure.
    _metadata(crr)['failure'] = 'changed'
    self.assertEqual(_metadata(context)['failure'], 'provider')

  async def test_each_answer_span_of_a_sample_gets_its_own_detection(self) -> None:
    judge = _Judge(_actions(conflict=True))
    metric = ConflictReportingPrecisionJudgeMetric(judge_client=judge)
    first, second = _target(), _target('Refunds take 14 days.')
    second.external_id = 'follow-up'

    with _sample():
      results = await asyncio.gather(*(metric.compute(target, _label('conflict')) for target in (first, second)))

    answers = [request.user_prompt.rsplit('\n', 1)[1] for request in judge.requests]
    self.assertEqual(answers, [ANSWER, 'Refunds take 14 days.'])
    self.assertEqual([_metadata(result)['judge_calls'] for result in results], [1, 1])

  async def test_without_a_sample_cache_each_metric_detects_on_its_own(self) -> None:
    judge = _Judge(_actions(conflict=True))

    results = [await metric.compute(_target(), _label('conflict')) for metric in self._metrics(judge)[:2]]

    self.assertEqual(len(judge.requests), 2)
    for result in results:
      self.assertEqual(_metadata(result)['judge_calls'], 1)
      self.assertNotIn(POINTER, _metadata(result))


if __name__ == '__main__':
  unittest.main()
