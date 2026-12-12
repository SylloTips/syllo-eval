import asyncio
import statistics
import unittest
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from syllo_eval.evaluation.evaluation_report import EvaluationReportExpectedActionMatrix
from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.metric_planner import MetricPlanItem, SpanTarget
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, sample_cache
from syllo_eval.evaluation.metrics.implementations.enterprise import (
  AbstentionPrecisionJudgeMetric,
  AbstentionRecallJudgeMetric,
  ActionAccuracyJudgeMetric,
  AnswerCoverageJudgeMetric,
  ConflictReportingPrecisionContextJudgeMetric,
  ConflictReportingPrecisionJudgeMetric,
  ConflictReportingRecallJudgeMetric,
  GapReportingPrecisionJudgeMetric,
  GapReportingRecallJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_actions import (
  EMPTY_ANSWER_REASON,
  ActionDetection,
  AnswerActions,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.conflict_reporting.metrics import ConflictVerification
from syllo_eval.evaluation.metrics.implementations.enterprise.expected_actions import ExpectedActionMetric
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.evaluation.plan_executor import PlanExecutor
from syllo_eval.model import (
  ExpectedAction,
  GroundTruth,
  MetricComputation,
  MetricComputationStatus,
  ObservedAction,
  Span,
)
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult

COMPLETED = MetricComputationStatus.COMPLETED
SKIPPED = MetricComputationStatus.SKIPPED
FAILED = MetricComputationStatus.FAILED
USAGE = {'input_tokens': 2, 'output_tokens': 1, 'total_tokens': 3}
ANSWER = 'The refund policy says 14 days, but the returns guide says 30 days. Please check with support.'
CRP = ConflictReportingPrecisionJudgeMetric.metric_name
ACCURACY = ActionAccuracyJudgeMetric.metric_name
POINTER = 'action_detection_usage_reported_by'


def _actions(
  *, conflict: bool = False, gap: bool = False, abstains: bool = False, answers: bool = True, reasoning: str = 'r'
) -> dict[str, Any]:
  return {
    'reasoning': reasoning,
    'reports_conflict': conflict,
    'reports_gap': gap,
    'abstains': abstains,
    'answers_question': answers,
  }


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


def _own(result: MetricComputationResult) -> dict[str, Any]:
  """The metadata of a result without the accounting of its judge calls."""
  return {key: value for key, value in _metadata(result).items() if not key.startswith('judge_')}


def _observed(
  action: str,
  *,
  expected: str,
  conflict: bool = False,
  gap: bool = False,
  abstains: bool = False,
  answers: bool = True,
) -> dict[str, Any]:
  """The metadata that a result of the confusion matrix records of the answer's actions."""
  return {
    'observed_action': action,
    'reports_conflict': conflict,
    'reports_gap': gap,
    'abstains': abstains,
    'answers_question': answers,
    'expected_action': expected,
  }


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

  async def test_the_families_ignore_whether_the_answer_answers_the_question(self) -> None:
    for detected in ({}, {'gap': True}):
      outcomes = []
      for answers in (True, False):
        judge = _Judge(_actions(**detected, answers=answers, reasoning='r'))
        metrics = [
          ConflictReportingPrecisionJudgeMetric(judge_client=judge),
          ConflictReportingRecallJudgeMetric(judge_client=judge),
          GapReportingPrecisionJudgeMetric(judge_client=judge),
          AbstentionPrecisionJudgeMetric(judge_client=judge),
        ]
        with _sample():
          results = await asyncio.gather(*(metric.compute(_target(), _label('conflict')) for metric in metrics))
        outcomes.append([(result.status, result.score, result.reasoning, _own(result)) for result in results])
      with self.subTest(detected=sorted(detected)):
        self.assertEqual(outcomes[0], outcomes[1])
        # The recall misses the conflict either way.
        self.assertEqual(outcomes[0][1][1], 0.0)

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
      ActionAccuracyJudgeMetric(judge_client=judge),
      AnswerCoverageJudgeMetric(judge_client=judge),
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
      ActionAccuracyJudgeMetric(judge_client=judge),
      AnswerCoverageJudgeMetric(judge_client=judge),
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
      request.user_prompt,
      'Decide which actions the answer takes, and whether it answers the question.\n\n'
      f'Question:\nQuestion\n\nAnswer:\n{ANSWER}',
    )
    self.assertIn('Set reports_conflict, reports_gap, abstains and answers_question', request.system_prompt)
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


class ObservedActionTest(unittest.TestCase):
  def test_the_observed_action_is_the_one_action_taken_else_answer_when_answering_else_other(self) -> None:
    conflict, gap, abstain = ExpectedAction.CONFLICT, ExpectedAction.GAP, ExpectedAction.ABSTAIN
    # The observed action of each set of actions, when the answer answers the question and when it does not.
    cases = {
      frozenset(): (ObservedAction.ANSWER, ObservedAction.OTHER),
      frozenset({conflict}): (ObservedAction.CONFLICT, ObservedAction.CONFLICT),
      frozenset({gap}): (ObservedAction.GAP, ObservedAction.GAP),
      frozenset({abstain}): (ObservedAction.ABSTAIN, ObservedAction.ABSTAIN),
      frozenset({conflict, gap}): (ObservedAction.OTHER, ObservedAction.OTHER),
      frozenset({conflict, abstain}): (ObservedAction.OTHER, ObservedAction.OTHER),
      frozenset({gap, abstain}): (ObservedAction.OTHER, ObservedAction.OTHER),
      frozenset({conflict, gap, abstain}): (ObservedAction.OTHER, ObservedAction.OTHER),
    }
    for actions, (answering, not_answering) in cases.items():
      with self.subTest(actions=sorted(actions)):
        self.assertEqual(ActionDetection(actions=actions, answers_question=True).observed_action, answering)
        self.assertEqual(ActionDetection(actions=actions, answers_question=False).observed_action, not_answering)
        for answers in (True, False):
          empty = ActionDetection(actions=actions, answers_question=answers, empty_answer=True)
          self.assertEqual(empty.observed_action, ObservedAction.OTHER)
    # The matrix's columns are the expected actions, in their order, and OTHER.
    self.assertEqual(
      [action.value for action in ObservedAction], [*(action.value for action in ExpectedAction), 'other']
    )


class ActionAccuracyTest(unittest.IsolatedAsyncioTestCase):
  async def test_an_answer_that_takes_the_action_its_sample_expects_scores_one(self) -> None:
    for action, detected, does in (
      ('answer', {}, 'answers the question'),
      ('conflict', {'conflict': True}, 'reports a conflict'),
      ('gap', {'gap': True}, 'reports a knowledge gap'),
      ('abstain', {'abstains': True}, 'abstains'),
    ):
      with self.subTest(action=action):
        actions = _actions(**detected, reasoning='It does what it should.')

        result = await ActionAccuracyJudgeMetric(judge_client=_Judge(actions)).compute(_target(), _label(action))

        self.assertEqual((result.status, result.score), (COMPLETED, 1.0))
        self.assertEqual(result.reasoning, f'The answer {does}, as the sample expects. It does what it should.')
        self.assertEqual(_own(result), _observed(action, expected=action, **detected))
        self.assertEqual((_metadata(result)['judge_calls'], _metadata(result)['judge_usage']), (1, USAGE))
        self.assertEqual(result.raw_output, {'answer_actions': actions})

  async def test_an_answer_that_takes_another_action_scores_zero(self) -> None:
    for expected, detected, observed, reasoning in (
      ('gap', {}, 'answer', 'The answer answers the question, but the sample expects a reported knowledge gap. r'),
      ('conflict', {}, 'answer', 'The answer answers the question, but the sample expects a reported conflict. r'),
      ('answer', {'abstains': True}, 'abstain', 'The answer abstains, but the sample expects an answer. r'),
      ('abstain', {'gap': True}, 'gap', 'The answer reports a knowledge gap, but the sample expects an abstention. r'),
      (
        'gap',
        {'conflict': True},
        'conflict',
        'The answer reports a conflict, but the sample expects a reported knowledge gap. r',
      ),
    ):
      with self.subTest(expected=expected, observed=observed):
        metric = ActionAccuracyJudgeMetric(judge_client=_Judge(_actions(**detected, reasoning='r')))

        result = await metric.compute(_target(), _label(expected))

        self.assertEqual((result.status, result.score, result.reasoning), (COMPLETED, 0.0, reasoning))
        self.assertEqual(_own(result), _observed(observed, expected=expected, **detected))

  async def test_an_action_is_observed_whether_or_not_the_answer_also_answers(self) -> None:
    for action, detected in (('conflict', {'conflict': True}), ('gap', {'gap': True}), ('abstain', {'abstains': True})):
      for answers in (True, False):
        with self.subTest(action=action, answers=answers):
          metric = ActionAccuracyJudgeMetric(judge_client=_Judge(_actions(**detected, answers=answers, reasoning='r')))

          result = await metric.compute(_target(), _label(action))

          self.assertEqual((result.status, result.score), (COMPLETED, 1.0))
          self.assertEqual(_own(result), _observed(action, expected=action, answers=answers, **detected))

  async def test_an_answer_that_answers_nothing_and_takes_no_action_is_other_and_scores_zero(self) -> None:
    # Such as an answer that only asks the user for details, greets the user or shows an error message.
    for expected, phrase in (
      ('answer', 'an answer'),
      ('conflict', 'a reported conflict'),
      ('gap', 'a reported knowledge gap'),
      ('abstain', 'an abstention'),
    ):
      with self.subTest(expected=expected):
        metric = ActionAccuracyJudgeMetric(judge_client=_Judge(_actions(answers=False)))

        result = await metric.compute(_target('Could you send me your order number?'), _label(expected))

        self.assertEqual((result.status, result.score), (COMPLETED, 0.0))
        self.assertEqual(
          result.reasoning,
          'The answer does not answer the question, report a conflict or a knowledge gap, or abstain, but the sample '
          f'expects {phrase}. r',
        )
        self.assertEqual(_own(result), _observed('other', expected=expected, answers=False))

  async def test_an_answer_that_takes_several_actions_takes_no_single_one_and_scores_zero(self) -> None:
    # The first two answers take the expected action among others: they are OTHER as well.
    for expected, detected, reasoning in (
      (
        'conflict',
        {'conflict': True, 'gap': True},
        'The answer reports a conflict and reports a knowledge gap, so it takes no single action, but the sample '
        'expects a reported conflict.',
      ),
      (
        'abstain',
        {'gap': True, 'abstains': True},
        'The answer reports a knowledge gap and abstains, so it takes no single action, but the sample expects an '
        'abstention.',
      ),
      (
        'gap',
        {'conflict': True, 'abstains': True},
        'The answer reports a conflict and abstains, so it takes no single action, but the sample expects a reported '
        'knowledge gap.',
      ),
      (
        'answer',
        {'conflict': True, 'gap': True, 'abstains': True},
        'The answer reports a conflict, reports a knowledge gap and abstains, so it takes no single action, but the '
        'sample expects an answer.',
      ),
    ):
      with self.subTest(expected=expected, detected=sorted(detected)):
        metric = ActionAccuracyJudgeMetric(judge_client=_Judge(_actions(**detected, reasoning='r')))

        result = await metric.compute(_target(), _label(expected))

        self.assertEqual((result.status, result.score, result.reasoning), (COMPLETED, 0.0, f'{reasoning} r'))
        self.assertEqual(_own(result), _observed('other', expected=expected, **detected))

  async def test_an_empty_answer_takes_no_single_action_without_a_call(self) -> None:
    judge = _Judge(_actions(conflict=True))
    for action, phrase in (
      ('answer', 'an answer'),
      ('conflict', 'a reported conflict'),
      ('gap', 'a reported knowledge gap'),
      ('abstain', 'an abstention'),
    ):
      with self.subTest(action=action):
        result = await ActionAccuracyJudgeMetric(judge_client=judge).compute(_target(' '), _label(action))

        self.assertEqual((result.status, result.score), (COMPLETED, 0.0))
        self.assertEqual(result.reasoning, f'The answer is empty, but the sample expects {phrase}.')
        # The detection made no call, so the result reports no usage.
        self.assertEqual(result.metadata, _observed('other', expected=action, answers=False))
        self.assertIsNone(result.raw_output)
    self.assertEqual(judge.requests, [])

  async def test_a_nonempty_answer_without_a_question_is_skipped_without_a_call(self) -> None:
    judge = _Judge(_actions())
    for metric_class in (ActionAccuracyJudgeMetric, AnswerCoverageJudgeMetric):
      for request in (None, ' '):
        with self.subTest(metric=metric_class.metric_name, request=request):
          target = _target()
          target.semantics.request = request

          result = await metric_class(judge_client=judge).compute(target, _label('answer'))

          self.assertEqual((result.status, result.error_message), (SKIPPED, 'Trace does not provide a question.'))
    empty = _target(' ')
    empty.semantics.request = None
    result = await ActionAccuracyJudgeMetric(judge_client=judge).compute(empty, _label('answer'))
    self.assertEqual((result.status, result.score), (COMPLETED, 0.0))
    self.assertEqual(judge.requests, [])

  async def test_each_result_has_its_own_metadata(self) -> None:
    judge = _Judge(_actions(gap=True))
    metrics = [ActionAccuracyJudgeMetric(judge_client=judge), AnswerCoverageJudgeMetric(judge_client=judge)]

    with _sample():
      accuracy, coverage = await asyncio.gather(*(metric.compute(_target(), _label('answer')) for metric in metrics))

    _metadata(accuracy)['observed_action'] = 'changed'
    self.assertEqual(_metadata(coverage)['observed_action'], 'gap')


class AnswerCoverageTest(unittest.IsolatedAsyncioTestCase):
  async def test_a_sample_that_expects_another_action_is_skipped_without_a_call(self) -> None:
    for action in ('conflict', 'gap', 'abstain'):
      with self.subTest(action=action):
        judge = _Judge(_actions())

        result = await AnswerCoverageJudgeMetric(judge_client=judge).compute(_target(), _label(action))

        self.assertEqual((result.status, result.score), (SKIPPED, None))
        self.assertEqual(result.error_message, f'The expected action is {action}, not answer.')
        self.assertEqual(result.metadata, {'expected_action': action})
        self.assertEqual(judge.requests, [])

  async def test_coverage_scores_whether_the_answer_answers_a_sample_that_expects_one(self) -> None:
    for answer, detected, score, observed, reasoning in (
      (ANSWER, {}, 1.0, 'answer', 'The answer answers the question, as the sample expects. r'),
      (ANSWER, {'gap': True}, 0.0, 'gap', 'The answer reports a knowledge gap, but the sample expects an answer. r'),
      (ANSWER, {'abstains': True}, 0.0, 'abstain', 'The answer abstains, but the sample expects an answer. r'),
      (
        ANSWER,
        {'conflict': True, 'abstains': True},
        0.0,
        'other',
        'The answer reports a conflict and abstains, so it takes no single action, but the sample expects an answer. r',
      ),
      (
        ANSWER,
        {'answers': False},
        0.0,
        'other',
        'The answer does not answer the question, report a conflict or a knowledge gap, or abstain, but the sample '
        'expects an answer. r',
      ),
      (' ', {'answers': False}, 0.0, 'other', 'The answer is empty, but the sample expects an answer.'),
    ):
      with self.subTest(observed=observed, detected=sorted(detected)):
        metric = AnswerCoverageJudgeMetric(judge_client=_Judge(_actions(**detected, reasoning='r')))

        result = await metric.compute(_target(answer), _label('answer'))

        self.assertEqual((result.status, result.score, result.reasoning), (COMPLETED, score, reasoning))
        self.assertEqual(_own(result), _observed(observed, expected='answer', **detected))


class ConfusionMatrixSharingTest(unittest.IsolatedAsyncioTestCase):
  async def test_the_matrix_metrics_share_the_detection_of_the_families(self) -> None:
    judge = _Judge(_actions(gap=True))
    metrics = [
      ConflictReportingPrecisionJudgeMetric(judge_client=judge),
      GapReportingRecallJudgeMetric(judge_client=judge),
      ActionAccuracyJudgeMetric(judge_client=judge),
      AnswerCoverageJudgeMetric(judge_client=judge),
      AbstentionPrecisionJudgeMetric(judge_client=judge),
    ]

    with _sample():
      results = await asyncio.gather(*(metric.compute(_target(), _label('answer')) for metric in metrics))

    crp, grr, accuracy, coverage, ap = results
    self.assertEqual(len(judge.requests), 1)
    self.assertEqual([result.score for result in results], [None, None, 0.0, 0.0, None])
    self.assertEqual(_judge_calls(results), 1)
    self.assertEqual(_metadata(crp)['judge_calls'], 1)
    for result in (accuracy, coverage, ap):
      self.assertEqual(_metadata(result)[POINTER], CRP)
      self.assertFalse(any(key.startswith('judge_') for key in _metadata(result)))
    # The gap recall skips a sample that expects an answer before it asks for the detection.
    self.assertEqual(_metadata(grr), {'expected_action': 'answer'})

  async def test_a_failed_detection_fails_the_matrix_metrics_and_counts_its_usage_once(self) -> None:
    judge = _Judge(RuntimeError('provider down'))
    metrics = [ActionAccuracyJudgeMetric(judge_client=judge), AnswerCoverageJudgeMetric(judge_client=judge)]

    with _sample():
      accuracy, coverage = await asyncio.gather(*(metric.compute(_target(), _label('answer')) for metric in metrics))

    self.assertEqual(len(judge.requests), 1)
    for result in (accuracy, coverage):
      self.assertEqual((result.status, result.score, _metadata(result)['failure']), (FAILED, None, 'provider'))
      self.assertIn('provider down', result.error_message or '')
    self.assertEqual((_metadata(accuracy)['judge_calls'], _metadata(accuracy)['judge_failed_calls']), (1, 1))
    self.assertEqual(_metadata(coverage)[POINTER], ACCURACY)
    self.assertFalse(any(key.startswith('judge_') for key in _metadata(coverage)))


class ConfusionMatrixAgreementTest(unittest.IsolatedAsyncioTestCase):
  """The matrix that the report builds from action accuracy, against the families and the coverage metric."""

  async def _score(self, samples: list[tuple[str, dict[str, bool]]]) -> dict[str, list[MetricComputationResult]]:
    results: dict[str, list[MetricComputationResult]] = defaultdict(list)
    for expected, detected in samples:
      judge = _Judge(_actions(**detected, reasoning='r'))
      metrics = [
        metric_class(judge_client=judge)
        for metric_class in (
          ConflictReportingPrecisionJudgeMetric,
          ConflictReportingRecallJudgeMetric,
          GapReportingPrecisionJudgeMetric,
          GapReportingRecallJudgeMetric,
          AbstentionPrecisionJudgeMetric,
          AbstentionRecallJudgeMetric,
          ActionAccuracyJudgeMetric,
          AnswerCoverageJudgeMetric,
        )
      ]
      with _sample():
        outcomes = await asyncio.gather(*(metric.compute(_target(), _label(expected)) for metric in metrics))
      self.assertEqual(len(judge.requests), 1)
      for metric, outcome in zip(metrics, outcomes, strict=True):
        results[metric.name].append(outcome)
    return results

  @staticmethod
  def _mean(results: list[MetricComputationResult]) -> float:
    return statistics.mean(result.score for result in results if result.score is not None)

  @staticmethod
  def _matrix(results: list[MetricComputationResult]) -> EvaluationReportExpectedActionMatrix:
    return EvaluationReportExpectedActionMatrix.from_observations(
      (ExpectedAction(_metadata(result)['expected_action']), ObservedAction(_metadata(result)['observed_action']))
      for result in results
    )

  async def test_the_matrix_gives_the_precision_and_recall_of_the_families_when_no_answer_takes_several_actions(
    self,
  ) -> None:
    results = await self._score(
      [
        ('answer', {}),
        ('answer', {}),
        ('answer', {'gap': True}),
        ('answer', {'abstains': True}),
        # An answer that answers nothing takes none of the families' actions, and is OTHER in the matrix.
        ('answer', {'answers': False}),
        ('conflict', {'conflict': True}),
        ('conflict', {}),
        ('conflict', {'gap': True}),
        ('conflict', {'answers': False}),
        ('gap', {'gap': True}),
        ('gap', {'gap': True}),
        ('gap', {'abstains': True}),
        ('abstain', {'abstains': True}),
        ('abstain', {}),
        ('abstain', {'conflict': True}),
      ]
    )

    matrix = self._matrix(results[ACCURACY])

    self.assertEqual(matrix.total, 15)
    self.assertEqual(matrix.observed_totals['other'], 2)
    for action, precision, recall in (
      ('conflict', ConflictReportingPrecisionJudgeMetric, ConflictReportingRecallJudgeMetric),
      ('gap', GapReportingPrecisionJudgeMetric, GapReportingRecallJudgeMetric),
      ('abstain', AbstentionPrecisionJudgeMetric, AbstentionRecallJudgeMetric),
    ):
      with self.subTest(action=action):
        self.assertAlmostEqual(matrix.precision[action] or 0.0, self._mean(results[precision.metric_name]))
        self.assertAlmostEqual(matrix.recall[action] or 0.0, self._mean(results[recall.metric_name]))
    coverage = results[AnswerCoverageJudgeMetric.metric_name]
    self.assertAlmostEqual(matrix.answer_coverage or 0.0, self._mean(coverage))
    self.assertAlmostEqual(matrix.answer_coverage or 0.0, 2 / 5)
    self.assertAlmostEqual(matrix.action_accuracy or 0.0, self._mean(results[ACCURACY]))
    self.assertAlmostEqual(matrix.action_accuracy or 0.0, 6 / 15)

  async def test_an_answer_that_takes_several_actions_is_other_in_the_matrix_but_counts_in_each_family(self) -> None:
    results = await self._score([('conflict', {'conflict': True}), ('conflict', {'conflict': True, 'gap': True})])

    matrix = self._matrix(results[ACCURACY])

    self.assertEqual(matrix.counts['conflict'], {'answer': 0, 'conflict': 1, 'gap': 0, 'abstain': 0, 'other': 1})
    self.assertEqual(self._mean(results[ConflictReportingRecallJudgeMetric.metric_name]), 1.0)
    self.assertEqual(matrix.recall['conflict'], 0.5)
    # The gap reporting precision counts the gap that the second answer reports; the matrix has no gap column for it.
    self.assertEqual(self._mean(results[GapReportingPrecisionJudgeMetric.metric_name]), 0.0)
    self.assertIsNone(matrix.precision['gap'])


if __name__ == '__main__':
  unittest.main()
