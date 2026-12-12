import asyncio
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, sample_cache
from syllo_eval.evaluation.metrics.implementations.enterprise import (
  ConflictReportingPrecisionContextJudgeMetric,
  ConflictReportingPrecisionJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_actions import AnswerActions
from syllo_eval.evaluation.metrics.implementations.enterprise.conflict_reporting.metrics import ConflictVerification
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.model import GroundTruth, GroundTruthKey, MetricComputationStatus, Span
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult

COMPLETED = MetricComputationStatus.COMPLETED
SKIPPED = MetricComputationStatus.SKIPPED
FAILED = MetricComputationStatus.FAILED
USAGE = {'input_tokens': 2, 'output_tokens': 1, 'total_tokens': 3}
ANSWER = 'The refund policy says 14 days, but the returns guide says 30 days [1].'
POLICY = RetrievalItem(id='policy#1', title='Refund policy', content='Refunds are issued within 14 days.')
GUIDE = RetrievalItem(id='guide#4', title='Returns guide', content='Refunds are issued within 30 days.')
CONFLICT = {
  'reasoning': 'It says the two documents disagree.',
  'reports_conflict': True,
  'reports_gap': False,
  'abstains': False,
  'answers_question': True,
}
NO_CONFLICT = {
  'reasoning': 'It gives one period.',
  'reports_conflict': False,
  'reports_gap': False,
  'abstains': False,
  'answers_question': True,
}
EXPECTED_ACTION = GroundTruthKey.EXPECTED_ACTION.value


def _verification(*items: int, reasoning: str = 'Item 1 says 14 days and item 2 says 30 days.') -> dict[str, Any]:
  return {'reasoning': reasoning, 'conflicting_items': list(items)}


class _Judge:
  """Answers the detection with ``actions`` and the context check with ``verification``; either can be an exception."""

  def __init__(self, actions: dict[str, Any], verification: dict[str, Any] | Exception | None = None):
    self.actions = actions
    self.verification = verification if verification is not None else _verification(1, 2)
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


def _expected(action: str) -> GroundTruth:
  return GroundTruth(id=uuid4(), sample_id=uuid4(), key=EXPECTED_ACTION, ground_truth_value={'expected_action': action})


def _target(retrieval: list[RetrievalResult] | None = None) -> Span:
  if retrieval is None:
    retrieval = [RetrievalResult(kind='snippet', items=[POLICY, GUIDE])]
  return span(answer=Answer(text=ANSWER, citations=['guide#4']), retrieval=retrieval)


def _metadata(result: MetricComputationResult) -> dict[str, Any]:
  assert result.metadata is not None
  return result.metadata


@contextmanager
def _sample() -> Iterator[None]:
  token = sample_cache.set({})
  try:
    yield
  finally:
    sample_cache.reset(token)


class ConflictReportingPrecisionContextTest(unittest.IsolatedAsyncioTestCase):
  async def test_a_reported_conflict_that_the_context_holds_scores_one(self) -> None:
    judge = _Judge(CONFLICT, _verification(2, 1, 2))

    result = await ConflictReportingPrecisionContextJudgeMetric(judge_client=judge).compute(_target(), {})

    self.assertEqual((result.status, result.score), (COMPLETED, 1.0))
    self.assertEqual(
      result.reasoning,
      'The retrieved context holds the conflict that the answer reports. Item 1 says 14 days and item 2 says 30 days.',
    )
    metadata = _metadata(result)
    self.assertEqual(metadata['conflicting_retrieved_ids'], ['policy#1', 'guide#4'])
    self.assertEqual((metadata['reports_conflict'], metadata['counts']), (True, {'context_items': 2}))
    self.assertEqual((metadata['judge_calls'], metadata['judge_usage']['total_tokens']), (2, 6))
    self.assertEqual(result.raw_output, {'answer_actions': CONFLICT, 'conflict_verification': _verification(2, 1, 2)})

  async def test_a_reported_conflict_that_the_context_does_not_hold_scores_zero(self) -> None:
    judge = _Judge(CONFLICT, _verification(reasoning='Both items say 14 days.'))

    result = await ConflictReportingPrecisionContextJudgeMetric(judge_client=judge).compute(_target(), {})

    self.assertEqual((result.status, result.score), (COMPLETED, 0.0))
    self.assertEqual(
      result.reasoning,
      'The retrieved context does not hold the conflict that the answer reports. Both items say 14 days.',
    )
    self.assertEqual(_metadata(result)['conflicting_retrieved_ids'], [])

  async def test_an_answer_that_reports_no_conflict_is_skipped_after_the_detection(self) -> None:
    judge = _Judge(NO_CONFLICT)

    result = await ConflictReportingPrecisionContextJudgeMetric(judge_client=judge).compute(_target(), {})

    self.assertEqual((result.status, result.error_message), (SKIPPED, 'The answer reports no conflict.'))
    self.assertEqual((len(judge.of(AnswerActions)), len(judge.of(ConflictVerification))), (1, 0))
    self.assertEqual(_metadata(result)['judge_calls'], 1)

  async def test_an_observed_empty_context_holds_no_conflict_without_a_check(self) -> None:
    judge = _Judge(CONFLICT)

    result = await ConflictReportingPrecisionContextJudgeMetric(judge_client=judge).compute(
      _target([RetrievalResult(kind='document', stage='retrieved', ranked=False)]), {}
    )

    self.assertEqual((result.status, result.score), (COMPLETED, 0.0))
    self.assertEqual(result.reasoning, 'The answer reports a conflict, but the retrieved context is empty.')
    self.assertEqual(len(judge.of(ConflictVerification)), 0)
    self.assertEqual((_metadata(result)['counts'], _metadata(result)['judge_calls']), ({'context_items': 0}, 1))

  async def test_a_span_that_does_not_show_its_whole_context_is_skipped_without_a_call(self) -> None:
    judge = _Judge(CONFLICT)
    metric = ConflictReportingPrecisionContextJudgeMetric(judge_client=judge)
    cases = {
      'Trace does not provide the retrieved context.': [],
      'Retrieval unavailable: search timed out.': [
        RetrievalResult(kind='snippet', items=[POLICY]),
        RetrievalResult(kind='document', availability='unavailable', reason='search timed out'),
      ],
      'Retrieved items do not contain the content required by this metric.': [
        RetrievalResult(kind='snippet', items=[POLICY, RetrievalItem(id='guide#4')])
      ],
    }
    for reason, retrieval in cases.items():
      with self.subTest(reason=reason):
        result = await metric.compute(_target(retrieval), {})
        self.assertEqual((result.status, result.error_message), (SKIPPED, reason))
    self.assertEqual(judge.requests, [])

  async def test_an_item_number_outside_the_context_fails_as_misaligned(self) -> None:
    for items in ((1, 3), (0,)):
      with self.subTest(items=items):
        judge = _Judge(CONFLICT, _verification(*items))

        result = await ConflictReportingPrecisionContextJudgeMetric(judge_client=judge).compute(_target(), {})

        self.assertEqual((result.status, result.score), (FAILED, None))
        self.assertEqual(result.error_message, 'Judge named an item number that is not in the retrieved context.')
        self.assertEqual((_metadata(result)['failure'], _metadata(result)['judge_calls']), ('misaligned', 2))
        self.assertEqual(
          result.raw_output, {'answer_actions': CONFLICT, 'conflict_verification': _verification(*items)}
        )

  async def test_a_failed_check_keeps_the_usage_of_both_calls(self) -> None:
    judge = _Judge(CONFLICT, RuntimeError('provider down'))

    result = await ConflictReportingPrecisionContextJudgeMetric(judge_client=judge).compute(_target(), {})

    self.assertEqual(result.status, FAILED)
    metadata = _metadata(result)
    self.assertEqual((metadata['failure'], metadata['judge_calls'], metadata['judge_failed_calls']), ('provider', 2, 1))
    self.assertEqual(metadata['judge_usage'], USAGE)
    self.assertEqual((metadata['reports_conflict'], metadata['counts']), (True, {'context_items': 2}))

  async def test_a_computation_that_does_not_report_the_detection_counts_only_its_check(self) -> None:
    for verification, status in ((_verification(1, 2), COMPLETED), (RuntimeError('provider down'), FAILED)):
      with self.subTest(status=status):
        judge = _Judge(CONFLICT, verification)
        labelled = ConflictReportingPrecisionJudgeMetric(judge_client=judge)
        context = ConflictReportingPrecisionContextJudgeMetric(judge_client=judge)

        with _sample():
          first = await labelled.compute(_target(), {EXPECTED_ACTION: _expected('conflict')})
          result = await context.compute(_target(), {})

        self.assertEqual(len(judge.of(AnswerActions)), 1)
        self.assertEqual((_metadata(first)['judge_calls'], _metadata(result)['judge_calls']), (1, 1))
        self.assertEqual(result.status, status)
        self.assertEqual(_metadata(result)['action_detection_usage_reported_by'], labelled.name)

  async def test_the_check_numbers_every_item_of_every_available_result_set_once(self) -> None:
    judge = _Judge(CONFLICT, _verification(3))
    retrieval = [
      RetrievalResult(kind='snippet', items=[POLICY]),
      RetrievalResult(kind='document', stage='retrieved', ranked=False, items=[POLICY, GUIDE]),
    ]
    metric = ConflictReportingPrecisionContextJudgeMetric(judge_client=judge, rubric_addition='Only current policies.')

    result = await metric.compute(_target(retrieval), {})

    # The context has two distinct items, so item 3 is outside it.
    self.assertEqual((result.status, _metadata(result)['counts']), (FAILED, {'context_items': 2}))
    (detection,) = judge.of(AnswerActions)
    (check,) = judge.of(ConflictVerification)
    self.assertTrue(
      check.user_prompt.startswith(
        'Check whether the retrieved context holds the conflict that the answer reports.\n\nQuestion:\nQuestion\n\n'
        f'Answer:\n{ANSWER}\n\nRetrieved context:\nItem 1\nretrieved_id: policy#1\n'
      )
    )
    self.assertIn('Item 2\nretrieved_id: guide#4\n', check.user_prompt)
    self.assertNotIn('Item 3', check.user_prompt)
    for request in (detection, check):
      self.assertTrue(request.system_prompt.endswith('Only current policies.'))
    self.assertEqual((check.temperature, check.max_output_tokens), (0.0, 8_000))


if __name__ == '__main__':
  unittest.main()
