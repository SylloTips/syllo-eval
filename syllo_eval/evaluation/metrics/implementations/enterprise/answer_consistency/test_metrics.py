import asyncio
import unittest
from datetime import timedelta

from pydantic import ValidationError

from syllo_eval.evaluation.metrics.implementations.enterprise.answer_consistency import (
  AnswerConsistencyJudgeMetric,
  AnswerEquivalencePayload,
)
from syllo_eval.evaluation.metrics.test_support import Judge, span
from syllo_eval.model import MetricComputationStatus, MetricTargetingMode, Span
from syllo_eval.trace_semantics import Answer


def _run(trace_id: str, answer: str | None, request: str | None = 'When does my order ship?', offset: int = 0) -> Span:
  root = span(answer=None if answer is None else Answer(text=answer))
  root.external_id = f'{trace_id}-root-{offset}'
  root.trace_id = trace_id
  root.span_type = 'agent_root'
  root.start_time += timedelta(seconds=offset)
  root.semantics.request = request
  return root


def _verdict(equivalent: bool) -> dict[str, object]:
  return {'score': 1.0 if equivalent else 0.0, 'reasoning': 'same' if equivalent else 'different'}


class AnswerConsistencyTest(unittest.IsolatedAsyncioTestCase):
  async def test_every_pair_of_runs_is_judged_once_and_the_score_is_the_equivalent_share(self) -> None:
    judge = Judge(_verdict(True), _verdict(False), _verdict(False))
    metric = AnswerConsistencyJudgeMetric(judge_client=judge)
    runs = [_run('t1', 'It ships on Tuesday.'), _run('t2', 'Tuesday.'), _run('t3', 'It ships on Friday.')]

    result = await metric.compute(runs, {})

    self.assertEqual(metric.targeting_mode, MetricTargetingMode.GROUP)
    self.assertEqual(metric.target_span_types, ('agent_root',))
    self.assertEqual(metric.ground_truth_keys, ())
    self.assertEqual(result.status, MetricComputationStatus.COMPLETED)
    self.assertEqual(result.score, 1 / 3)
    self.assertEqual(result.reasoning, 'Equivalent answer pairs: 1 of 3.')
    assert result.metadata is not None
    self.assertEqual(result.metadata['answers'], 3)
    self.assertEqual(result.metadata['score_ratio'], {'numerator': 1, 'denominator': 3})
    self.assertEqual(
      result.metadata['pairs'],
      [
        {'trace_ids': ['t1', 't2'], 'equivalent': True},
        {'trace_ids': ['t1', 't3'], 'equivalent': False},
        {'trace_ids': ['t2', 't3'], 'equivalent': False},
      ],
    )
    self.assertEqual(result.metadata['judge_calls'], 3)
    self.assertEqual(result.metadata['judge_usage'], {'input_tokens': 6, 'output_tokens': 3, 'total_tokens': 9})
    self.assertEqual(
      result.raw_output,
      {
        'pairs': [
          {'trace_ids': ['t1', 't2'], 'equivalent': True, 'reasoning': 'same'},
          {'trace_ids': ['t1', 't3'], 'equivalent': False, 'reasoning': 'different'},
          {'trace_ids': ['t2', 't3'], 'equivalent': False, 'reasoning': 'different'},
        ]
      },
    )
    self.assertEqual(
      [request.user_prompt for request in judge.requests],
      [
        'Compare the two answers to the question.\n\nQuestion:\nWhen does my order ship?\n\n'
        f'Answer A:\n{first}\n\nAnswer B:\n{second}'
        for first, second in (
          ('It ships on Tuesday.', 'Tuesday.'),
          ('It ships on Tuesday.', 'It ships on Friday.'),
          ('Tuesday.', 'It ships on Friday.'),
        )
      ],
    )
    self.assertEqual({request.system_prompt for request in judge.requests}, {metric.build_system_prompt()})
    self.assertTrue(all(request.response_model is AnswerEquivalencePayload for request in judge.requests))

  async def test_runs_without_an_answer_are_left_out_but_an_empty_answer_is_compared(self) -> None:
    judge = Judge(_verdict(False))
    metric = AnswerConsistencyJudgeMetric(judge_client=judge)

    result = await metric.compute([_run('t1', 'Tuesday.'), _run('t2', None), _run('t3', '')], {})

    self.assertEqual(result.score, 0.0)
    assert result.metadata is not None
    self.assertEqual(result.metadata['answers'], 2)
    self.assertEqual(result.metadata['score_ratio'], {'numerator': 0, 'denominator': 1})
    self.assertEqual(result.metadata['pairs'], [{'trace_ids': ['t1', 't3'], 'equivalent': False}])
    self.assertTrue(judge.requests[0].user_prompt.endswith('Answer A:\nTuesday.\n\nAnswer B:\n<empty>'))

  async def test_fewer_than_two_answers_are_skipped_without_a_judge_call(self) -> None:
    judge = Judge()
    metric = AnswerConsistencyJudgeMetric(judge_client=judge)

    for runs, answers in (([_run('t1', 'Tuesday.'), _run('t2', None)], 1), ([_run('t1', 'Tuesday.')], 1), ([], 0)):
      with self.subTest(runs=len(runs)):
        result = await metric.compute(runs, {})
        self.assertEqual(result.status, MetricComputationStatus.SKIPPED)
        self.assertIsNone(result.score)
        self.assertEqual(result.error_message, 'Fewer than two runs provide an answer to compare.')
        self.assertEqual(result.metadata, {'answers': answers})
    self.assertEqual(judge.requests, [])

  async def test_a_run_with_several_answers_skips_the_sample(self) -> None:
    judge = Judge()
    metric = AnswerConsistencyJudgeMetric(judge_client=judge)
    runs = [_run('t1', 'Tuesday.'), _run('t1', 'Friday.', offset=1), _run('t2', 'Tuesday.')]

    result = await metric.compute(runs, {})

    self.assertEqual(result.status, MetricComputationStatus.SKIPPED)
    self.assertEqual(
      result.error_message, 'A run has several answers: its trace has more than one agent_root span with an answer.'
    )
    self.assertEqual(judge.requests, [])

  async def test_a_root_span_without_an_answer_does_not_count_as_a_second_answer(self) -> None:
    judge = Judge(_verdict(True))
    metric = AnswerConsistencyJudgeMetric(judge_client=judge)

    result = await metric.compute([_run('t1', None), _run('t1', 'Tuesday.', offset=1), _run('t2', 'Tuesday.')], {})

    self.assertEqual(result.score, 1.0)
    self.assertEqual(len(judge.requests), 1)

  async def test_the_question_comes_from_the_first_run_that_records_one(self) -> None:
    judge = Judge(_verdict(True), _verdict(True), _verdict(True))
    metric = AnswerConsistencyJudgeMetric(judge_client=judge)
    runs = [_run('t1', 'A', request=None), _run('t2', 'A', request='  '), _run('t3', 'A', request='Which plan?')]

    await metric.compute(runs, {})
    await AnswerConsistencyJudgeMetric(judge_client=(no_question := Judge(_verdict(True)))).compute(
      [_run('t1', 'A', request=None), _run('t2', 'A', request=None)], {}
    )

    self.assertTrue(all('Question:\nWhich plan?\n\n' in request.user_prompt for request in judge.requests))
    self.assertIn('Question:\n<empty>\n\n', no_question.requests[0].user_prompt)

  async def test_a_judge_failure_fails_the_computation_and_keeps_the_usage(self) -> None:
    class _FailingSecondCall(Judge):
      async def judge(self, request):
        if len(self.requests) == 1:
          self.requests.append(request)
          raise RuntimeError('provider down')
        response = await super().judge(request)
        await asyncio.sleep(0)
        return response

    judge = _FailingSecondCall(_verdict(True), _verdict(True))
    metric = AnswerConsistencyJudgeMetric(judge_client=judge)

    result = await metric.compute([_run('t1', 'A'), _run('t2', 'A'), _run('t3', 'A')], {})

    self.assertEqual(result.status, MetricComputationStatus.FAILED)
    self.assertIsNone(result.score)
    self.assertEqual(result.error_message, 'provider down')
    assert result.metadata is not None
    self.assertEqual(result.metadata['failure'], 'provider')
    self.assertEqual(result.metadata['answers'], 3)
    self.assertEqual(result.metadata['judge_failed_calls'], 1)
    self.assertGreaterEqual(result.metadata['judge_calls'], 2)

  def test_the_judgment_must_be_binary(self) -> None:
    for score in (0.0, 1.0):
      self.assertEqual(AnswerEquivalencePayload.model_validate({'score': score, 'reasoning': 'r'}).score, score)
    for score in (0.5, -1.0, 2.0):
      with self.subTest(score=score), self.assertRaises(ValidationError):
        AnswerEquivalencePayload.model_validate({'score': score, 'reasoning': 'r'})

  def test_the_rubric_addition_closes_the_system_prompt(self) -> None:
    plain = AnswerConsistencyJudgeMetric(judge_client=Judge()).build_system_prompt()
    stricter = AnswerConsistencyJudgeMetric(judge_client=Judge(), rubric_addition='Units must match.')

    self.assertTrue(plain.startswith('You compare two answers that an agent gave to the same question'))
    self.assertIn('You check consistency, not correctness', plain)
    self.assertNotIn('$', plain)
    self.assertEqual(
      stricter.build_system_prompt(),
      f'{plain}\n\nAdditional requirements (they apply on top of the criteria above and can only make your judgment '
      'stricter, never more lenient):\nUnits must match.',
    )


if __name__ == '__main__':
  unittest.main()
