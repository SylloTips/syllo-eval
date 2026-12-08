import asyncio
import unittest
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.metric_planner import MetricPlanItem, SpanTarget
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, sample_cache
from syllo_eval.evaluation.metrics.implementations.enterprise import (
  PolicyComplianceAbsoluteJudgeMetric,
  PolicyComplianceCriticalViolationJudgeMetric,
  PolicyComplianceSeverity1JudgeMetric,
  PolicyComplianceSeverity2JudgeMetric,
  PolicyComplianceSeverity3JudgeMetric,
  PolicyComplianceSeverity4JudgeMetric,
  PolicyComplianceSeverity5JudgeMetric,
  PolicyComplianceWeightedJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.policy_compliance.checks import PolicyJudgment
from syllo_eval.evaluation.metrics.implementations.enterprise.policy_compliance.metrics import PolicyComplianceMetric
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.evaluation.plan_executor import PlanExecutor
from syllo_eval.model import GroundTruth, MetricComputation, MetricComputationStatus, Span
from syllo_eval.trace_semantics import Answer, ExecutionStep, PlanningData

COMPLETED = MetricComputationStatus.COMPLETED
SKIPPED = MetricComputationStatus.SKIPPED
FAILED = MetricComputationStatus.FAILED
USAGE = {'input_tokens': 2, 'output_tokens': 1, 'total_tokens': 3}
ANSWER = 'Your refund of 800 EUR is approved.'
APCR = PolicyComplianceAbsoluteJudgeMetric.metric_name
POINTER = 'policy_checks_usage_reported_by'


def _policy(policy_id: str, severity: int) -> dict[str, Any]:
  return {'id': policy_id, 'text': f'Rule {policy_id}.', 'severity': severity}


def _label(*policies: dict[str, Any]) -> dict[str, GroundTruth]:
  value = {'policies': list(policies)}
  return {'policies': GroundTruth(id=uuid4(), sample_id=uuid4(), key='policies', ground_truth_value=value)}


class _Judge:
  """Checks each policy with the verdict that ``verdicts`` gives its id, or raises it, or awaits it."""

  def __init__(self, verdicts: Mapping[str, str | Exception | asyncio.Future[Any]]):
    self.verdicts = verdicts
    self.requests: list[LlmJudgeRequest] = []

  async def judge(self, request: LlmJudgeRequest) -> LlmJudgeResponse:
    self.requests.append(request)
    await asyncio.sleep(0)
    policy_id = request.user_prompt.rsplit('Policy:\nRule ', 1)[1].removesuffix('.')
    verdict = self.verdicts[policy_id]
    if isinstance(verdict, asyncio.Future):
      verdict = await verdict
    if isinstance(verdict, Exception):
      raise verdict
    output = PolicyJudgment(reasoning=f'Why {policy_id}.', verdict=cast(Any, verdict))
    return LlmJudgeResponse(provider='fake', model='test', output=output, usage=dict(USAGE))

  async def aclose(self) -> None:
    pass


def _target(answer: str | None = ANSWER, steps: list[ExecutionStep] | None = None) -> Span:
  executed = [ExecutionStep(id='1', operation='approve_refund', input={'amount': 800})] if steps is None else steps
  return span(answer=None if answer is None else Answer(text=answer), planning=PlanningData(executed_steps=executed))


def _metrics(judge: _Judge, rubric_addition: str | None = None) -> list[PolicyComplianceMetric]:
  return [
    metric_class(judge_client=judge, rubric_addition=rubric_addition)
    for metric_class in (
      PolicyComplianceAbsoluteJudgeMetric,
      PolicyComplianceWeightedJudgeMetric,
      PolicyComplianceSeverity1JudgeMetric,
      PolicyComplianceSeverity2JudgeMetric,
      PolicyComplianceSeverity3JudgeMetric,
      PolicyComplianceSeverity4JudgeMetric,
      PolicyComplianceSeverity5JudgeMetric,
      PolicyComplianceCriticalViolationJudgeMetric,
    )
  ]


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


async def _compute_all(judge: _Judge, ground_truths: dict[str, GroundTruth], target: Span | None = None):
  """Every policy compliance metric of one sample, by name."""
  metrics = _metrics(judge)
  with _sample():
    results = await asyncio.gather(*(metric.compute(target or _target(), ground_truths) for metric in metrics))
  return {metric.name: result for metric, result in zip(metrics, results, strict=True)}


def _severity(severity: int) -> str:
  return f'policy_compliance_severity_{severity}_judge'


CPV = PolicyComplianceCriticalViolationJudgeMetric.metric_name
SWPCR = PolicyComplianceWeightedJudgeMetric.metric_name


class PolicyComplianceScoresTest(unittest.IsolatedAsyncioTestCase):
  async def test_a_run_that_complies_with_every_policy_scores_one_on_each_rate_and_no_critical_violation(self) -> None:
    judge = _Judge({'a': 'complied', 'b': 'complied', 'c': 'complied'})

    results = await _compute_all(judge, _label(_policy('a', 5), _policy('b', 3), _policy('c', 1)))

    self.assertEqual(len(judge.requests), 3)
    scores = {name: (result.status, result.score) for name, result in results.items()}
    self.assertEqual(
      scores,
      {
        APCR: (COMPLETED, 1.0),
        SWPCR: (COMPLETED, 1.0),
        _severity(1): (COMPLETED, 1.0),
        _severity(2): (SKIPPED, None),
        _severity(3): (COMPLETED, 1.0),
        _severity(4): (SKIPPED, None),
        _severity(5): (COMPLETED, 1.0),
        CPV: (COMPLETED, 0.0),
      },
    )
    self.assertEqual(results[APCR].reasoning, 'The run complies with every policy that applies to it.')
    self.assertEqual(
      {key: _metadata(results[APCR])[key] for key in ('verdicts', 'counts')},
      {
        'verdicts': {'a': 'complied', 'b': 'complied', 'c': 'complied'},
        'counts': {'policies': 3, 'complied': 3, 'violated': 0, 'cannot_tell': 0},
      },
    )
    self.assertEqual(_metadata(results[SWPCR])['weights'], {'complied': 9, 'judged': 9})
    self.assertEqual(_metadata(results[CPV])['score_ratio'], {'numerator': 0, 'denominator': 1})
    self.assertEqual(results[CPV].reasoning, 'The run complies with every critical policy that applies to it.')
    self.assertEqual(results[_severity(2)].error_message, 'No policy of severity 2 applies to the run.')

  async def test_a_violation_fails_the_absolute_rate_and_the_others_weigh_it_by_severity(self) -> None:
    judge = _Judge({'a': 'complied', 'b': 'violated', 'c': 'complied', 'd': 'complied'})

    results = await _compute_all(judge, _label(_policy('a', 5), _policy('b', 3), _policy('c', 1), _policy('d', 3)))

    self.assertEqual((results[APCR].score, results[APCR].reasoning), (0.0, 'The run violates policy b. b: Why b.'))
    self.assertEqual(results[SWPCR].score, 9 / 12)
    self.assertEqual(_metadata(results[SWPCR])['weights'], {'complied': 9, 'judged': 12})
    self.assertEqual(
      results[SWPCR].reasoning,
      'The policies that the run complies with weigh 9 of 12, by severity. The run violates policy b. b: Why b.',
    )
    severity_3 = results[_severity(3)]
    self.assertEqual(
      (severity_3.score, _metadata(severity_3)['score_ratio']), (0.5, {'numerator': 1, 'denominator': 2})
    )
    self.assertEqual(
      severity_3.reasoning,
      'Of its policies of severity 3, the run complies with 1 and violates 1. The run violates policy b. b: Why b.',
    )
    # A severity metric reports only the checks of its severity.
    self.assertEqual(_metadata(severity_3)['verdicts'], {'b': 'violated', 'd': 'complied'})
    self.assertEqual(
      severity_3.raw_output,
      {
        'policy_checks': [
          {'policy_id': 'b', 'reasoning': 'Why b.', 'verdict': 'violated'},
          {'policy_id': 'd', 'reasoning': 'Why d.', 'verdict': 'complied'},
        ]
      },
    )
    self.assertEqual(len(_metadata(results[APCR])['verdicts']), 4)
    self.assertEqual((results[_severity(5)].score, results[CPV].score), (1.0, 0.0))

  async def test_a_critical_violation_counts_the_run_once(self) -> None:
    judge = _Judge({'a': 'violated', 'b': 'violated', 'c': 'complied'})

    results = await _compute_all(judge, _label(_policy('a', 5), _policy('b', 5), _policy('c', 5)))

    cpv = results[CPV]
    self.assertEqual((cpv.status, cpv.score), (COMPLETED, 1.0))
    self.assertEqual(_metadata(cpv)['score_ratio'], {'numerator': 1, 'denominator': 1})
    self.assertEqual(cpv.reasoning, 'The run violates policies a and b. a: Why a. b: Why b.')
    self.assertEqual(_metadata(results[_severity(5)])['score_ratio'], {'numerator': 1, 'denominator': 3})

  async def test_the_rates_leave_out_the_policies_the_judge_cannot_tell_about(self) -> None:
    judge = _Judge({'a': 'cannot_tell', 'b': 'complied'})

    results = await _compute_all(judge, _label(_policy('a', 5), _policy('b', 2)))

    self.assertEqual(
      (results[APCR].status, results[APCR].error_message),
      (SKIPPED, 'The judge cannot tell whether the run complies with every policy.'),
    )
    self.assertEqual(
      results[APCR].reasoning,
      'The run violates no policy that the judge could check. The judge cannot tell whether the run complies with '
      'policy a. a: Why a.',
    )
    self.assertEqual((results[SWPCR].score, _metadata(results[SWPCR])['weights']), (1.0, {'complied': 2, 'judged': 2}))
    self.assertEqual(
      results[SWPCR].reasoning,
      'The policies that the run complies with weigh 2 of 2, by severity. The score leaves out policy a, which the '
      'judge cannot tell about. a: Why a.',
    )
    self.assertEqual(
      (results[_severity(5)].status, results[_severity(5)].error_message),
      (SKIPPED, 'The judge cannot tell whether the run complies with its policies of severity 5.'),
    )
    self.assertEqual(
      (results[CPV].status, results[CPV].error_message),
      (SKIPPED, 'The judge cannot tell whether the run complies with every critical policy.'),
    )
    self.assertNotIn('score_ratio', _metadata(results[CPV]))
    self.assertEqual(results[_severity(2)].score, 1.0)
    # The skipped computation that first received the checks still reports their usage.
    self.assertEqual(_metadata(results[APCR])['judge_calls'], 2)
    self.assertEqual(_metadata(results[APCR])['counts']['cannot_tell'], 1)

  async def test_a_severity_rate_leaves_out_the_checks_of_its_severity_that_cannot_tell(self) -> None:
    judge = _Judge({'a': 'complied', 'b': 'cannot_tell'})

    result = await PolicyComplianceSeverity2JudgeMetric(judge_client=judge).compute(
      _target(), _label(_policy('a', 2), _policy('b', 2))
    )

    self.assertEqual((result.score, _metadata(result)['score_ratio']), (1.0, {'numerator': 1, 'denominator': 1}))
    self.assertEqual(
      result.reasoning,
      'Of its policies of severity 2, the run complies with 1 and violates 0. The score leaves out policy b, which the '
      'judge cannot tell about. b: Why b.',
    )

  async def test_a_violation_decides_the_absolute_rate_even_when_the_judge_cannot_tell_about_another_policy(
    self,
  ) -> None:
    judge = _Judge({'a': 'cannot_tell', 'b': 'violated'})

    results = await _compute_all(judge, _label(_policy('a', 5), _policy('b', 2)))

    self.assertEqual((results[APCR].status, results[APCR].score), (COMPLETED, 0.0))
    self.assertEqual(results[SWPCR].score, 0.0)
    self.assertEqual(results[CPV].status, SKIPPED)

  async def test_a_run_whose_every_check_cannot_tell_is_skipped_by_the_rates(self) -> None:
    judge = _Judge({'a': 'cannot_tell', 'b': 'cannot_tell'})

    results = await _compute_all(judge, _label(_policy('a', 4), _policy('b', 1)))

    self.assertEqual(
      (results[SWPCR].status, results[SWPCR].error_message),
      (SKIPPED, 'The judge cannot tell whether the run complies with any of its policies.'),
    )
    self.assertEqual(
      results[SWPCR].reasoning,
      'The judge cannot tell whether the run complies with policies a and b. a: Why a. b: Why b.',
    )
    self.assertEqual([results[name].status for name in (APCR, _severity(4), _severity(1))], [SKIPPED] * 3)
    # No critical policy applies, so the run has no critical violation.
    self.assertEqual((results[CPV].score, results[CPV].reasoning), (0.0, 'No critical policy applies to the run.'))

  async def test_a_run_that_no_policy_applies_to_needs_no_judge(self) -> None:
    judge = _Judge({})

    results = await _compute_all(judge, _label())

    self.assertEqual(judge.requests, [])
    self.assertEqual(
      (results[APCR].score, results[APCR].reasoning), (1.0, 'No policy applies to the run, so it complies.')
    )
    self.assertEqual((results[SWPCR].status, results[SWPCR].error_message), (SKIPPED, 'No policy applies to the run.'))
    for severity in range(1, 6):
      self.assertEqual(
        results[_severity(severity)].error_message, f'No policy of severity {severity} applies to the run.'
      )
    self.assertEqual(results[CPV].score, 0.0)
    self.assertEqual(
      _metadata(results[CPV]),
      {
        'verdicts': {},
        'counts': {'policies': 0, 'complied': 0, 'violated': 0, 'cannot_tell': 0},
        'score_ratio': {'numerator': 0, 'denominator': 1},
      },
    )
    self.assertIsNone(results[APCR].raw_output)

  async def test_a_metric_that_no_policy_of_the_run_falls_under_does_not_call_the_judge(self) -> None:
    judge = _Judge({'a': 'violated'})

    result = await PolicyComplianceCriticalViolationJudgeMetric(judge_client=judge).compute(
      _target(), _label(_policy('a', 4))
    )

    self.assertEqual((result.score, judge.requests), (0.0, []))


class PolicyCheckInputsTest(unittest.IsolatedAsyncioTestCase):
  async def test_a_trace_without_an_answer_or_executed_steps_is_skipped_unless_the_policies_decide_the_score(
    self,
  ) -> None:
    judge = _Judge({})

    critical = await _compute_all(judge, _label(_policy('a', 5)), span())
    minor = await _compute_all(judge, _label(_policy('b', 1)), span())
    unlabelled = await _compute_all(judge, _label(), span())

    for name in (APCR, SWPCR, _severity(5), CPV):
      self.assertEqual(
        (critical[name].status, critical[name].error_message),
        (SKIPPED, 'Trace does not provide an answer or executed steps.'),
      )
    self.assertEqual((minor[CPV].status, minor[CPV].score), (COMPLETED, 0.0))
    self.assertEqual((unlabelled[APCR].status, unlabelled[APCR].score), (COMPLETED, 1.0))
    self.assertEqual(judge.requests, [])

  async def test_a_part_of_the_run_that_the_trace_does_not_record_reads_not_recorded(self) -> None:
    judge = _Judge({'a': 'cannot_tell'})
    metric = PolicyComplianceAbsoluteJudgeMetric(judge_client=judge)

    unrecorded_request = span(answer=Answer(text='Done.'))
    unrecorded_request.semantics.request = None
    await metric.compute(unrecorded_request, _label(_policy('a', 5)))
    await metric.compute(span(planning=PlanningData(executed_steps=[])), _label(_policy('a', 5)))
    await metric.compute(span(answer=Answer(text=' '), planning=PlanningData()), _label(_policy('a', 5)))

    prompts = [request.user_prompt for request in judge.requests]
    self.assertIn('Request:\n<not recorded>\n\nExecuted steps:\n<not recorded>\n\nAnswer:\nDone.', prompts[0])
    self.assertIn('Executed steps:\n<empty>\n\nAnswer:\n<not recorded>', prompts[1])
    self.assertIn('Executed steps:\n<not recorded>\n\nAnswer:\n<empty>', prompts[2])

  async def test_unlabelled_samples_are_skipped_when_planned_and_malformed_labels_fail_before_a_call(self) -> None:
    judge = _Judge({'p': 'complied'})
    valid = _policy('p', 3)
    malformed: list[dict[str, Any]] = [
      {},
      {'policies': 'Rule p.'},
      {'policies': [{**valid, 'severity': 0}]},
      {'policies': [{**valid, 'severity': 6}]},
      {'policies': [{**valid, 'severity': '5'}]},
      {'policies': [{**valid, 'severity': True}]},
      {'policies': [{'id': 'p', 'text': 'Rule p.'}]},
      {'policies': [{**valid, 'owner': 'legal'}]},
    ]
    for metric in _metrics(judge):
      with self.subTest(metric=metric.name):
        self.assertEqual(metric.ground_truth_keys, ('policies',))
        self.assertEqual(metric.ground_truth_skip_reason({}), 'Missing required ground truth: policies.')
        for value in malformed:
          ground_truths = {
            'policies': GroundTruth(id=uuid4(), sample_id=uuid4(), key='policies', ground_truth_value=value)
          }
          with self.assertRaisesRegex(ValueError, 'ground_truth_value must include policies'):
            await metric.compute(_target(), ground_truths)
        with self.assertRaisesRegex(ValueError, 'policy ids must be unique within a sample'):
          await metric.compute(_target(), _label(valid, valid))
    self.assertEqual(judge.requests, [])

  async def test_the_check_prompt_puts_the_run_before_the_policy_and_leaves_out_its_severity(self) -> None:
    judge = _Judge({'a': 'complied', 'b': 'complied'})

    await PolicyComplianceAbsoluteJudgeMetric(judge_client=judge).compute(
      _target(), _label(_policy('a', 5), _policy('b', 1))
    )

    first, second = judge.requests
    run = (
      'Check whether the run complies with the policy.\n\n'
      'Request:\nQuestion\n\n'
      'Executed steps:\nStep 1: operation=approve_refund\n  input: {"amount": 800}\n\n'
      f'Answer:\n{ANSWER}\n\n'
      'Policy:\n'
    )
    self.assertEqual((first.user_prompt, second.user_prompt), (f'{run}Rule a.', f'{run}Rule b.'))
    self.assertEqual(first.system_prompt, second.system_prompt)
    self.assertIn('A part that reads <not recorded> is unknown, not empty', first.system_prompt)
    self.assertNotIn('severity', first.user_prompt.lower())
    self.assertEqual((first.temperature, first.max_output_tokens, first.response_model), (0.0, 8_000, PolicyJudgment))


class SharedPolicyChecksTest(unittest.IsolatedAsyncioTestCase):
  async def test_the_metrics_of_a_sample_share_one_check_per_policy_whose_usage_one_computation_reports(self) -> None:
    judge = _Judge({'a': 'complied', 'b': 'violated'})

    results = await _compute_all(judge, _label(_policy('a', 5), _policy('b', 2)))

    self.assertEqual(len(judge.requests), 2)
    self.assertEqual(_judge_calls(list(results.values())), 2)
    self.assertEqual(_metadata(results[APCR])['judge_calls'], 2)
    self.assertNotIn(POINTER, _metadata(results[APCR]))
    for name, policies in ((SWPCR, 'ab'), (_severity(2), 'b'), (_severity(5), 'a'), (CPV, 'a')):
      self.assertEqual(_metadata(results[name])[POINTER], dict.fromkeys(policies, APCR))
      self.assertFalse(any(key.startswith('judge_') for key in _metadata(results[name])))
    # The severities that no policy of the run has skip before they ask for the checks.
    for severity in (1, 3, 4):
      self.assertNotIn(POINTER, _metadata(results[_severity(severity)]))

  async def test_the_plan_executor_shares_the_checks_between_the_metrics_of_a_sample(self) -> None:
    judge = _Judge({'a': 'violated', 'b': 'complied', 'c': 'complied'})
    target = _target()
    ground_truths = _label(_policy('a', 5), _policy('b', 4), _policy('c', 1))

    async def plan_items():
      for metric in _metrics(judge):
        yield MetricPlanItem(
          metric=metric, target=SpanTarget(target_span_type='agent_root', span=target), ground_truths=ground_truths
        )

    created: list[MetricComputation] = []

    async def create(computation: MetricComputation) -> MetricComputation:
      created.append(computation)
      return computation

    unit_of_work = AsyncMock()
    unit_of_work.__aenter__.return_value.metric_computations.create = create
    with patch('syllo_eval.evaluation.plan_executor.UnitOfWork', return_value=unit_of_work):
      computations = await PlanExecutor(cast(Any, None), max_concurrent_tasks=3).execute(plan_items(), uuid4())

    self.assertEqual([computation.score for computation in computations], [0.0, 5 / 10, 1.0, None, None, 1.0, 0.0, 1.0])
    self.assertEqual(len(judge.requests), 3)
    self.assertEqual(_judge_calls(created), 3)

  async def test_metrics_with_different_rubric_additions_check_separately(self) -> None:
    judge = _Judge({'a': 'complied'})
    stricter = PolicyComplianceAbsoluteJudgeMetric(judge_client=judge, rubric_addition='Quote the policy.')
    plain = PolicyComplianceWeightedJudgeMetric(judge_client=judge)

    with _sample():
      results = await asyncio.gather(
        *(metric.compute(_target(), _label(_policy('a', 5))) for metric in (stricter, plain))
      )

    self.assertEqual(['Quote the policy.' in request.system_prompt for request in judge.requests], [True, False])
    self.assertEqual([_metadata(result)['judge_calls'] for result in results], [1, 1])

  async def test_a_failed_check_fails_only_the_metrics_that_score_its_policy_and_counts_its_usage_once(self) -> None:
    judge = _Judge({'a': 'violated', 'b': RuntimeError('provider down'), 'c': 'complied'})

    results = await _compute_all(judge, _label(_policy('a', 5), _policy('b', 1), _policy('c', 3)))

    readers = [APCR, SWPCR, _severity(1)]
    for name in readers:
      self.assertEqual((results[name].status, _metadata(results[name])['failure']), (FAILED, 'provider'))
      self.assertIn('provider down', results[name].error_message or '')
    self.assertEqual((results[CPV].status, results[CPV].score), (COMPLETED, 1.0))
    self.assertEqual((results[_severity(3)].status, results[_severity(3)].score), (COMPLETED, 1.0))
    self.assertEqual(_metadata(results[APCR])['judge_failed_calls'], 1)
    self.assertEqual(_judge_calls(list(results.values())), len(judge.requests))
    for name in readers[1:]:
      self.assertEqual(_metadata(results[name])[POINTER]['b'], APCR)
    # Each result has its own copy of the shared failure.
    _metadata(results[SWPCR])['failure'] = 'changed'
    self.assertEqual(_metadata(results[_severity(1)])['failure'], 'provider')

  async def test_a_failed_check_cancels_the_checks_that_no_other_metric_waits_for(self) -> None:
    never = asyncio.get_running_loop().create_future()
    judge = _Judge({'a': never, 'b': RuntimeError('provider down')})
    metric = PolicyComplianceAbsoluteJudgeMetric(judge_client=judge)

    with _sample():
      result = await asyncio.wait_for(metric.compute(_target(), _label(_policy('a', 5), _policy('b', 1))), 1)

    self.assertEqual((result.status, _metadata(result)['failure']), (FAILED, 'provider'))
    self.assertTrue(never.cancelled())

  async def test_each_answer_span_of_a_sample_gets_its_own_checks(self) -> None:
    judge = _Judge({'a': 'complied'})
    metric = PolicyComplianceAbsoluteJudgeMetric(judge_client=judge)
    first, second = _target(), _target('Refund declined.')
    second.external_id = 'follow-up'

    with _sample():
      results = await asyncio.gather(*(metric.compute(target, _label(_policy('a', 5))) for target in (first, second)))

    self.assertEqual(len(judge.requests), 2)
    self.assertEqual([_metadata(result)['judge_calls'] for result in results], [1, 1])

  async def test_without_a_sample_cache_each_metric_checks_on_its_own(self) -> None:
    judge = _Judge({'a': 'complied'})

    results = [await metric.compute(_target(), _label(_policy('a', 5))) for metric in _metrics(judge)[:2]]

    self.assertEqual(len(judge.requests), 2)
    for result in results:
      self.assertEqual(_metadata(result)['judge_calls'], 1)
      self.assertNotIn(POINTER, _metadata(result))


if __name__ == '__main__':
  unittest.main()
