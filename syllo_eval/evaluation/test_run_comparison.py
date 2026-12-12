import math
import unittest
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from syllo_eval.evaluation.metrics.implementations.answer.correctness_judge import AnswerCorrectnessJudgeMetric
from syllo_eval.evaluation.metrics.implementations.enterprise.access_and_disclosure import AccessViolationMetric
from syllo_eval.evaluation.metrics.implementations.enterprise.latency import LatencySlaComplianceMetric
from syllo_eval.evaluation.run_comparison import ComparisonNotAllowedError, MetricDefinition, RunData, compare_runs
from syllo_eval.model import (
  Agent,
  Dataset,
  EvaluationRun,
  EvaluationRunSample,
  EvaluationSampleStatus,
  EvaluationStatus,
  MetricComputation,
  MetricComputationStatus,
  MetricTargetingMode,
)

DATASET = Dataset(id=uuid4(), name='dataset')
METRICS: dict[str, MetricDefinition] = {
  'answer_correctness_judge': AnswerCorrectnessJudgeMetric,
  'access_violation': AccessViolationMetric,
}
CONFIG: dict[str, Any] = {
  'plan_snapshot_version': 1,
  'prompt_versions': {'answer_correctness_judge': 'v1'},
  'rubric_additions': {},
  'llm_judge_provider': 'provider',
  'llm_judge_models': ['judge'],
  'sample_trace_timeout_seconds': 60.0,
}


def _run_data(
  samples: Mapping[UUID, str | Mapping[str, float | None]],
  planned: list[UUID] | None = None,
  metrics: list[str] | None = None,
  **config: Any,
) -> RunData:
  run = EvaluationRun(
    id=uuid4(),
    agent_id=uuid4(),
    dataset_id=DATASET.id,
    status=EvaluationStatus.COMPLETED,
    start_time=datetime.now(timezone.utc),
    config={**CONFIG, **config},
  )
  run_samples, computations = [], []
  for sample_id, result in samples.items():
    failed = isinstance(result, str)
    run_sample = EvaluationRunSample(
      id=uuid4(),
      evaluation_run_id=run.id,
      sample_id=sample_id,
      status=EvaluationSampleStatus.FAILED if failed else EvaluationSampleStatus.COMPLETED,
      metadata={'failure_phase': result} if failed else None,
    )
    run_samples.append(run_sample)
    for metric, score in {} if isinstance(result, str) else result.items():
      computations.append(
        MetricComputation(
          id=uuid4(),
          evaluation_run_sample_id=run_sample.id,
          metric=metric,
          targeting_mode=MetricTargetingMode.SINGLE,
          target_span_type='agent_root',
          score=score,
          status=MetricComputationStatus.FAILED if score is None else MetricComputationStatus.COMPLETED,
        )
      )
  return RunData(
    run=run,
    agent=Agent(id=run.agent_id, name='agent', version_tag='v1'),
    dataset=DATASET,
    planned_sample_ids=list(samples) if planned is None else planned,
    metrics=list(METRICS) if metrics is None else metrics,
    samples=run_samples,
    computations=computations,
  )


class RunComparisonTest(unittest.TestCase):
  def test_outcomes_follow_the_states_of_both_runs(self) -> None:
    q = [uuid4() for _ in range(9)]
    correct, wrong = (
      {'answer_correctness_judge': 1.0, 'access_violation': 0.0},
      {
        'answer_correctness_judge': 0.0,
        'access_violation': 1.0,
      },
    )
    reference = _run_data(
      {
        q[0]: correct,
        q[1]: wrong,
        q[2]: correct,
        q[3]: {'answer_correctness_judge': 1.0},
        q[4]: 'agent_call',
        q[5]: {'answer_correctness_judge': None},
        q[6]: 'trace_fetch',
        q[8]: correct,
      },
      planned=q,
      metrics=[*METRICS, 'unknown', 'latency_sla_compliance', 'reference_only'],
    )
    candidate = _run_data(
      {
        q[0]: wrong,
        q[1]: correct,
        q[2]: correct,
        q[3]: 'agent_call',
        q[4]: 'agent_call',
        **dict.fromkeys(q[5:8], correct),
      },
      planned=q[:8],
      metrics=[*METRICS, 'unknown', 'latency_sla_compliance'],
    )
    custom_metric = LatencySlaComplianceMetric(latency_sla_seconds=5.0)

    comparison = compare_runs(reference, candidate, {**METRICS, 'latency_sla_compliance': custom_metric})

    correctness, violation = comparison.metrics
    self.assertEqual((correctness.wins, correctness.losses, correctness.ties), (1, 2, 2))
    self.assertEqual((correctness.regression_rate, correctness.net_improvement), (0.4, -0.2))
    self.assertEqual(correctness.mean_difference, 0.0)
    self.assertEqual(
      correctness.states['reference'],
      {'scored': 4, 'agent_failed': 1, 'scoring_failed': 1, 'sample_failed': 1, 'unprocessed': 1},
    )
    self.assertEqual((violation.wins, violation.losses, violation.ties), (1, 1, 2))
    self.assertEqual(comparison.per_question[0].metrics['access_violation'].outcome, 'loss')
    self.assertEqual(comparison.per_question[3].metrics['answer_correctness_judge'].outcome, 'loss')
    self.assertIsNone(comparison.per_question[7].reference.evaluation_run_sample_id)
    self.assertEqual(comparison.questions.model_dump(), {'paired': 8, 'reference_only': 1, 'candidate_only': 0})
    self.assertEqual(
      comparison.metrics_not_compared,
      {
        'reference_only': 'only_in_reference',
        'unknown': 'unknown_metric',
        'latency_sla_compliance': 'unrecorded_settings',
      },
    )

  def test_rates_are_null_without_decided_questions(self) -> None:
    sample_id = uuid4()
    comparison = compare_runs(
      _run_data({sample_id: {'answer_correctness_judge': math.nan}}),
      _run_data({sample_id: {'answer_correctness_judge': 1.0}}),
      METRICS,
    )

    self.assertEqual(
      [
        (metric.decided, metric.regression_rate, metric.net_improvement, metric.mean_difference)
        for metric in comparison.metrics
      ],
      [(0, None, None, None)] * 2,
    )
    self.assertEqual(comparison.per_question[0].metrics['answer_correctness_judge'].reference_state, 'scoring_failed')

  def test_refuses_runs_scored_differently(self) -> None:
    sample_id = uuid4()
    reference = _run_data({sample_id: {}})
    cases = {
      'llm_judge_models': _run_data({sample_id: {}}, llm_judge_models=['other']),
      r'rubric_additions\[answer_correctness_judge\]': _run_data(
        {sample_id: {}}, rubric_additions={'answer_correctness_judge': 'Cite the clause.'}
      ),
      r'prompt_versions\[access_violation\]': _run_data({sample_id: {}}, prompt_versions=None),
      'no saved plan': _run_data({sample_id: {}}, plan_snapshot_version=None),
      'pii_masking': _run_data({sample_id: {}}, pii_masking={'categories': ['email'], 'keyed': False}),
    }
    for field, candidate in cases.items():
      with self.subTest(field=field), self.assertRaisesRegex(ComparisonNotAllowedError, field):
        compare_runs(reference, candidate, METRICS)
    compare_runs(reference, _run_data({sample_id: {}}, pii_masking=None), METRICS)
    unrecorded = _run_data({sample_id: {}}, llm_judge_models=None)
    with self.assertRaisesRegex(ComparisonNotAllowedError, 'llm_judge_models'):
      compare_runs(unrecorded, unrecorded, METRICS)
    other_dataset = _run_data({sample_id: {}})
    other_dataset.run.dataset_id = uuid4()
    with self.assertRaisesRegex(ComparisonNotAllowedError, 'different datasets'):
      compare_runs(reference, other_dataset, METRICS)

  def test_deadlines_must_match_only_when_a_paired_agent_failed(self) -> None:
    answered, failed = uuid4(), uuid4()
    fresh = _run_data({answered: {}, failed: 'agent_call'})
    repeat = _run_data({answered: {}}, sample_trace_timeout_seconds=None)

    self.assertEqual(compare_runs(fresh, repeat, METRICS).questions.candidate_only, 0)
    with self.assertRaisesRegex(ComparisonNotAllowedError, 'sample_trace_timeout_seconds'):
      compare_runs(fresh, _run_data({answered: {}, failed: {}}, sample_trace_timeout_seconds=5.0), METRICS)


if __name__ == '__main__':
  unittest.main()
