from syllo_eval.trace_semantics import SpanSemantics, LlmUsage
import unittest
from unittest.mock import AsyncMock, patch
from typing import Any, cast
from syllo_eval.evaluation.metrics.test_support import span
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from syllo_eval.evaluation.evaluation_report import (
  _SUCCESS_METRIC,
  EvaluationReport,
  EvaluationReportAggregator,
  _compose_report,
  _score_stats,
  _build_token_usage_section,
)
from syllo_eval.evaluation.metrics.implementations.enterprise import ActionAccuracyJudgeMetric
from syllo_eval.evaluation.metrics.implementations.answer.correctness_judge import AnswerCorrectnessJudgeMetric
from syllo_eval.model import (
  Agent,
  Dataset,
  EvaluationRun,
  EvaluationRunSample,
  EvaluationSampleStatus,
  EvaluationStatus,
  Metric,
  MetricComputation,
  MetricComputationStatus,
  MetricTargetingMode,
  Span,
)


class EvaluationReportCompositionTest(unittest.TestCase):
  def test_usage_on_custom_spans_is_deduplicated_per_call_and_trace(self):
    first = span(
      usage=LlmUsage(call_id='call', input_tokens=10, output_tokens=2, total_tokens=12, cached_input_tokens=6)
    )
    first.span_type = 'bla'
    duplicate = first.model_copy(update={'external_id': 'another-span', 'span_type': 'agent_root'})
    empty = first.model_copy(deep=True)
    empty.external_id = 'empty'
    empty.semantics.usage = LlmUsage(call_id='call')
    another_trace = first.model_copy(update={'trace_id': 'another-trace'})
    legacy = span()
    legacy.external_id = 'legacy'
    legacy.metadata = {'token_usage': {'input_tokens': 3, 'output_tokens': 1, 'total_tokens': 4}}
    missing = span()
    missing.external_id = 'missing'
    missing.span_type = 'llm'
    result = _build_token_usage_section([empty, first, duplicate, another_trace, legacy, missing], []).agent
    self.assertEqual(result.input_tokens, 23)
    self.assertEqual(result.output_tokens, 5)
    self.assertEqual(result.total_tokens, 28)
    self.assertEqual(result.cached_input_tokens, 12)
    self.assertEqual(result.sources_with_data, 3)
    self.assertEqual(result.sources_total, 4)

  def test_compose_report_aggregates_samples_metrics_failures_and_latency(self) -> None:
    generated_at = datetime(2026, 5, 22, 12, 0, tzinfo=timezone.utc)
    run_started_at = generated_at - timedelta(minutes=5)
    run = EvaluationRun(
      id=uuid4(),
      agent_id=uuid4(),
      dataset_id=uuid4(),
      status=EvaluationStatus.PARTIALLY_COMPLETED,
      start_time=run_started_at,
      end_time=generated_at,
    )
    agent = Agent(id=run.agent_id, name='demo-agent', version_tag='v-test')
    dataset = Dataset(id=run.dataset_id, name='rag_eval_v1')
    completed_sample = EvaluationRunSample(
      id=uuid4(),
      evaluation_run_id=run.id,
      sample_id=uuid4(),
      trace_id='trace-completed',
      status=EvaluationSampleStatus.COMPLETED,
      started_at=generated_at - timedelta(seconds=20),
      ended_at=generated_at - timedelta(seconds=10),
    )
    metric_failed_sample = EvaluationRunSample(
      id=uuid4(),
      evaluation_run_id=run.id,
      sample_id=uuid4(),
      trace_id='trace-metric-failed',
      status=EvaluationSampleStatus.FAILED,
      started_at=generated_at - timedelta(seconds=30),
      ended_at=generated_at - timedelta(seconds=5),
      error_message='Compute phase timed out after 10s',
      metadata={'failure_phase': 'metric_compute'},
    )
    trace_failed_sample = EvaluationRunSample(
      id=uuid4(),
      evaluation_run_id=run.id,
      sample_id=uuid4(),
      status=EvaluationSampleStatus.FAILED,
      started_at=generated_at - timedelta(seconds=25),
      ended_at=generated_at - timedelta(seconds=15),
      error_message='Phoenix trace missing',
      metadata={'failure_phase': 'trace_fetch'},
    )
    computations = [
      MetricComputation(
        id=uuid4(),
        evaluation_run_sample_id=completed_sample.id,
        metric='answer_correctness_judge',
        targeting_mode=MetricTargetingMode.SINGLE,
        target_span_type='agent',
        span_ids=['agent-span-final'],
        score=0.8,
      ),
      MetricComputation(
        id=uuid4(),
        evaluation_run_sample_id=completed_sample.id,
        metric='answer_correctness_judge',
        targeting_mode=MetricTargetingMode.SINGLE,
        target_span_type='agent',
        span_ids=['agent-span-retry'],
        score=0.6,
      ),
      MetricComputation(
        id=uuid4(),
        evaluation_run_sample_id=completed_sample.id,
        metric='plan_efficiency',
        targeting_mode=MetricTargetingMode.SINGLE,
        target_span_type='agent',
        span_ids=['agent-span-final'],
        score=None,
        status=MetricComputationStatus.SKIPPED,
        error_message='Missing required ground truth.',
      ),
      MetricComputation(
        id=uuid4(),
        evaluation_run_sample_id=metric_failed_sample.id,
        metric='contextual_recall_document_judge',
        targeting_mode=MetricTargetingMode.SINGLE,
        target_span_type='agent',
        span_ids=['agent-span-failed'],
        score=None,
        status=MetricComputationStatus.FAILED,
        error_message='judge unavailable',
      ),
    ]
    metrics = [
      Metric(
        name='answer_correctness_judge',
        description='Answer judge',
      ),
      Metric(
        name='contextual_recall_document_judge',
        description='Recall judge',
      ),
      Metric(name='plan_efficiency', description='Plan efficiency'),
    ]

    report = _compose_report(
      run=run,
      agent=agent,
      dataset=dataset,
      total_samples=5,
      run_samples=[completed_sample, metric_failed_sample, trace_failed_sample],
      computations=computations,
      metrics=metrics,
      generated_at=generated_at,
    )

    self.assertEqual(report.report_version, '3.4')
    self.assertEqual(report.generated_at, generated_at)
    self.assertEqual(report.run.samples_processed, 3)
    self.assertEqual(report.run.duration_seconds, 300.0)
    self.assertEqual(report.dataset.total_samples, 5)
    self.assertEqual(
      report.observed_metrics,
      ['answer_correctness_judge', 'contextual_recall_document_judge', 'plan_efficiency'],
    )
    self.assertEqual(report.summary.samples.total, 5)
    self.assertEqual(report.summary.samples.succeeded, 1)
    self.assertEqual(report.summary.samples.failed, 2)
    self.assertAlmostEqual(report.summary.samples.success_rate, 1 / 5)
    self.assertEqual(report.summary.latency_seconds.mean, 10.0)
    self.assertEqual(report.summary.latency_seconds.p95, 10.0)
    self.assertEqual(report.summary.latency_seconds.total_wall_time, 300.0)
    self.assertEqual(report.summary.metric_computations.total, 4)
    self.assertEqual(report.summary.metric_computations.completed, 2)
    self.assertEqual(report.summary.metric_computations.failed, 1)
    self.assertEqual(report.summary.metric_computations.skipped, 1)

    metric_by_name = {metric.name: metric for metric in report.metrics}
    answer_metric = metric_by_name['answer_correctness_judge']
    self.assertEqual(answer_metric.coverage.samples_total, 5)
    self.assertEqual(answer_metric.coverage.computations_total, 2)
    self.assertEqual(answer_metric.coverage.completed, 2)
    self.assertAlmostEqual(answer_metric.coverage.coverage_rate, 1 / 5)
    self.assertEqual(answer_metric.scores.count, 2)
    self.assertIsNotNone(answer_metric.scores.mean)
    self.assertAlmostEqual(answer_metric.scores.mean or 0, 0.7)
    self.assertAlmostEqual(answer_metric.scores.stddev or 0, 0.14142135623730953)
    self.assertEqual(answer_metric.scores.min, 0.6)
    self.assertEqual(answer_metric.scores.max, 0.8)

    completed_sample_report = report.samples[0]
    self.assertEqual(completed_sample_report.evaluation_run_sample_id, completed_sample.id)
    sample_answer_metric = completed_sample_report.metrics['answer_correctness_judge']
    self.assertAlmostEqual(sample_answer_metric.value or 0, 0.7)
    self.assertEqual(sample_answer_metric.computations_total, 2)
    self.assertEqual(sample_answer_metric.completed, 2)
    self.assertEqual(completed_sample_report.metrics['plan_efficiency'].skipped, 1)

    self.assertEqual(report.failures.samples.by_phase['metric_compute'], 1)
    self.assertEqual(report.failures.samples.by_phase['trace_fetch'], 1)
    self.assertEqual(report.failures.metric_computations.by_metric['contextual_recall_document_judge'].failed, 1)
    self.assertEqual(
      report.failures.metric_computations.by_metric['contextual_recall_document_judge'].failed_reasons,
      {'judge unavailable': 1},
    )
    self.assertEqual(
      report.failures.metric_computations.by_metric['contextual_recall_document_judge'].skipped_reasons,
      {},
    )
    self.assertEqual(
      report.failures.metric_computations.by_metric['plan_efficiency'].skipped_reasons,
      {'Missing required ground truth.': 1},
    )
    self.assertEqual(report.failures.metric_computations.failed_reasons, {'judge unavailable': 1})
    self.assertEqual(report.failures.metric_computations.skipped_reasons, {'Missing required ground truth.': 1})

    plan_metric = metric_by_name['plan_efficiency']
    self.assertEqual(plan_metric.coverage.skipped, 1)
    self.assertEqual(plan_metric.coverage.skipped_reasons, {'Missing required ground truth.': 1})
    self.assertEqual(answer_metric.coverage.skipped_reasons, {})

  def test_compose_report_aggregates_token_usage_from_spans_and_judge_metadata(self) -> None:
    generated_at = datetime(2026, 5, 22, 12, 0, tzinfo=timezone.utc)
    run = EvaluationRun(
      id=uuid4(),
      agent_id=uuid4(),
      dataset_id=uuid4(),
      status=EvaluationStatus.COMPLETED,
      start_time=generated_at,
      end_time=generated_at,
    )
    sample_with_tokens = EvaluationRunSample(
      id=uuid4(),
      evaluation_run_id=run.id,
      sample_id=uuid4(),
      trace_id='trace-tokens',
      status=EvaluationSampleStatus.COMPLETED,
    )
    sample_without_tokens = EvaluationRunSample(
      id=uuid4(),
      evaluation_run_id=run.id,
      sample_id=uuid4(),
      trace_id='trace-no-tokens',
      status=EvaluationSampleStatus.COMPLETED,
    )
    spans = [
      Span(
        external_id='span-tokens-1',
        trace_id='trace-tokens',
        span_type='llm',
        name='llm-call-1',
        start_time=generated_at,
        end_time=generated_at,
        input_data='',
        output_data='',
        semantics=SpanSemantics(usage=LlmUsage(input_tokens=10, output_tokens=4, total_tokens=14)),
      ),
      Span(
        external_id='span-tokens-2',
        trace_id='trace-tokens',
        span_type='llm',
        name='llm-call-2',
        start_time=generated_at,
        end_time=generated_at,
        input_data='',
        output_data='',
        semantics=SpanSemantics(usage=LlmUsage(input_tokens=6, output_tokens=2, total_tokens=8)),
      ),
      Span(
        external_id='span-no-tokens',
        trace_id='trace-no-tokens',
        span_type='llm',
        name='llm-call-3',
        start_time=generated_at,
        end_time=generated_at,
        input_data='',
        output_data='',
        metadata=None,
      ),
    ]
    judge_computation = MetricComputation(
      id=uuid4(),
      evaluation_run_sample_id=sample_with_tokens.id,
      metric='answer_correctness_judge',
      targeting_mode=MetricTargetingMode.SINGLE,
      target_span_type='agent',
      span_ids=['agent-span'],
      score=0.9,
      metadata={
        'judge_calls': 3,
        'judge_usage': {
          'input_tokens': 20,
          'output_tokens': 5,
          'total_tokens': 25,
          'cached_input_tokens': 12,
          'cache_creation_input_tokens': 4000,
        },
      },
    )
    deterministic_computation = MetricComputation(
      id=uuid4(),
      evaluation_run_sample_id=sample_without_tokens.id,
      metric='plan_efficiency',
      targeting_mode=MetricTargetingMode.SINGLE,
      target_span_type='agent',
      span_ids=['agent-span'],
      score=0.5,
    )

    report = _compose_report(
      run=run,
      agent=Agent(id=run.agent_id, name='demo-agent', version_tag='v-test'),
      dataset=Dataset(id=run.dataset_id, name='dataset'),
      total_samples=2,
      run_samples=[sample_with_tokens, sample_without_tokens],
      computations=[judge_computation, deterministic_computation],
      metrics=[
        Metric(name='answer_correctness_judge', description=None),
        Metric(name='plan_efficiency', description=None),
      ],
      usage_spans=spans,
      generated_at=generated_at,
    )

    run_tokens = report.summary.token_usage
    self.assertEqual(run_tokens.agent.input_tokens, 16)
    self.assertEqual(run_tokens.agent.output_tokens, 6)
    self.assertEqual(run_tokens.agent.total_tokens, 22)
    self.assertIsNone(run_tokens.agent.cached_input_tokens)
    self.assertEqual(run_tokens.agent.sources_with_data, 2)
    self.assertEqual(run_tokens.agent.sources_total, 3)
    self.assertEqual(run_tokens.judge.input_tokens, 20)
    self.assertEqual(run_tokens.judge.output_tokens, 5)
    self.assertEqual(run_tokens.judge.total_tokens, 25)
    self.assertEqual(run_tokens.judge.cached_input_tokens, 12)
    self.assertEqual(run_tokens.judge.calls, 3)
    self.assertEqual(run_tokens.judge.cache_creation_input_tokens, 4000)
    self.assertEqual(run_tokens.judge.sources_with_data, 1)
    self.assertEqual(run_tokens.judge.sources_total, 2)

    sample_reports = {report_sample.evaluation_run_sample_id: report_sample for report_sample in report.samples}
    with_tokens = sample_reports[sample_with_tokens.id].token_usage
    self.assertEqual(with_tokens.agent.total_tokens, 22)
    self.assertEqual(with_tokens.agent.sources_with_data, 2)
    self.assertEqual(with_tokens.agent.sources_total, 2)
    self.assertEqual(with_tokens.judge.total_tokens, 25)
    self.assertEqual(with_tokens.judge.calls, 3)
    self.assertEqual(with_tokens.judge.sources_with_data, 1)
    self.assertEqual(with_tokens.judge.sources_total, 1)

    without_tokens = sample_reports[sample_without_tokens.id].token_usage
    self.assertIsNone(without_tokens.agent.total_tokens)
    self.assertEqual(without_tokens.agent.sources_with_data, 0)
    self.assertEqual(without_tokens.agent.sources_total, 1)
    self.assertIsNone(without_tokens.judge.total_tokens)
    self.assertEqual(without_tokens.judge.calls, 0)
    self.assertEqual(without_tokens.judge.sources_with_data, 0)
    self.assertEqual(without_tokens.judge.sources_total, 1)

  def test_compose_report_uses_unknown_phase_for_legacy_failed_samples(self) -> None:
    generated_at = datetime(2026, 5, 22, 12, 0, tzinfo=timezone.utc)
    run = EvaluationRun(
      id=uuid4(),
      agent_id=uuid4(),
      dataset_id=uuid4(),
      status=EvaluationStatus.FAILED,
      start_time=generated_at,
      end_time=generated_at,
    )
    failed_sample = EvaluationRunSample(
      id=uuid4(),
      evaluation_run_id=run.id,
      sample_id=uuid4(),
      status=EvaluationSampleStatus.FAILED,
      error_message='legacy failure',
    )

    report = _compose_report(
      run=run,
      agent=Agent(id=run.agent_id, name='demo-agent', version_tag='v-test'),
      dataset=Dataset(id=run.dataset_id, name='dataset'),
      total_samples=1,
      run_samples=[failed_sample],
      computations=[],
      metrics=[],
      generated_at=generated_at,
    )

    self.assertEqual(report.failures.samples.by_phase['unknown'], 1)
    self.assertEqual(report.failures.samples.items[0].phase, 'unknown')

  def test_compose_report_falls_back_to_reasoning_when_skip_has_no_error_message(self) -> None:
    generated_at = datetime(2026, 5, 22, 12, 0, tzinfo=timezone.utc)
    run = EvaluationRun(
      id=uuid4(),
      agent_id=uuid4(),
      dataset_id=uuid4(),
      status=EvaluationStatus.COMPLETED,
      start_time=generated_at,
      end_time=generated_at,
    )
    sample = EvaluationRunSample(
      id=uuid4(),
      evaluation_run_id=run.id,
      sample_id=uuid4(),
      status=EvaluationSampleStatus.COMPLETED,
    )
    legacy_skip = MetricComputation(
      id=uuid4(),
      evaluation_run_sample_id=sample.id,
      metric='contextual_precision_document_judge',
      targeting_mode=MetricTargetingMode.SINGLE,
      target_span_type='agent',
      span_ids=['agent-span'],
      score=None,
      status=MetricComputationStatus.SKIPPED,
      reasoning='Skipped contextual precision: no retrieved documents.',
      error_message=None,
    )

    report = _compose_report(
      run=run,
      agent=Agent(id=run.agent_id, name='demo-agent', version_tag='v-test'),
      dataset=Dataset(id=run.dataset_id, name='dataset'),
      total_samples=1,
      run_samples=[sample],
      computations=[legacy_skip],
      metrics=[Metric(name='contextual_precision_document_judge', description=None)],
      generated_at=generated_at,
    )

    expected_reason = 'Skipped contextual precision: no retrieved documents.'
    self.assertEqual(report.metrics[0].coverage.skipped_reasons, {expected_reason: 1})
    self.assertEqual(
      report.failures.metric_computations.by_metric['contextual_precision_document_judge'].skipped_reasons,
      {expected_reason: 1},
    )
    self.assertEqual(report.failures.metric_computations.skipped_reasons, {expected_reason: 1})

  def test_score_stats_are_null_for_empty_scores(self) -> None:
    stats = _score_stats([])

    self.assertEqual(stats.count, 0)
    self.assertIsNone(stats.mean)
    self.assertIsNone(stats.stddev)
    self.assertIsNone(stats.min)
    self.assertIsNone(stats.p25)
    self.assertIsNone(stats.median)
    self.assertIsNone(stats.p75)
    self.assertIsNone(stats.p95)
    self.assertIsNone(stats.max)

  def test_score_stats_define_single_sample_distribution(self) -> None:
    stats = _score_stats([0.9])

    self.assertEqual(stats.count, 1)
    self.assertEqual(stats.mean, 0.9)
    self.assertIsNone(stats.stddev)
    self.assertEqual(stats.min, 0.9)
    self.assertEqual(stats.p25, 0.9)
    self.assertEqual(stats.median, 0.9)
    self.assertEqual(stats.p75, 0.9)
    self.assertEqual(stats.p95, 0.9)
    self.assertEqual(stats.max, 0.9)

  def test_score_stats_interpolate_the_95th_percentile(self) -> None:
    self.assertEqual(_score_stats([10.0, 0.0]).p95, 9.5)
    self.assertEqual(_score_stats([float(score) for score in range(1, 22)]).p95, 20.0)

  def _report_for(self, computations: list[MetricComputation]):
    generated_at = datetime(2026, 5, 22, 12, 0, tzinfo=timezone.utc)
    run = EvaluationRun(
      id=uuid4(),
      agent_id=uuid4(),
      dataset_id=uuid4(),
      status=EvaluationStatus.COMPLETED,
      start_time=generated_at,
      end_time=generated_at,
    )
    samples = [
      EvaluationRunSample(
        id=computation.evaluation_run_sample_id,
        evaluation_run_id=run.id,
        sample_id=uuid4(),
        status=EvaluationSampleStatus.COMPLETED,
      )
      for computation in computations
    ]
    return _compose_report(
      run=run,
      agent=Agent(id=run.agent_id, name='demo-agent', version_tag='v-test'),
      dataset=Dataset(id=run.dataset_id, name='dataset'),
      total_samples=len(samples),
      run_samples=samples,
      computations=computations,
      metrics=[Metric(name='ratio_metric', description=None)],
      generated_at=generated_at,
    )

  @staticmethod
  def _computation(
    score: float | None,
    metadata: dict[str, Any] | None,
    status: MetricComputationStatus = MetricComputationStatus.COMPLETED,
  ) -> MetricComputation:
    return MetricComputation(
      id=uuid4(),
      evaluation_run_sample_id=uuid4(),
      metric='ratio_metric',
      targeting_mode=MetricTargetingMode.SINGLE,
      target_span_type='agent_root',
      span_ids=['root'],
      score=score,
      status=status,
      metadata=metadata,
    )

  def test_pooled_ratio_weighs_each_scored_computation_by_its_denominator(self) -> None:
    computations = [
      self._computation(1.0, {'score_ratio': {'numerator': 1, 'denominator': 1}}),
      self._computation(1 / 3, {'score_ratio': {'numerator': 1, 'denominator': 3}}),
      self._computation(0.0, {'score_ratio': {'numerator': 0, 'denominator': 4}}),
      # Neither a skip nor a failure has a score, so neither enters the mean or the pooled ratio.
      self._computation(None, {'counts': {'claims': 0}}, MetricComputationStatus.SKIPPED),
      self._computation(None, {'score_ratio': {'numerator': 5, 'denominator': 5}}, MetricComputationStatus.FAILED),
    ]

    metric = self._report_for(computations).metrics[0]

    self.assertAlmostEqual(metric.scores.mean or 0, (1 + 1 / 3 + 0) / 3)
    pooled = metric.pooled_ratio
    assert pooled is not None
    self.assertEqual((pooled.numerator, pooled.denominator), (2, 8))
    self.assertIsInstance(pooled.numerator, int)
    self.assertEqual(pooled.value, 0.25)
    self.assertEqual(
      self._report_for(computations).model_dump(mode='json')['metrics'][0]['pooled_ratio'],
      {'numerator': 2, 'denominator': 8, 'value': 0.25},
    )

  def test_pooled_ratio_is_null_unless_every_scored_computation_records_a_valid_ratio(self) -> None:
    valid = self._computation(0.5, {'score_ratio': {'numerator': 1, 'denominator': 2}})
    for invalid_metadata in (
      None,
      {},
      {'score_ratio': [1, 2]},
      {'score_ratio': {'numerator': 1}},
      {'score_ratio': {'numerator': '1', 'denominator': 2}},
      {'score_ratio': {'numerator': True, 'denominator': 1}},
      {'score_ratio': {'numerator': 0, 'denominator': 0}},
      {'score_ratio': {'numerator': 0, 'denominator': -2}},
    ):
      with self.subTest(metadata=invalid_metadata):
        report = self._report_for([valid, self._computation(0.0, invalid_metadata)])
        self.assertIsNone(report.metrics[0].pooled_ratio)

    only_skipped = self._report_for([self._computation(None, None, MetricComputationStatus.SKIPPED)])
    self.assertIsNone(only_skipped.metrics[0].pooled_ratio)
    fractional = self._report_for([self._computation(0.5, {'score_ratio': {'numerator': 1.5, 'denominator': 3.0}})])
    self.assertEqual(fractional.metrics[0].pooled_ratio.value if fractional.metrics[0].pooled_ratio else None, 0.5)


_AT = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


def _call(trace_id: str, call_id: str, cost: float | None, currency: str | None = 'USD') -> Span:
  """A span for one LLM call of the trace, which reports its cost or not."""
  return Span(
    external_id=f'{trace_id}-{call_id}',
    trace_id=trace_id,
    span_type='llm',
    name=call_id,
    start_time=_AT,
    end_time=_AT,
    input_data=None,
    output_data=None,
    semantics=SpanSemantics(usage=LlmUsage(call_id=call_id, input_tokens=10, cost=cost, currency=currency)),
  )


class AgentCostTest(unittest.TestCase):
  def _report(
    self, runs: list[tuple[str | None, list[Span], list[tuple[float | None, MetricComputationStatus]]]]
  ) -> EvaluationReport:
    """Compose the report of runs given as a trace id, the trace's usage spans and its answer correctness results."""
    run = EvaluationRun(
      id=uuid4(), agent_id=uuid4(), dataset_id=uuid4(), status=EvaluationStatus.COMPLETED, start_time=_AT, end_time=_AT
    )
    samples: list[EvaluationRunSample] = []
    computations: list[MetricComputation] = []
    spans: list[Span] = []
    for trace_id, usage_spans, results in runs:
      sample = EvaluationRunSample(
        id=uuid4(),
        evaluation_run_id=run.id,
        sample_id=uuid4(),
        trace_id=trace_id,
        status=EvaluationSampleStatus.COMPLETED if trace_id else EvaluationSampleStatus.FAILED,
      )
      samples.append(sample)
      spans.extend(usage_spans)
      computations.extend(
        MetricComputation(
          id=uuid4(),
          evaluation_run_sample_id=sample.id,
          metric=_SUCCESS_METRIC,
          targeting_mode=MetricTargetingMode.SINGLE,
          target_span_type='agent_root',
          span_ids=[f'root-{index}'],
          score=score,
          status=status,
        )
        for index, (score, status) in enumerate(results)
      )
    return _compose_report(
      run=run,
      agent=Agent(id=run.agent_id, name='demo-agent', version_tag='v-test'),
      dataset=Dataset(id=run.dataset_id, name='dataset'),
      total_samples=len(samples),
      run_samples=samples,
      computations=computations,
      metrics=[Metric(name=_SUCCESS_METRIC, description=None)],
      usage_spans=spans,
      generated_at=_AT,
    )

  def test_success_is_the_correctness_of_the_answer(self) -> None:
    self.assertEqual(_SUCCESS_METRIC, AnswerCorrectnessJudgeMetric.metric_name)

  def test_agent_usage_sums_the_cost_of_each_call_once(self) -> None:
    first = _call('t', 'a', 0.25)
    # Another span of the same call, as an adapter may record one for the framework and one for the provider.
    duplicate = first.model_copy(update={'external_id': 't-a-provider', 'span_type': 'agent_root'})
    calls = [first, duplicate, _call('t', 'b', 0.5), _call('t', 'c', None)]

    usage = _build_token_usage_section(calls, []).agent
    mixed = _build_token_usage_section([*calls, _call('t', 'd', 1.0, 'EUR')], []).agent
    unstated = _build_token_usage_section([_call('t', 'a', 0.25, None), _call('t', 'b', 0.5, None)], []).agent

    self.assertEqual((usage.cost, usage.currency, usage.sources_with_cost, usage.sources_total), (0.75, 'USD', 2, 3))
    self.assertEqual((mixed.cost, mixed.currency, mixed.sources_with_cost, mixed.sources_total), (None, None, 3, 4))
    self.assertEqual((unstated.cost, unstated.currency), (0.75, None))
    without_cost = _build_token_usage_section([_call('t', 'c', None)], []).agent
    self.assertEqual((without_cost.cost, without_cost.currency, without_cost.sources_with_cost), (None, None, 0))

  def test_cost_per_successful_run_divides_the_cost_of_every_known_run_by_the_successful_ones(self) -> None:
    done, skipped, failed = (
      MetricComputationStatus.COMPLETED,
      MetricComputationStatus.SKIPPED,
      MetricComputationStatus.FAILED,
    )
    report = self._report(
      [
        ('correct', [_call('correct', 'a', 0.25), _call('correct', 'b', 0.5)], [(1.0, done)]),
        ('wrong', [_call('wrong', 'a', 1.0)], [(0.0, done)]),
        # A call that reports no cost is not free, so the run's cost is unknown.
        ('partial', [_call('partial', 'a', 0.25), _call('partial', 'b', None)], [(1.0, done)]),
        ('no_calls', [], [(1.0, done)]),
        ('unjudged', [_call('unjudged', 'a', 0.25)], [(None, skipped)]),
        ('judge_failed', [_call('judge_failed', 'a', 0.25)], [(None, failed)]),
        ('not_selected', [_call('not_selected', 'a', 0.25)], []),
        ('one_of_two_roots', [_call('one_of_two_roots', 'a', 0.25)], [(1.0, done), (None, skipped)]),
        ('both_roots', [_call('both_roots', 'a', 0.25)], [(1.0, done), (0.0, done)]),
        (None, [], []),
      ]
    )

    cpsr = report.summary.cost_per_successful_run
    assert cpsr is not None
    self.assertEqual(cpsr.success_metric, 'answer_correctness_judge')
    self.assertEqual((cpsr.runs, cpsr.successful_runs, cpsr.total_cost, cpsr.currency), (3, 1, 2.0, 'USD'))
    self.assertEqual(cpsr.value, 2.0)
    by_trace = {sample.trace_id: sample.token_usage.agent for sample in report.samples}
    self.assertEqual((by_trace['partial'].cost, by_trace['partial'].sources_with_cost), (0.25, 1))
    self.assertEqual(report.summary.token_usage.agent.cost, 3.25)

  def test_cost_per_successful_run_is_null_without_a_successful_run_or_a_single_currency(self) -> None:
    done = MetricComputationStatus.COMPLETED
    no_success = self._report([('wrong', [_call('wrong', 'a', 1.0)], [(0.0, done)])]).summary.cost_per_successful_run
    mixed = self._report(
      [
        ('usd', [_call('usd', 'a', 1.0)], [(1.0, done)]),
        ('eur', [_call('eur', 'a', 1.0, 'EUR')], [(1.0, done)]),
      ]
    ).summary.cost_per_successful_run
    in_one_run = self._report(
      [('mixed', [_call('mixed', 'a', 1.0), _call('mixed', 'b', 1.0, 'EUR')], [(1.0, done)])]
    ).summary.cost_per_successful_run
    empty = self._report([]).summary.cost_per_successful_run
    assert no_success is not None and mixed is not None and in_one_run is not None and empty is not None

    self.assertEqual((no_success.runs, no_success.successful_runs, no_success.total_cost), (1, 0, 1.0))
    self.assertIsNone(no_success.value)
    self.assertEqual((mixed.runs, mixed.successful_runs, mixed.total_cost, mixed.currency), (2, 2, None, None))
    self.assertIsNone(mixed.value)
    self.assertEqual((in_one_run.runs, in_one_run.total_cost, in_one_run.value), (0, None, None))
    self.assertEqual((empty.runs, empty.successful_runs, empty.total_cost, empty.value), (0, 0, None, None))


if __name__ == '__main__':
  unittest.main()


class ConsistencyReportTest(unittest.TestCase):
  def test_a_consistency_run_reports_answer_consistency_with_judge_usage_only(self) -> None:
    run = EvaluationRun(
      id=uuid4(),
      agent_id=uuid4(),
      dataset_id=uuid4(),
      status=EvaluationStatus.COMPLETED,
      start_time=_AT,
      end_time=_AT,
      config={'compared_run_ids': [str(uuid4()), str(uuid4()), str(uuid4())]},
    )
    too_few = 'Fewer than two runs have a stored trace for this sample.'
    # Three runs answer two samples (three pairs each), two runs the third (one pair) and a single run the last.
    results: list[tuple[float | None, int, int]] = [(1.0, 3, 3), (1 / 3, 1, 3), (0.0, 0, 1), (None, 0, 0)]
    samples: list[EvaluationRunSample] = []
    computations: list[MetricComputation] = []
    for score, equivalent, pairs in results:
      sample = EvaluationRunSample(
        id=uuid4(), evaluation_run_id=run.id, sample_id=uuid4(), status=EvaluationSampleStatus.COMPLETED
      )
      samples.append(sample)
      computations.append(
        MetricComputation(
          id=uuid4(),
          evaluation_run_sample_id=sample.id,
          metric='answer_consistency_judge',
          targeting_mode=MetricTargetingMode.GROUP,
          target_span_type='agent_root',
          span_ids=[f'root-{index}' for index in range(3 if pairs == 3 else 2)] if pairs else [],
          score=score,
          status=MetricComputationStatus.SKIPPED if score is None else MetricComputationStatus.COMPLETED,
          reasoning=too_few if score is None else f'Equivalent answer pairs: {equivalent} of {pairs}.',
          metadata=None
          if score is None
          else {
            'score_ratio': {'numerator': equivalent, 'denominator': pairs},
            'judge_calls': pairs,
            'judge_usage': {'input_tokens': 100 * pairs, 'output_tokens': 10 * pairs},
          },
        )
      )

    report = _compose_report(
      run=run,
      agent=Agent(id=run.agent_id, name='demo-agent', version_tag='v-test'),
      dataset=Dataset(id=run.dataset_id, name='dataset'),
      total_samples=len(samples),
      run_samples=samples,
      computations=computations,
      metrics=[Metric(name='answer_consistency_judge', description=None)],
      generated_at=_AT,
      planned_sample_count=len(samples),
      selected_metrics=['answer_consistency_judge'],
    )

    metric = report.metrics[0]
    # AC is the mean of the per-sample scores; the pooled ratio weighs each sample by its number of pairs.
    self.assertAlmostEqual(metric.scores.mean or 0, (1 + 1 / 3 + 0) / 3)
    self.assertEqual(
      metric.pooled_ratio.model_dump() if metric.pooled_ratio else None,
      {'numerator': 4, 'denominator': 7, 'value': 4 / 7},
    )
    self.assertEqual((metric.coverage.completed, metric.coverage.skipped), (3, 1))
    self.assertEqual(metric.coverage.skipped_reasons, {too_few: 1})
    self.assertEqual(metric.coverage.coverage_rate, 0.75)
    usage = report.summary.token_usage
    self.assertEqual((usage.agent.sources_total, usage.agent.input_tokens, usage.agent.cost), (0, None, None))
    self.assertEqual((usage.judge.calls, usage.judge.input_tokens, usage.judge.output_tokens), (7, 700, 70))
    cost = report.summary.cost_per_successful_run
    assert cost is not None
    self.assertEqual((cost.runs, cost.value), (0, None))
    self.assertEqual(report.run.config, run.config)
    self.assertEqual([sample.trace_id for sample in report.samples], [None] * 4)


# The example of the enterprise metrics document: 100 answers, by expected action (rows) and observed action (columns).
_DOCUMENT_EXAMPLE = {
  'answer': {'answer': 52, 'conflict': 2, 'gap': 3, 'abstain': 3},
  'conflict': {'answer': 6, 'conflict': 9, 'gap': 0, 'abstain': 0},
  'gap': {'answer': 5, 'conflict': 0, 'gap': 7, 'abstain': 3},
  'abstain': {'answer': 1, 'conflict': 0, 'gap': 1, 'abstain': 8},
}
_ACCURACY = ActionAccuracyJudgeMetric.metric_name


def _action_result(
  expected: str,
  observed: str,
  *,
  metric: str = _ACCURACY,
  status: MetricComputationStatus = MetricComputationStatus.COMPLETED,
  metadata: dict[str, Any] | None = None,
) -> MetricComputation:
  """A result that records the expected and the observed action of one answer, as action accuracy does."""
  completed = status == MetricComputationStatus.COMPLETED
  return MetricComputation(
    id=uuid4(),
    evaluation_run_sample_id=uuid4(),
    metric=metric,
    targeting_mode=MetricTargetingMode.SINGLE,
    target_span_type='agent_root',
    span_ids=['root'],
    score=(1.0 if expected == observed else 0.0) if completed else None,
    status=status,
    metadata={'expected_action': expected, 'observed_action': observed} if metadata is None else metadata,
  )


class ExpectedActionMatrixReportTest(unittest.TestCase):
  def _report(self, computations: list[MetricComputation], selected: list[str] | None = None) -> EvaluationReport:
    run = EvaluationRun(
      id=uuid4(), agent_id=uuid4(), dataset_id=uuid4(), status=EvaluationStatus.COMPLETED, start_time=_AT, end_time=_AT
    )
    samples = [
      EvaluationRunSample(
        id=sample_id,
        evaluation_run_id=run.id,
        sample_id=uuid4(),
        trace_id=f'trace-{index}',
        status=EvaluationSampleStatus.COMPLETED,
      )
      for index, sample_id in enumerate(dict.fromkeys(item.evaluation_run_sample_id for item in computations))
    ]
    return _compose_report(
      run=run,
      agent=Agent(id=run.agent_id, name='demo-agent', version_tag='v-test'),
      dataset=Dataset(id=run.dataset_id, name='dataset'),
      total_samples=len(samples),
      run_samples=samples,
      computations=computations,
      metrics=[Metric(name=_ACCURACY, description=None)],
      generated_at=_AT,
      selected_metrics=selected if selected is not None else [_ACCURACY],
    )

  def test_the_matrix_counts_the_expected_against_the_observed_action_of_each_answer(self) -> None:
    computations = [
      _action_result(expected, observed)
      for expected, row in _DOCUMENT_EXAMPLE.items()
      for observed, count in row.items()
      for _ in range(count)
    ]

    report = self._report(computations)

    matrix = report.summary.expected_action_confusion_matrix
    assert matrix is not None
    self.assertEqual((matrix.metric, matrix.total), (_ACCURACY, 100))
    self.assertEqual(matrix.counts, {expected: {**row, 'other': 0} for expected, row in _DOCUMENT_EXAMPLE.items()})
    self.assertEqual(matrix.expected_totals, {'answer': 60, 'conflict': 15, 'gap': 15, 'abstain': 10})
    self.assertEqual(matrix.observed_totals, {'answer': 64, 'conflict': 11, 'gap': 11, 'abstain': 14, 'other': 0})
    self.assertEqual(matrix.precision, {'answer': 52 / 64, 'conflict': 9 / 11, 'gap': 7 / 11, 'abstain': 8 / 14})
    self.assertEqual(matrix.recall, {'answer': 52 / 60, 'conflict': 9 / 15, 'gap': 7 / 15, 'abstain': 8 / 10})
    # The document's two summary metrics: answer coverage 52/60 and action accuracy 76/100.
    self.assertEqual((matrix.answer_coverage, matrix.action_accuracy), (52 / 60, 0.76))
    self.assertEqual(report.metrics[0].scores.mean, 0.76)
    self.assertEqual(report.report_version, '3.4')

  def test_the_matrix_counts_only_the_completed_results_of_action_accuracy_that_record_both_actions(self) -> None:
    computations = [
      _action_result('answer', 'answer'),
      _action_result('answer', 'other'),
      _action_result('gap', 'other'),
      _action_result('gap', 'gap'),
      # Left out: a failed or skipped computation, another metric's results, and results without both valid actions.
      _action_result('answer', 'answer', status=MetricComputationStatus.FAILED),
      _action_result('gap', 'gap', status=MetricComputationStatus.SKIPPED, metadata={}),
      _action_result('answer', 'answer', metric='answer_coverage_judge'),
      _action_result('answer', 'answer', metadata={'expected_action': 'answer'}),
      _action_result('answer', 'maybe'),
      _action_result('ANSWER', 'answer'),
      _action_result('answer', 'answer', metadata={'expected_action': ['answer'], 'observed_action': 'answer'}),
    ]

    matrix = self._report(computations).summary.expected_action_confusion_matrix

    assert matrix is not None
    self.assertEqual(matrix.total, 4)
    self.assertEqual(matrix.counts['answer'], {'answer': 1, 'conflict': 0, 'gap': 0, 'abstain': 0, 'other': 1})
    self.assertEqual(matrix.counts['gap'], {'answer': 0, 'conflict': 0, 'gap': 1, 'abstain': 0, 'other': 1})
    self.assertEqual(matrix.observed_totals['other'], 2)
    # A rate without any answer in its total is undefined.
    self.assertEqual(matrix.precision, {'answer': 1.0, 'conflict': None, 'gap': 1.0, 'abstain': None})
    self.assertEqual(matrix.recall, {'answer': 0.5, 'conflict': None, 'gap': 0.5, 'abstain': None})
    self.assertEqual((matrix.answer_coverage, matrix.action_accuracy), (0.5, 0.5))

  def test_the_matrix_is_reported_when_action_accuracy_is_selected_or_observed(self) -> None:
    other_metric = _action_result('answer', 'answer', metric='answer_coverage_judge')

    self.assertIsNone(self._report([other_metric], selected=[]).summary.expected_action_confusion_matrix)
    self.assertIsNone(self._report([], selected=['answer_coverage_judge']).summary.expected_action_confusion_matrix)
    # A legacy run without a saved metric plan reports the metrics that it computed.
    observed = self._report([_action_result('gap', 'gap')], selected=[]).summary.expected_action_confusion_matrix
    self.assertEqual(observed.total if observed else None, 1)

    report = self._report([], selected=[_ACCURACY])

    matrix = report.model_dump(mode='json')['summary']['expected_action_confusion_matrix']
    actions = ['answer', 'conflict', 'gap', 'abstain']
    self.assertEqual(
      matrix,
      {
        'metric': _ACCURACY,
        'total': 0,
        'counts': {expected: dict.fromkeys([*actions, 'other'], 0) for expected in actions},
        'expected_totals': dict.fromkeys(actions, 0),
        'observed_totals': dict.fromkeys([*actions, 'other'], 0),
        'precision': dict.fromkeys(actions),
        'recall': dict.fromkeys(actions),
        'answer_coverage': None,
        'action_accuracy': None,
      },
    )


class EvaluationReportSnapshotTest(unittest.IsolatedAsyncioTestCase):
  async def test_report_loads_plan_for_subset_and_metrics_with_no_computations(self):
    run = EvaluationRun(
      id=uuid4(),
      agent_id=uuid4(),
      dataset_id=uuid4(),
      status=EvaluationStatus.FAILED,
      start_time=datetime.now(timezone.utc),
      config={'plan_snapshot_version': 1},
    )
    row = EvaluationRunSample(
      id=uuid4(), evaluation_run_id=run.id, sample_id=uuid4(), status=EvaluationSampleStatus.FAILED
    )
    uow = AsyncMock()
    uow.__aenter__.return_value = uow
    uow.evaluation_runs.get_by_id.return_value = run
    uow.agents.get_by_id_or_raise.return_value = Agent(id=run.agent_id, name='agent', version_tag='v1')
    uow.datasets.get_by_id_or_raise.return_value = Dataset(id=run.dataset_id, name='dataset')
    uow.samples.count_by_dataset.return_value = 100
    uow.evaluation_run_samples.list_by_evaluation_run.return_value = [row]
    uow.metric_computations.list_by_evaluation_run.return_value = []
    uow.metrics.list_all.return_value = [Metric(name='custom_bla')]
    uow.spans.list_usage_spans_by_evaluation_run.return_value = []
    uow.evaluation_run_plan_samples.list_sample_ids.return_value = [row.sample_id, uuid4()]
    uow.evaluation_run_metrics.list_metrics.return_value = ['custom_bla']
    with patch('syllo_eval.evaluation.evaluation_report.UnitOfWork', return_value=uow):
      report = await EvaluationReportAggregator(cast(Any, object())).build(run.id)
      self.assertEqual(report.dataset.total_samples, 100)
      self.assertEqual(report.summary.samples.total, 2)
      self.assertEqual(report.summary.samples.unprocessed, 1)
      self.assertEqual(report.observed_metrics, [])
      self.assertEqual(report.selected_metrics, ['custom_bla'])
      self.assertEqual(report.metrics[0].coverage.samples_total, 2)
      self.assertEqual(report.metrics[0].coverage.computations_total, 0)
      self.assertEqual(report.metrics[0].coverage.coverage_rate, 0)
      self.assertIsNone(report.metrics[0].scores.mean)
      uow.evaluation_run_plan_samples.list_sample_ids.return_value = []
      uow.evaluation_run_samples.list_by_evaluation_run.return_value = []
      report = await EvaluationReportAggregator(cast(Any, object())).build(run.id)
      self.assertEqual(report.summary.samples.total, 0)
