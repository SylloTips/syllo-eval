"""Latency: how long the agent takes to answer, end to end, and whether it answers within the time the business sets.

A run's end-to-end latency is the duration of its root span, ``agent_root``, from the start of the agent's run to its
end. It is the time that the trace records: time spent before the run starts, such as in a queue, is not in it.

- End-to-end latency: the run's latency in seconds. In the report, the median and the p95 of its scores are the p50 and
  the p95 latency.
- Latency SLA compliance (LSC): 1.0 when the run's latency is at most the threshold L that ``latency_sla_seconds`` sets,
  and 0.0 when it is longer, so the mean score is the share of runs within L.
"""

from collections.abc import Mapping

from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, SpanEvaluationMetric
from syllo_eval.model import GroundTruth, Span


def end_to_end_latency(span: Span) -> float:
  """The seconds from the start of the span to its end."""
  return (span.end_time - span.start_time).total_seconds()


class EndToEndLatencyMetric(SpanEvaluationMetric):
  """The run's end-to-end latency, in seconds."""

  metric_name = 'end_to_end_latency_seconds'
  higher_is_better = False
  metric_description = (
    "Returns the seconds from the start of the agent's run to its end, as its root span records them."
  )

  @property
  def target_span_types(self) -> tuple[str, ...]:
    return ('agent_root',)

  async def compute(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    del ground_truths
    latency = end_to_end_latency(span)
    return MetricComputationResult(score=latency, reasoning=f'The run took {latency} seconds.')


class LatencySlaComplianceMetric(SpanEvaluationMetric):
  """LSC: 1.0 when the run's end-to-end latency is at most the latency SLA, and 0.0 when it is longer."""

  metric_name = 'latency_sla_compliance'
  metric_description = (
    "Scores 1.0 when the run's end-to-end latency is at most the latency SLA, and 0.0 when it is longer."
  )
  requires_latency_sla = True

  def __init__(self, *, latency_sla_seconds: float):
    # Also rejects NaN, which no latency can be compared with.
    if not latency_sla_seconds > 0:
      raise ValueError('latency_sla_seconds must be positive.')
    self._latency_sla_seconds = latency_sla_seconds

  @property
  def target_span_types(self) -> tuple[str, ...]:
    return ('agent_root',)

  async def compute(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    del ground_truths
    latency = end_to_end_latency(span)
    within = latency <= self._latency_sla_seconds
    return MetricComputationResult(
      score=1.0 if within else 0.0,
      reasoning=(
        f'The run took {latency} seconds, {"within" if within else "more than"} the latency SLA of '
        f'{self._latency_sla_seconds} seconds.'
      ),
      # Not ``latency_seconds``: the executor records there how long the computation took.
      metadata={'end_to_end_latency_seconds': latency, 'latency_sla_seconds': self._latency_sla_seconds},
    )
