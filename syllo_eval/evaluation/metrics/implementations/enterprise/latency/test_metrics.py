import unittest
from datetime import timedelta

from syllo_eval.evaluation.metrics.implementations.enterprise.latency import (
  EndToEndLatencyMetric,
  LatencySlaComplianceMetric,
)
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.model import MetricComputationStatus, Span


def _run(seconds: float) -> Span:
  root = span()
  root.span_type = 'agent_root'
  root.end_time = root.start_time + timedelta(seconds=seconds)
  return root


class EndToEndLatencyTest(unittest.IsolatedAsyncioTestCase):
  async def test_the_latency_is_the_duration_of_the_root_span(self) -> None:
    metric = EndToEndLatencyMetric()

    result = await metric.compute(_run(3.25), {})

    self.assertEqual(metric.target_span_types, ('agent_root',))
    self.assertEqual(metric.ground_truth_keys, ())
    self.assertEqual(result.status, MetricComputationStatus.COMPLETED)
    self.assertEqual(result.score, 3.25)
    self.assertEqual(result.reasoning, 'The run took 3.25 seconds.')
    self.assertEqual((await metric.compute(_run(0), {})).score, 0.0)


class LatencySlaComplianceTest(unittest.IsolatedAsyncioTestCase):
  async def test_a_run_complies_up_to_the_threshold_and_not_beyond(self) -> None:
    metric = LatencySlaComplianceMetric(latency_sla_seconds=2.5)

    at_threshold = await metric.compute(_run(2.5), {})
    beyond = await metric.compute(_run(2.500001), {})

    self.assertEqual(metric.target_span_types, ('agent_root',))
    self.assertEqual(at_threshold.score, 1.0)
    self.assertEqual(at_threshold.reasoning, 'The run took 2.5 seconds, within the latency SLA of 2.5 seconds.')
    self.assertEqual(at_threshold.metadata, {'end_to_end_latency_seconds': 2.5, 'latency_sla_seconds': 2.5})
    self.assertEqual(beyond.score, 0.0)
    self.assertEqual(beyond.reasoning, 'The run took 2.500001 seconds, more than the latency SLA of 2.5 seconds.')
    self.assertEqual(beyond.metadata, {'end_to_end_latency_seconds': 2.500001, 'latency_sla_seconds': 2.5})

  def test_the_threshold_must_be_positive(self) -> None:
    for threshold in (0.0, -1.0, float('nan')):
      with self.subTest(threshold=threshold), self.assertRaises(ValueError):
        LatencySlaComplianceMetric(latency_sla_seconds=threshold)

  def test_only_the_compliance_needs_a_threshold(self) -> None:
    self.assertTrue(LatencySlaComplianceMetric.requires_latency_sla)
    self.assertFalse(EndToEndLatencyMetric.requires_latency_sla)
    self.assertFalse(LatencySlaComplianceMetric.requires_judge_client)


if __name__ == '__main__':
  unittest.main()
