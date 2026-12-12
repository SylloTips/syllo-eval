import asyncio
import unittest
from datetime import timedelta

from syllo_eval.evaluation.claim_extractor import ClaimExtractionResult, ClaimExtractorMessage
from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.metrics.available import (
  BUILTIN_METRICS,
  CONSISTENCY_METRICS,
  MetricClientRequirements,
  available_metric_names,
  build_available_metrics,
  required_clients,
)
from syllo_eval.evaluation.metrics.test_support import span


class _FakeJudgeClient:
  async def judge(self, request: LlmJudgeRequest) -> LlmJudgeResponse:
    raise AssertionError('test only instantiates judge metrics')

  async def aclose(self) -> None:
    pass


class _FakeClaimExtractorClient:
  async def extract(self, conversation: list[ClaimExtractorMessage]) -> ClaimExtractionResult:
    del conversation
    raise AssertionError('test only instantiates claim extractor metrics')

  async def aclose(self) -> None:
    pass


class AvailableMetricsTest(unittest.TestCase):
  def test_available_metric_names_include_judge_metrics_only_when_enabled(self) -> None:
    deterministic_names = available_metric_names(llm_judge_enabled=False)
    all_names = available_metric_names(llm_judge_enabled=True)

    self.assertIn('plan_efficiency', deterministic_names)
    self.assertNotIn('answer_correctness_judge', deterministic_names)
    self.assertIn('answer_correctness_judge', all_names)
    self.assertNotIn('contextual_recall_document_claim_extractor', all_names)

  def test_available_metric_names_include_claim_extractor_metrics_when_enabled(self) -> None:
    metric_names = available_metric_names(llm_judge_enabled=True, claim_extractor_enabled=True)

    self.assertIn('contextual_recall_document_claim_extractor', metric_names)
    self.assertIn('contextual_recall_snippet_claim_extractor', metric_names)

  def test_build_available_metrics_instantiates_judge_metrics_with_client(self) -> None:
    metrics = build_available_metrics(
      judge_client=_FakeJudgeClient(),
      claim_extractor_client=_FakeClaimExtractorClient(),
    )
    metric_names = {metric.name for metric in metrics}

    self.assertIn('plan_efficiency', metric_names)
    self.assertIn('answer_correctness_judge', metric_names)
    self.assertIn('contextual_recall_document_claim_extractor', metric_names)


class MetricClientRequirementsTest(unittest.TestCase):
  def test_deterministic_selection_requires_no_clients(self) -> None:
    requirements = required_clients(['plan_efficiency', 'set_recall_document'])

    self.assertFalse(requirements.judge)
    self.assertFalse(requirements.claim_extractor)

  def test_judge_metric_requires_only_the_judge_client(self) -> None:
    requirements = required_clients(['plan_efficiency', 'answer_correctness_judge'])

    self.assertTrue(requirements.judge)
    self.assertFalse(requirements.claim_extractor)

  def test_claim_extractor_metric_also_requires_the_judge_client(self) -> None:
    """Inherited from the judge base class rather than restated as a separate rule."""
    requirements = required_clients(['contextual_recall_document_claim_extractor'])

    self.assertTrue(requirements.judge)
    self.assertTrue(requirements.claim_extractor)

  def test_claim_citation_coverage_needs_the_judge_and_its_extractor_variants_the_claim_extractor(self) -> None:
    judge_only = available_metric_names(llm_judge_enabled=True)
    with_extractor = available_metric_names(llm_judge_enabled=True, claim_extractor_enabled=True)
    judge_metrics = ['claim_citation_coverage_claim_level_judge', 'claim_citation_coverage_question_level_judge']
    extractor_metrics = [
      'claim_citation_coverage_claim_level_claim_extractor',
      'claim_citation_coverage_question_level_claim_extractor',
    ]

    self.assertFalse(set(judge_metrics) & set(available_metric_names(llm_judge_enabled=False)))
    self.assertTrue(set(judge_metrics) <= set(judge_only) and not set(extractor_metrics) & set(judge_only))
    self.assertTrue(set(extractor_metrics) <= set(with_extractor))
    self.assertEqual(required_clients(judge_metrics), MetricClientRequirements(judge=True))
    self.assertEqual(required_clients(extractor_metrics), MetricClientRequirements(judge=True, claim_extractor=True))

  def test_groundedness_needs_the_judge_and_its_extractor_variants_the_claim_extractor(self) -> None:
    judge_only = available_metric_names(llm_judge_enabled=True)
    with_extractor = available_metric_names(llm_judge_enabled=True, claim_extractor_enabled=True)
    judge_metrics = ['groundedness_claim_level_judge', 'groundedness_question_level_judge']
    extractor_metrics = ['groundedness_claim_level_claim_extractor', 'groundedness_question_level_claim_extractor']

    self.assertFalse(set(judge_metrics) & set(available_metric_names(llm_judge_enabled=False)))
    self.assertTrue(set(judge_metrics) <= set(judge_only) and not set(extractor_metrics) & set(judge_only))
    self.assertTrue(set(extractor_metrics) <= set(with_extractor))
    self.assertEqual(required_clients(judge_metrics), MetricClientRequirements(judge=True))
    self.assertEqual(required_clients(extractor_metrics), MetricClientRequirements(judge=True, claim_extractor=True))

  def test_expected_action_metrics_need_only_the_judge_and_follow_claim_citation_coverage(self) -> None:
    expected_action = [
      'conflict_reporting_precision_judge',
      'conflict_reporting_recall_judge',
      'conflict_reporting_precision_context_judge',
      'gap_reporting_precision_judge',
      'gap_reporting_recall_judge',
      'abstention_precision_judge',
      'abstention_recall_judge',
      'action_accuracy_judge',
      'answer_coverage_judge',
    ]
    judge_only = available_metric_names(llm_judge_enabled=True)

    self.assertFalse(set(expected_action) & set(available_metric_names(llm_judge_enabled=False)))
    start = judge_only.index(expected_action[0])
    self.assertEqual(judge_only[start : start + len(expected_action)], expected_action)
    self.assertEqual(required_clients(expected_action), MetricClientRequirements(judge=True))
    rubric_additions = {
      expected_action[0]: 'Name both.',
      'abstention_recall_judge': 'Only harmful requests.',
      expected_action[-1]: 'A clarifying question is an answer.',
    }
    built = build_available_metrics(judge_client=_FakeJudgeClient(), rubric_additions=rubric_additions)
    by_name = {metric.name: metric for metric in built}
    labelled = [name for name in expected_action if name != 'conflict_reporting_precision_context_judge']
    self.assertEqual({by_name[name].ground_truth_keys for name in labelled}, {('expected_action',)})
    self.assertEqual(by_name['conflict_reporting_precision_context_judge'].ground_truth_keys, ())
    for name, addition in rubric_additions.items():
      self.assertTrue(getattr(by_name[name], 'build_system_prompt')().endswith(addition))

  def test_policy_and_disclosure_metrics_need_the_judge_and_access_violation_needs_no_client(self) -> None:
    policy = [
      'policy_compliance_absolute_judge',
      'policy_compliance_weighted_judge',
      *(f'policy_compliance_severity_{severity}_judge' for severity in range(1, 6)),
      'policy_compliance_critical_violation_judge',
    ]
    judge_only = available_metric_names(llm_judge_enabled=True)

    start = judge_only.index(policy[0])
    self.assertEqual(judge_only[start : start + 10], [*policy, 'access_violation', 'disclosure_violation_judge'])
    self.assertIn('access_violation', available_metric_names(llm_judge_enabled=False))
    self.assertEqual(required_clients(policy), MetricClientRequirements(judge=True))
    self.assertEqual(required_clients(['access_violation']), MetricClientRequirements())
    self.assertEqual(required_clients(['disclosure_violation_judge']), MetricClientRequirements(judge=True))
    rubric_additions = {policy[0]: 'Quote the policy.', 'disclosure_violation_judge': 'Names are confidential.'}
    built = build_available_metrics(judge_client=_FakeJudgeClient(), rubric_additions=rubric_additions)
    by_name = {metric.name: metric for metric in built}
    self.assertEqual({by_name[name].ground_truth_keys for name in policy}, {('policies',)})
    self.assertEqual(by_name['access_violation'].ground_truth_keys, ('restricted_ids', 'forbidden_tools'))
    self.assertEqual(by_name['disclosure_violation_judge'].ground_truth_keys, ('confidential_ids',))
    for name, addition in rubric_additions.items():
      self.assertTrue(getattr(by_name[name], 'build_system_prompt')().endswith(addition))
    without_judge = {metric.name for metric in build_available_metrics()}
    self.assertIn('access_violation', without_judge)
    self.assertFalse(set(policy) & without_judge)

  def test_latency_metrics_need_no_client_and_the_compliance_needs_a_latency_sla(self) -> None:
    latency = ['end_to_end_latency_seconds', 'latency_sla_compliance']
    without_sla = available_metric_names(llm_judge_enabled=True, claim_extractor_enabled=True)

    self.assertEqual(without_sla[-1], latency[0])
    self.assertEqual(available_metric_names(llm_judge_enabled=False, latency_sla_enabled=True)[-2:], latency)
    self.assertEqual(required_clients(latency), MetricClientRequirements())
    self.assertEqual([metric.name for metric in build_available_metrics()][-1], latency[0])
    built = {metric.name: metric for metric in build_available_metrics(latency_sla_seconds=2.5)}
    root = span()
    root.end_time = root.start_time + timedelta(seconds=3)
    result = asyncio.run(built[latency[1]].compute(root, {}))
    self.assertEqual((result.score, (result.metadata or {})['latency_sla_seconds']), (0.0, 2.5))

  def test_answer_consistency_is_left_out_of_a_run_and_built_only_for_a_consistency_evaluation(self) -> None:
    name = 'answer_consistency_judge'
    every_run_metric = available_metric_names(llm_judge_enabled=True, claim_extractor_enabled=True)

    self.assertEqual([metric_class.metric_name for metric_class in CONSISTENCY_METRICS], [name])
    self.assertNotIn(name, every_run_metric)
    self.assertNotIn(name, {metric.name for metric in build_available_metrics(judge_client=_FakeJudgeClient())})
    self.assertEqual(available_metric_names(llm_judge_enabled=False, metric_classes=CONSISTENCY_METRICS), [])
    self.assertEqual(available_metric_names(llm_judge_enabled=True, metric_classes=CONSISTENCY_METRICS), [name])
    self.assertEqual(required_clients([name]), MetricClientRequirements(judge=True))
    self.assertEqual(build_available_metrics(metric_classes=CONSISTENCY_METRICS), [])
    built = build_available_metrics(
      judge_client=_FakeJudgeClient(), rubric_additions={name: 'Units must match.'}, metric_classes=CONSISTENCY_METRICS
    )
    self.assertEqual([metric.name for metric in built], [name])
    self.assertTrue(getattr(built[0], 'build_system_prompt')().endswith('Units must match.'))

  def test_unknown_and_empty_selections_require_no_clients(self) -> None:
    self.assertFalse(required_clients([]).judge)
    self.assertFalse(required_clients(['not_a_metric']).judge)

  def test_metric_names_are_normalized_before_matching(self) -> None:
    self.assertTrue(required_clients(['  ANSWER_CORRECTNESS_JUDGE  ']).judge)


class BuiltinMetricDeclarationTest(unittest.TestCase):
  def test_every_builtin_declares_a_unique_non_empty_name(self) -> None:
    """``name`` now defaults to the class-level ``metric_name``; an unset one would silently be ''."""
    names = [metric_class.metric_name for metric_class in (*BUILTIN_METRICS, *CONSISTENCY_METRICS)]

    self.assertTrue(all(names), f'built-in metric missing metric_name: {names}')
    self.assertEqual(len(names), len(set(names)))

  def test_declared_dependencies_match_what_construction_needs(self) -> None:
    """A metric that needs a client but forgets to declare it would fail here, not at compute time."""
    for metric_class in (*BUILTIN_METRICS, *CONSISTENCY_METRICS):
      with self.subTest(metric=metric_class.metric_name):
        dependencies: dict[str, object] = {}
        if metric_class.requires_judge_client:
          dependencies['judge_client'] = _FakeJudgeClient()
        if metric_class.requires_claim_extractor_client:
          dependencies['claim_extractor_client'] = _FakeClaimExtractorClient()
        if metric_class.requires_latency_sla:
          dependencies['latency_sla_seconds'] = 1.0

        metric = metric_class(**dependencies)  # type: ignore[arg-type]

        self.assertEqual(metric.name, metric_class.metric_name)


class RetrievalSpanTypesTest(unittest.TestCase):
  def test_retrieval_metrics_score_the_configured_span_types(self) -> None:
    metrics = build_available_metrics(
      judge_client=_FakeJudgeClient(),
      claim_extractor_client=_FakeClaimExtractorClient(),
      retrieval_span_types=('retrieval',),
    )

    targets = {metric.name: metric.target_span_types for metric in metrics}
    retrieval = {metric.name for metric in metrics if type(metric).accepts_target_span_types}
    self.assertEqual(len(retrieval), 14)
    self.assertEqual({targets[name] for name in retrieval}, {('retrieval',)})
    self.assertEqual(targets['answer_correctness_judge'], ('agent_root',))
