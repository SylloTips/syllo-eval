import random
import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest import mock
from uuid import UUID, uuid4

import numpy as np

from syllo_eval.model import (
  EvaluationRun,
  EvaluationRunSample,
  EvaluationSampleStatus,
  EvaluationStatus,
  MetricComputation,
  MetricComputationStatus,
  MetricTargetingMode,
)

import hashlib
import json
import tempfile
from pathlib import Path

from agentevals_baseline import AgentEvalsTrajectoryAccuracy
from analysis import (
  answers,
  attribution,
  enterprise,
  judge_agreement,
  multi_gold,
  plans,
  relevance,
  runs,
  scores,
  significance,
  trace_length,
)
from analysis.context_length import length_rows
from analysis.costs import subtract_reused
from analysis.known_order import order_rows
from analysis.labels import cp_pairs
from analysis.power import RESAMPLES, SEED, bootstrap_p_value, holm, power_rows
from analysis.rankings import ranking_rows
from analysis.relevance import Decision, decisions, summary
from analysis.retest import retest_rows
from analysis.runs import (
  JUDGE,
  LONG_RECALL,
  judge_runs,
  latest_attempts,
  long_recall_samples,
  reportable_runs,
  rounded,
)
from analysis.scores import LABELS, question_scores, run_scores
from analysis.scores import summary as score_summary
from config import Configuration, JudgePrices
from openevals_baseline import (
  OpenEvalsCorrectness,
  OpenEvalsGoldClaimsGroundedness,
  OpenEvalsOrbitalsClaimsGroundedness,
  OpenEvalsPlanAdherence,
  OpenEvalsRetrievalRelevance,
)
from promptfoo_baseline import (
  PromptfooContextRelevance,
  PromptfooFactuality,
  PromptfooGoldClaimsContextRecall,
  PromptfooOrbitalsClaimsContextRecall,
)
from strands_baseline import StrandsCorrectness, StrandsGoalSuccess

CONFIGURATIONS = [
  Configuration(id='erb/react/gpt', benchmark='erb', agent='react', model='gpt'),
  Configuration(id='erb/odr/gpt', benchmark='erb', agent='odr', model='gpt'),
]
START = datetime(2026, 11, 1, tzinfo=UTC)


SOURCE = uuid4()


def _run(metadata: dict[str, Any] | None, source: UUID = SOURCE, minutes: int = 0) -> EvaluationRun:
  return EvaluationRun(
    id=uuid4(),
    agent_id=uuid4(),
    dataset_id=uuid4(),
    status=EvaluationStatus.COMPLETED,
    start_time=START + timedelta(minutes=minutes),
    source_run_id=source,
    metadata=metadata,
  )


def _run_sample(sample: UUID, status: EvaluationSampleStatus = EvaluationSampleStatus.COMPLETED) -> EvaluationRunSample:
  return EvaluationRunSample(id=uuid4(), evaluation_run_id=uuid4(), sample_id=sample, status=status)


def _computation(
  run_sample: UUID, span: str, verdicts: list[tuple[str, bool]] | None, failure: str | None = None
) -> MetricComputation:
  computation = _unit(run_sample, 'contextual_precision_document_judge_sc', failure=failure)
  computation.span_ids = [span]
  if not failure:
    computation.metadata = {'rank_results': [{'retrieved_id': doc, 'relevant': ok} for doc, ok in verdicts or []]}
  return computation


class JudgeRunsTest(unittest.TestCase):
  def test_selects_the_arms_in_config_order_and_skips_collection_and_pilot_runs(self) -> None:
    odr = _run({'arm': 'main', 'configuration': 'erb/odr/gpt', 'repetition': 1})
    react_sc = _run({'arm': 'sc', 'configuration': 'erb/react/gpt', 'repetition': 1})
    react = _run({'arm': 'main', 'configuration': 'erb/react/gpt', 'repetition': 1, 'step': 'judge:s:main:1'})
    pilot = _run({'arm': 'main', 'configuration': 'erb/react/gpt', 'repetition': 1, 'step': 'judge:s:main:1:pilot'})
    deepeval = _run({'arm': 'deepeval', 'configuration': 'erb/react/gpt', 'repetition': 1})
    collection = _run({'configuration': 'erb/react/gpt'})
    collection.source_run_id = None

    found = judge_runs([odr, react_sc, react, pilot, deepeval, collection], CONFIGURATIONS, {'main', 'sc'})

    self.assertEqual([run.run_ids for run in found], [(react.id,), (react_sc.id,), (odr.id,)])
    self.assertEqual([run.reported for run in found], [True, True, False])

  def test_a_second_judge_s_pilot_runs_are_left_out(self) -> None:
    metadata = {'arm': 'main@qwen4', 'configuration': 'erb/react/gpt', 'repetition': 1}
    pilots = [
      _run({**metadata, 'step': 'judge:s:main:1@qwen4:pilot'}),
      _run({**metadata, 'step': 'judge:s:main:1:precision:pilot@qwen4'}),
    ]
    full = _run({**metadata, 'step': 'judge:s:main:1:precision@qwen4'})
    token = JUDGE.set('qwen4')
    try:
      (found,) = judge_runs([*pilots, full], CONFIGURATIONS, {'main'})
    finally:
      JUDGE.reset(token)

    self.assertEqual(found.run_ids, (full.id,))

  def test_runs_on_a_pilot_dataset_are_left_out(self) -> None:
    pilot_dataset = uuid4()
    pilot_collection = _run(None)
    pilot_collection.source_run_id, pilot_collection.dataset_id = None, pilot_dataset
    metadata = {'arm': 'deepeval', 'configuration': 'erb/react/gpt', 'repetition': 1}
    on_pilot = _run(metadata, source=pilot_collection.id)
    on_pilot.dataset_id = pilot_dataset
    full = _run(metadata)

    (found,) = judge_runs(
      reportable_runs([pilot_collection, on_pilot, full], {pilot_dataset}), CONFIGURATIONS, {'deepeval'}
    )

    self.assertEqual(found.run_ids, (full.id,))

  def test_retries_join_their_step_in_start_order(self) -> None:
    metadata = {'arm': 'main', 'configuration': 'erb/react/gpt', 'repetition': 2}
    retry = _run({**metadata, 'step': 'judge:s:main:2:retry-1'}, minutes=5)
    first = _run({**metadata, 'step': 'judge:s:main:2'})

    (found,) = judge_runs([retry, first], CONFIGURATIONS, {'main'})

    self.assertEqual((found.run_ids, found.source_run_id), ((first.id, retry.id), SOURCE))

  def test_crgs_runs_are_the_main_arm_s_first_recall_v2_pass(self) -> None:
    main = _run({'arm': 'main', 'configuration': 'erb/react/gpt', 'repetition': 1})
    crgs = _run({'arm': 'crgs', 'configuration': 'erb/react/gpt', 'repetition': 1}, minutes=5)

    (found,) = judge_runs([crgs, main], CONFIGURATIONS, {'main'})

    self.assertEqual((found.arm, found.run_ids), ('main', (main.id, crgs.id)))

  def test_a_second_judge_s_runs_stand_for_their_arm_only_when_it_is_selected(self) -> None:
    campaign = _run({'arm': 'main', 'configuration': 'erb/react/gpt', 'repetition': 1})
    second = _run({'arm': 'main@qwen4', 'configuration': 'erb/react/gpt', 'repetition': 1})

    (by_campaign,) = judge_runs([campaign, second], CONFIGURATIONS, {'main'})
    token = JUDGE.set('qwen4')
    try:
      (by_second,) = judge_runs([campaign, second], CONFIGURATIONS, {'main'})
      (still_campaign,) = judge_runs([campaign, second], CONFIGURATIONS, {'main'}, campaign=True)
    finally:
      JUDGE.reset(token)

    self.assertEqual((by_campaign.run_ids, by_second.run_ids, by_second.arm), ((campaign.id,), (second.id,), 'main'))
    self.assertEqual(still_campaign.run_ids, (campaign.id,))

  def test_runs_of_one_step_on_different_source_runs_are_an_error(self) -> None:
    metadata = {'arm': 'main', 'configuration': 'erb/react/gpt', 'repetition': 2}
    with self.assertRaisesRegex(ValueError, 'several source runs'):
      judge_runs([_run(metadata), _run(metadata, source=uuid4())], CONFIGURATIONS, {'main'})


class LatestAttemptsTest(unittest.TestCase):
  def test_each_sample_comes_from_the_latest_run_that_completed_it_with_the_metric(self) -> None:
    kept, retried, unfinished = uuid4(), uuid4(), uuid4()
    first = [_run_sample(kept), _run_sample(retried)]
    second = [_run_sample(retried), _run_sample(kept, EvaluationSampleStatus.FAILED)]
    third = [_run_sample(kept), _run_sample(unfinished, EvaluationSampleStatus.FAILED)]
    computations = [
      [_computation(first[0].id, 'a', []), _computation(first[1].id, 'a', [])],
      [_computation(second[0].id, 'b', []), _computation(second[1].id, 'b', [])],
      [_computation(third[1].id, 'c', [])],
    ]
    answer_only = _computation(third[0].id, 'c', [])
    answer_only.metric = 'answer_correctness_judge'
    computations[2].append(answer_only)

    found, sample_ids = latest_attempts(
      list(zip((first, second, third), computations)),
      {'contextual_precision_document_judge_sc', 'answer_correctness_judge'},
    )

    self.assertEqual(
      sorted((sample_ids[c.evaluation_run_sample_id], c.metric[0], c.span_ids[0]) for c in found),
      sorted([(kept, 'c', 'a'), (retried, 'c', 'b'), (kept, 'a', 'c')]),
    )


class LongRecallTest(unittest.IsolatedAsyncioTestCase):
  async def test_long_questions_leave_contextual_recall_and_no_other_metric(self) -> None:
    long, short = uuid4(), uuid4()
    uow = mock.MagicMock()
    uow.__aenter__.return_value = uow
    uow.ground_truths.list_by_key = mock.AsyncMock(
      return_value=[
        SimpleNamespace(sample_id=sample, ground_truth_value={'claims': [{'id': f'{key}-f01'}]})
        for sample, key in ((long, 'qst_1'), (short, 'qst_2'))
      ]
    )
    with mock.patch.object(runs, 'UnitOfWork', return_value=uow):
      skipped = await long_recall_samples(mock.Mock(), {'erb/react/gpt': ['qst_1']})
      with self.assertRaisesRegex(ValueError, 'qst_9'):
        await long_recall_samples(mock.Mock(), {'erb/react/gpt': ['qst_9']})
    self.assertEqual(skipped, {'erb/react/gpt': frozenset({long})})

    recall, answer = 'contextual_recall_gold_claims_siblings_question', 'answer_correctness_judge'
    units = [_unit(sample, metric, score=1.0) for sample in (long, short) for metric in (recall, answer)]
    ids = {long: long, short: short}
    (run,) = judge_runs(
      [_run({'arm': 'main', 'configuration': 'erb/react/gpt', 'repetition': 1})], CONFIGURATIONS, {'main'}
    )
    token = LONG_RECALL.set(skipped)
    try:
      with mock.patch.object(scores, 'load_attempts', mock.AsyncMock(side_effect=[(units, ids), ([], ids)])):
        found = await run_scores(mock.Mock(), run, {})
      with (
        mock.patch.object(attribution, 'load_attempts', mock.AsyncMock(side_effect=[(units[::2], ids), ([], ids)])),
        mock.patch.object(attribution, 'UnitOfWork', return_value=uow),
        mock.patch.object(attribution, 'decisions', side_effect=lambda computations, *_: computations),
      ):
        decided = await attribution.run_decisions(mock.Mock(), run, {})
    finally:
      LONG_RECALL.reset(token)

    self.assertEqual((set(found['CR']), set(found['AC'])), ({short}, {long, short}))
    self.assertEqual(decided, [units[2]])


class RelevanceDecisionsTest(unittest.TestCase):
  def setUp(self) -> None:
    self.sample, self.unlabeled = uuid4(), uuid4()
    self.run_sample, self.unlabeled_run_sample = uuid4(), uuid4()
    self.sample_ids = {self.run_sample: self.sample, self.unlabeled_run_sample: self.unlabeled}
    self.gold = {self.sample: frozenset({'g1', 'g2'}), self.unlabeled: frozenset()}
    self.starts = {'early': START, 'late': START + timedelta(seconds=5), 'failed': START + timedelta(seconds=9)}

  def test_keeps_the_first_occurrence_of_each_document_by_search_order(self) -> None:
    computations = [
      _computation(self.run_sample, 'late', [('g1', False), ('d1', True)]),
      _computation(self.run_sample, 'early', [('d1', False), ('g1', True)]),
      _computation(self.unlabeled_run_sample, 'early', [('d2', True)]),
    ]

    found = decisions(computations, self.sample_ids, self.starts, self.gold, {})

    self.assertEqual(
      sorted(found, key=lambda decision: decision.item_id),
      [Decision(self.sample, 'd1', False, False), Decision(self.sample, 'g1', True, True)],
    )

  def test_a_failed_unit_counts_each_document_of_its_ranking_as_wrong(self) -> None:
    computations = [_computation(self.run_sample, 'failed', None, failure='truncated')]

    found = decisions(computations, self.sample_ids, self.starts, self.gold, {'failed': ['g2', 'd3']})

    self.assertEqual(found, [Decision(self.sample, 'g2', False, True), Decision(self.sample, 'd3', True, False)])

  def test_an_infrastructure_failure_stops_the_analysis(self) -> None:
    computations = [_computation(self.run_sample, 'failed', None, failure='provider')]
    with self.assertRaisesRegex(ValueError, 'score it again'):
      decisions(computations, self.sample_ids, self.starts, self.gold, {})

  def test_summary_shares_and_kappa(self) -> None:
    sample = uuid4()
    rows = [
      Decision(sample, 'g1', True, True),
      Decision(sample, 'g2', False, True),
      Decision(sample, 'd1', True, False),
      Decision(sample, 'd2', False, False),
      Decision(sample, 'd3', False, False),
      Decision(sample, 'd4', False, False),
    ]

    result = summary(rows)

    self.assertEqual((result['questions'], result['gold'], result['other']), (1, 2, 4))
    self.assertEqual((result['gold_accepted'], result['other_accepted']), (0.5, 0.25))
    self.assertAlmostEqual(result['kappa'], 0.25)


def _unit(
  run_sample: UUID,
  metric: str,
  score: float | None = None,
  skip: str | None = None,
  failure: str | None = None,
  ranked: list[str] | None = None,
) -> MetricComputation:
  status = (
    MetricComputationStatus.FAILED
    if failure
    else MetricComputationStatus.SKIPPED
    if skip
    else MetricComputationStatus.COMPLETED
  )
  return MetricComputation(
    id=uuid4(),
    evaluation_run_sample_id=run_sample,
    metric=metric,
    targeting_mode=MetricTargetingMode.SINGLE,
    target_span_type='retrieval',
    score=score,
    status=status,
    error_message=skip,
    metadata={'failure': failure} if failure else {'ranked_ids': ranked} if ranked else None,
  )


class QuestionScoresTest(unittest.TestCase):
  LABELS = {'cp': 'CP', 'cr': 'CR', 'ac': 'AC', 'pc': 'PC', 'ndcg': 'NDCG@10'}

  def _scores(self, units: dict[str, list[tuple[str, dict[str, Any]]]], gold: dict[str, frozenset[str]]) -> dict:
    run_samples = {name: uuid4() for name in units}
    computations = [
      _unit(run_samples[name], metric, **kwargs) for name, group in units.items() for metric, kwargs in group
    ]
    found = question_scores(
      computations,
      {rs: rs for rs in run_samples.values()},
      self.LABELS,
      {run_samples[name]: labels for name, labels in gold.items()},
    )
    names = {rs: name for name, rs in run_samples.items()}
    return {label: {names[sample]: score for sample, score in by_sample.items()} for label, by_sample in found.items()}

  def test_each_question_weighs_the_same_whatever_its_number_of_searches(self) -> None:
    found = self._scores(
      {
        'one': [('cp', {'score': 0.9}), ('ndcg', {'score': 0.6, 'ranked': ['x', 'g']})],
        'many': [
          *[('cp', {'score': 0.1})] * 4,
          ('ndcg', {'score': 0.2, 'ranked': ['g']}),
          ('ndcg', {'score': 0.4, 'ranked': ['x', 'y', 'g']}),
        ],
      },
      {'one': frozenset({'g'}), 'many': frozenset({'g'})},
    )

    self.assertEqual(found['CP'], {'one': 0.9, 'many': 0.1})
    self.assertAlmostEqual(found['NDCG@10']['many'], 0.3)
    self.assertEqual(found['Gold CP']['one'], 0.5)
    self.assertAlmostEqual(found['Gold CP']['many'], 2 / 3)

  def test_skips_score_zero_or_leave_the_question_out_as_the_methodology_says(self) -> None:
    no_search = 'No spans found for target span type "retrieval".'
    found = self._scores(
      {
        'no_search': [('cp', {'skip': no_search}), ('ndcg', {'skip': no_search}), ('cr', {'score': 0.0})],
        'no_gold': [('cp', {'skip': no_search}), ('ndcg', {'skip': no_search})],
        'unreadable': [
          ('cp', {'score': 0.8}),
          ('cr', {'skip': 'Document retrieval unavailable: unreadable search outputs: x'}),
        ],
        'no_answer': [('ac', {'skip': 'Trace does not provide an answer.'})],
        'no_plan': [('pc', {'skip': 'Missing required ground truth: expected_plan.'})],
        'failed': [
          ('cp', {'score': 1.0}),
          ('cp', {'failure': 'misaligned'}),
          ('ac', {'failure': 'context_overflow'}),
        ],
        'all_failed': [('cr', {'failure': 'timeout'})],
      },
      {name: frozenset({'g'}) for name in ('no_search', 'unreadable', 'failed')},
    )

    self.assertEqual(found['CP'], {'no_search': 0.0, 'no_gold': 0.0, 'failed': 1.0})
    self.assertEqual(found['NDCG@10'], {'no_search': 0.0})
    self.assertEqual(found['Gold CP'], {'no_search': 0.0})
    self.assertEqual(found['CR'], {'no_search': 0.0})
    self.assertEqual(found['AC'], {'no_answer': 0.0})
    self.assertNotIn('PC', found)

  def test_baseline_metrics_score_as_the_metric_they_are_compared_with(self) -> None:
    baselines = (
      OpenEvalsRetrievalRelevance,
      OpenEvalsGoldClaimsGroundedness,
      OpenEvalsOrbitalsClaimsGroundedness,
      OpenEvalsCorrectness,
      OpenEvalsPlanAdherence,
      AgentEvalsTrajectoryAccuracy,
      PromptfooContextRelevance,
      PromptfooGoldClaimsContextRecall,
      PromptfooOrbitalsClaimsContextRecall,
      PromptfooFactuality,
      StrandsCorrectness,
      StrandsGoalSuccess,
    )

    self.assertEqual(
      [LABELS[metric.metric_name] for metric in baselines],
      ['CP', 'CR', 'CR', 'AC', 'PC', 'PC', 'CP', 'CR', 'CR', 'AC', 'AC', 'PC'],
    )
    self.assertLessEqual(
      {OpenEvalsRetrievalRelevance.metric_name, PromptfooContextRelevance.metric_name}, relevance.CP_METRICS
    )
    self.assertLessEqual(
      {OpenEvalsGoldClaimsGroundedness.metric_name, PromptfooGoldClaimsContextRecall.metric_name},
      attribution.CR_METRICS,
    )
    self.assertLessEqual(
      {OpenEvalsPlanAdherence.metric_name, AgentEvalsTrajectoryAccuracy.metric_name, StrandsGoalSuccess.metric_name},
      plans.PC_METRICS,
    )

  def test_set_recall_on_cr_keeps_only_the_questions_cr_scores(self) -> None:
    scored, other = uuid4(), uuid4()
    result = score_summary({'CR': {scored: 0.5}, 'R': {scored: 1.0, other: 0.0}})

    self.assertEqual((result['R'], result['R questions']), (0.5, 2))
    self.assertEqual((result['R on CR'], result['R on CR questions']), (1.0, 1))

  def test_an_infrastructure_failure_stops_the_analysis(self) -> None:
    with self.assertRaisesRegex(ValueError, 'score it again'):
      self._scores({'q': [('cr', {'failure': 'provider'})]}, {})


class RankingsTest(unittest.TestCase):
  def test_ranks_the_table_3_scores_and_compares_them_with_tau_b(self) -> None:
    q1, q2 = uuid4(), uuid4()
    scores = {
      'a': {'CP': {q1: 0.9}, 'NDCG@10': {q1: 0.8}, 'CR': {q1: 0.5}, 'R': {q1: 1.0}},
      'b': {'CP': {q1: 0.5}, 'NDCG@10': {q1: 0.2}, 'CR': {q1: 0.4}, 'R': {q1: 1.0}},
      'c': {'CP': {q1: 0.1, q2: 0.3}, 'NDCG@10': {q1: 0.4}, 'CR': {q1: 0.1}, 'R': {q1: 0.0}},
    }
    rows = {row['metric']: row for row in ranking_rows({('erb', 'main', 1): scores}, {'erb': ['a', 'b', 'c']})}

    self.assertEqual(rows['CP']['questions'], {'a': 1, 'b': 1, 'c': 2})
    self.assertAlmostEqual(rows['CP']['means']['c'], 0.2)
    self.assertAlmostEqual(rows['CP']['tau_b']['NDCG@10'], 1 / 3)
    self.assertEqual(rows['R']['ranks'], {'a': 1, 'b': 1, 'c': 3})
    self.assertAlmostEqual(rows['CR']['tau_b']['R'], 2 / 6**0.5)
    self.assertEqual(rows['NDCG@10']['tau_b'], {})

  def test_a_missing_configuration_leaves_no_tau(self) -> None:
    q = uuid4()
    scores = {'a': {'CP': {q: 0.9}, 'NDCG@10': {q: 0.8}}, 'b': {'CP': {q: 0.5}}}
    rows = {row['metric']: row for row in ranking_rows({('erb', 'main', 1): scores}, {'erb': ['a', 'b', 'c']})}

    self.assertEqual(rows['CP']['ranks'], {'a': 1, 'b': 2, 'c': None})
    self.assertEqual(rows['CP']['tau_b'], {'NDCG@10': None})


class PowerTest(unittest.TestCase):
  def test_holm_corrects_the_p_values_together(self) -> None:
    self.assertEqual([round(p, 9) for p in holm([0.01, 0.04, 0.03])], [0.03, 0.06, 0.06])

  def test_power_is_the_share_of_pairs_that_differ_after_holm(self) -> None:
    questions = [uuid4() for _ in range(30)]
    alternating = {q: float(i % 2) for i, q in enumerate(questions)}
    scores = {
      'a': {'CP': dict.fromkeys(questions, 1.0)},
      'b': {'CP': alternating},
      'c': {'CP': dict(list(alternating.items())[:-1])},
    }
    [row] = power_rows({('erb', 'main', 1): scores}, {'erb': ['a', 'b', 'c']})

    self.assertEqual([pair['questions'] for pair in row['pairs']], [30, 29, 29])
    self.assertEqual((row['significant'], row['pairs'][2]['p']), (2, 1.0))
    self.assertAlmostEqual(row['power'], 2 / 3)

  def test_resampled_means_that_tie_the_observed_one_count_as_extreme(self) -> None:
    tenths = np.array([1, 2, 0, -1, 3, 0, 1, -2])
    sums = tenths[np.random.default_rng(SEED).integers(0, len(tenths), (RESAMPLES, len(tenths)))].sum(axis=1)
    exact = (np.sum(np.abs(sums - tenths.sum()) >= abs(tenths.sum())) + 1) / (RESAMPLES + 1)

    self.assertEqual(bootstrap_p_value(tenths / 10, np.random.default_rng(SEED)), exact)

  def test_power_is_undefined_without_two_shared_questions_for_every_pair(self) -> None:
    q1, q2, q3 = uuid4(), uuid4(), uuid4()
    disjoint = {'a': {'CP': {q1: 1.0, q2: 0.0}}, 'b': {'CP': {q3: 0.0}}}
    [row] = power_rows({('erb', 'main', 1): disjoint}, {'erb': ['a', 'b']})
    [single] = power_rows({('erb', 'main', 1): {'a': disjoint['a']}}, {'erb': ['a']})

    self.assertEqual((row['pairs'][0]['difference'], row['pairs'][0]['p'], row['power']), (None, None, None))
    self.assertEqual((single['pairs'], single['power']), ([], None))


class KnownOrderTest(unittest.TestCase):
  def test_compares_each_metric_with_the_degradation_order(self) -> None:
    q = uuid4()
    runs = {
      ('erb/react/gpt', 'main', 1): {
        0.0: {'R': {q: 0.9}, 'AC': {q: 0.5}},
        0.25: {'R': {q: 0.6}, 'AC': {q: 1.0}},
        0.5: {'R': {q: 0.3}},
      }
    }
    rows = {row['metric']: row for row in order_rows(runs, {'erb/react/gpt': [0.0, 0.25, 0.5]})}

    self.assertEqual(rows['R']['tau_b'], 1.0)
    self.assertAlmostEqual(rows['R']['drop'], -2 / 3)
    self.assertEqual((rows['AC']['means'][0.5], rows['AC']['tau_b'], rows['AC']['drop']), (None, None, None))


class RetestTest(unittest.TestCase):
  def test_pairs_the_same_items_across_passes_and_averages_only_complete_triples(self) -> None:
    first = {('erb/react/gpt', SOURCE, claim): accepted for claim, accepted in zip('abcd', (True, False, True, False))}
    third = {**dict(zip(first, (True, False, False, True))), ('erb/react/gpt', SOURCE, 'e'): True}
    values: dict[tuple[str, str, int], dict[Any, Any]] = {
      ('erb', 'Attribution', 1): first,
      ('erb', 'Attribution', 2): first,
      ('erb', 'Attribution', 3): third,
      ('erb', 'CR', 1): {'x': 0.1, 'y': 0.5, 'z': 0.9},
      ('erb', 'CR', 2): {'x': 0.2, 'y': 0.6, 'z': 1.0},
      ('erb', 'AC', 1): {'x': 1.0, 'y': 1.0},
      ('erb', 'AC', 2): {'x': 1.0, 'y': 1.0},
      ('erb', 'AC', 3): {'x': 1.0},
    }

    rows = [
      (row['measure'], row['statistic'], row['pair'], row['items'], rounded(row['agreement']))
      for row in retest_rows(values)
    ]

    self.assertEqual(
      rows,
      [
        ('Attribution', 'κ', '1-2', 4, '1.000'),
        ('Attribution', 'κ', '1-3', 4, '0.000'),
        ('Attribution', 'κ', '2-3', 4, '0.000'),
        ('Attribution', 'κ', 'mean', None, '0.333'),
        ('CR', 'ρ', '1-2', 3, '1.000'),
        ('AC', 'ρ', '1-2', 2, '–'),
        ('AC', 'ρ', '1-3', 1, '–'),
        ('AC', 'ρ', '2-3', 1, '–'),
      ],
    )


class JudgeAgreementTest(unittest.IsolatedAsyncioTestCase):
  async def test_compares_each_run_of_the_second_judge_with_the_campaign_s_first_pass_of_its_arm(self) -> None:
    campaign = _run({'arm': 'main', 'configuration': 'erb/react/gpt', 'repetition': 1})
    retest = _run({'arm': 'main', 'configuration': 'erb/react/gpt', 'repetition': 2})
    unjudged = _run({'arm': 'sc', 'configuration': 'erb/react/gpt', 'repetition': 1})
    second = _run({'arm': 'main@qwen4', 'configuration': 'erb/react/gpt', 'repetition': 1})
    unreported = _run({'arm': 'main@qwen4', 'configuration': 'erb/odr/gpt', 'repetition': 1})
    values = {
      campaign.id: {('erb', 'CR'): {'a': 0.1, 'b': 0.5, 'c': 0.9}, ('erb', 'Attribution'): {'x': True, 'y': False}},
      second.id: {
        ('erb', 'CR'): {'a': 0.2, 'b': 0.4, 'c': 0.8, 'd': 0.3},
        ('erb', 'Attribution'): {'x': True, 'y': False},
        ('erb', 'AC'): {'a': 1.0},
      },
    }
    read = mock.AsyncMock(side_effect=lambda db, run, gold: values[run.run_ids[0]])
    with (
      mock.patch.object(
        judge_agreement,
        'finished_runs',
        mock.AsyncMock(return_value=[campaign, retest, unjudged, second, unreported]),
      ),
      mock.patch.object(judge_agreement, 'gold_documents', mock.AsyncMock(return_value={})),
      mock.patch.object(judge_agreement, 'run_values', read),
    ):
      with self.assertRaisesRegex(ValueError, 'pass --judge'):
        await judge_agreement.judge_agreement(mock.Mock(), CONFIGURATIONS, {'main', 'sc'})
      token = JUDGE.set('qwen4')
      try:
        rows = await judge_agreement.judge_agreement(mock.Mock(), CONFIGURATIONS, {'main', 'sc'})
      finally:
        JUDGE.reset(token)

    self.assertEqual({call.args[1].run_ids[0] for call in read.await_args_list}, {campaign.id, second.id})
    self.assertEqual(
      [(row['arm'], row['measure'], row['statistic'], row['items'], rounded(row['agreement'])) for row in rows],
      [('main', 'Attribution', 'κ', 2, '1.000'), ('main', 'CR', 'ρ', 3, '1.000')],
    )


class AnswersTest(unittest.TestCase):
  def _write_annotations(self, directory: Path, letters: str, loaded: str) -> None:
    packet = json.dumps(
      [{'item_id': f'I{n}', 'question': f'q{n}', 'expected_answer': 'e', 'agent_answer': f'a{n}'} for n in (1, 2)]
    ).encode()
    digest = hashlib.sha256(packet).hexdigest()
    (directory / 'task1-items.json').write_bytes(packet)
    (directory / 'coordinator-key.csv').write_text(
      'item_id,configuration,collection_run_id,trace_id,sample_key\n' + ''.join(f'I{n},c,r,t{n},s{n}\n' for n in (1, 2))
    )
    (directory / 'answers.jsonl').write_text(
      ''.join(
        json.dumps(
          {
            'trace_id': f't{n}',
            'configuration': 'c',
            'collection_run_id': 'r',
            'sample_key': f's{n}',
            'question': f'q{n}',
            'agent_answer': f'a{n}',
          }
        )
        + '\n'
        for n in (1, 2)
      )
    )
    grades = {f'I{n}': {'grade': 1, 'comment': '', 'flagged': False} for n in (1, 2)}
    for letter in letters:
      (directory / f'erb-task1-{letter}-2026-12-14T0000.json').write_text(
        json.dumps({'packet': digest, 'grades': grades})
      )
    files = {letter: {'grades': grades} for letter in loaded}
    (directory / 'erb-task1-ties-2026-12-14T0000.json').write_text(
      json.dumps({'packet': digest, 'files': files, 'finals': {}})
    )

  def test_reads_one_export_for_each_annotator_letter_it_finds(self) -> None:
    with tempfile.TemporaryDirectory() as folder:
      self._write_annotations(Path(folder), 'ABCDE', 'ABCDE')
      humans = answers.read_annotations(Path(folder))[0]
    self.assertEqual(sorted(humans), list('ABCDE'))

  def test_the_exports_are_two_or_more_and_the_ones_the_tie_break_loaded(self) -> None:
    for letters, loaded, message in (('ABCD', 'ABCDE', 'tie-break loaded'), ('A', 'A', 'two or more')):
      with self.subTest(letters=letters), tempfile.TemporaryDirectory() as folder:
        self._write_annotations(Path(folder), letters, loaded)
        with self.assertRaisesRegex(ValueError, message):
          answers.read_annotations(Path(folder))

  def test_splits_follow_the_number_of_annotators(self) -> None:
    votes = {'I1': (1, 1, 1, 1, 1), 'I2': (1, 1, 1, 1, 0), 'I3': (1, 1, 1, 0, 0), 'I4': (0, 0, 0, 0, 1)}
    humans = {letter: {item: grades[i] for item, grades in votes.items()} for i, letter in enumerate('ABCDE')}
    rows = answers.human_rows(humans, set(), {}, answers.final_grades(humans, set(), {}))
    counts = {row['reference']: row['items'] for row in rows if row['statistic'] == 'items'}
    self.assertEqual(counts, {'5–0': 1, '4–1': 2, '3–2': 1, 'flagged': 0, 'tie-break': 0})
    self.assertEqual(sum(row['statistic'] == 'ρ' and row['rater'] in humans for row in rows), 10)


class EnterpriseTest(unittest.IsolatedAsyncioTestCase):
  KEYS: enterprise.Votes = {
    'groundedness': {('r1', 'c1'): 0, ('r1', 'c2'): 0, ('r2', 'c1'): 0, ('r2', 'c2'): 0},
    'regression_improvement': {('r1', 'pair'): 0, ('r2', 'pair'): 0},
  }

  def _write(
    self, directory: Path, name: str, annotator: str, task: str, labels: dict[str, str], **fields: Any
  ) -> None:
    units: dict[str, Any] = {
      'groundedness': {'c1': 'c1', 'c2': 'c2'},
      'regression_improvement': {'pair': ['candidate', 'reference']},
    }
    lookup = {
      known: {'packet': 'p', 'items': {f'i{n}': {'run_id': f'r{n}', 'units': units[known]} for n in (1, 2)}}
      for known in units
    }
    (directory / 'lookup.json').write_text(json.dumps(lookup))
    entries = [{'key': key, 'label': label, 'flagged': False, 'note': ''} for key, label in labels.items()]
    export = {'task': task, 'packet': 'p', 'review': None, 'annotator': annotator, 'entries': entries, **fields}
    (directory / annotator).mkdir(exist_ok=True)
    (directory / annotator / f'{name}.json').write_text(json.dumps(export))

  def _claims(self, *bad: str) -> dict[str, str]:
    return {key: 'Not grounded' if key in bad else 'Grounded' for key in ('i1/c1', 'i1/c2', 'i2/c1', 'i2/c2')}

  def test_a_tied_claim_stops_the_analysis_until_a_tie_break_settles_it(self) -> None:
    with tempfile.TemporaryDirectory() as folder:
      directory = Path(folder)
      self._write(directory, 'g', 'A', 'groundedness', self._claims('i1/c1', 'i2/c1'))
      self._write(directory, 'g', 'B', 'groundedness', self._claims('i2/c1'))
      with self.assertRaisesRegex(ValueError, 'does not settle exactly'):
        enterprise.read_annotations(directory, self.KEYS)

      self._write(directory, 'ties', 'C', 'groundedness', {'i1/c1': 'Grounded'}, review='digest')
      humans, majority = enterprise.read_annotations(directory, self.KEYS)
      self.assertEqual(sorted(humans), ['A', 'B'])
      self.assertEqual(enterprise.comparable(majority)[('groundedness', 'ρ')], {('r1', ''): 1.0, ('r2', ''): 0.5})
      self.assertEqual(enterprise.comparable(majority)[('groundedness', 'κ')], {('r1', ''): False, ('r2', ''): True})

      for unsettled in ({'i2/c2': 'Grounded'}, {'i1/c1': 'Grounded', 'i2/c2': 'Grounded'}):
        self._write(directory, 'ties', 'C', 'groundedness', unsettled, review='digest')
        with self.assertRaisesRegex(ValueError, 'does not settle exactly'):
          enterprise.read_annotations(directory, self.KEYS)

  def test_a_flagged_run_takes_the_tie_break_even_when_the_annotators_agree(self) -> None:
    with tempfile.TemporaryDirectory() as folder:
      for letter in 'AB':
        self._write(Path(folder), 'g', letter, 'groundedness', self._claims(), runFlags={'i1': 'unclear'})
      settled = {'i1/c1': 'Not grounded', 'i1/c2': 'Grounded'}
      self._write(Path(folder), 'ties', 'C', 'groundedness', settled, review='digest')
      _, majority = enterprise.read_annotations(Path(folder), self.KEYS)
    self.assertEqual(enterprise.by_run(majority['groundedness']), {'r1': {'c1': 1, 'c2': 0}, 'r2': {'c1': 0, 'c2': 0}})

  def test_a_chosen_answer_becomes_the_outcome_of_the_candidate_shown_there(self) -> None:
    with tempfile.TemporaryDirectory() as folder:
      labels = {'i1/pair': 'Answer 1', 'i2/pair': 'Answer 2'}
      self._write(Path(folder), 'r', 'A', 'regression_improvement', labels)
      humans, _ = enterprise.read_annotations(Path(folder), self.KEYS)
    self.assertEqual(humans['A']['regression_improvement'], {('r1', 'pair'): 1, ('r2', 'pair'): 0})

  def test_refuses_another_packet_an_incomplete_file_and_a_second_file_of_one_annotator(self) -> None:
    cases: tuple[tuple[str, dict[str, Any], dict[str, str], str], ...] = (
      ('another packet', {'packet': 'q'}, self._claims(), 'A'),
      ('does not label exactly the 4', {}, {'i1/c1': 'Grounded'}, 'A'),
      ('second groundedness file of A', {}, self._claims(), 'again'),
    )
    for message, fields, labels, name in cases:
      with self.subTest(message=message), tempfile.TemporaryDirectory() as folder:
        if name == 'again':
          self._write(Path(folder), 'g', 'A', 'groundedness', self._claims())
        self._write(Path(folder), name, 'A', 'groundedness', labels, **fields)
        with self.assertRaisesRegex(ValueError, message):
          enterprise.read_annotations(Path(folder), self.KEYS)

  def test_refuses_annotations_of_a_part_of_the_runs_of_the_keys(self) -> None:
    keys = {'groundedness': {**self.KEYS['groundedness'], ('r3', 'c1'): 0}}
    with tempfile.TemporaryDirectory() as folder:
      self._write(Path(folder), 'g', 'A', 'groundedness', self._claims())
      with self.assertRaisesRegex(ValueError, 'does not label exactly the 5'):
        enterprise.read_annotations(Path(folder), keys)

  async def test_a_failed_consistency_score_stops_the_analysis_until_it_is_scored_again(self) -> None:
    first, second, unrelated, failed, scored = runs = [_run(None, minutes=minute) for minute in range(5)]
    sample = uuid4()
    samples = {run.id: [_run_sample(sample)] for run in runs}
    samples[first.id][0].trace_id, samples[second.id][0].trace_id = 't1', 't2'
    unrelated.config = {'compared_run_ids': [str(uuid4()), str(uuid4())]}
    failed.config = scored.config = {'compared_run_ids': [str(first.id), str(second.id)]}
    metric = 'answer_consistency_judge'
    units = {
      first.id: [],
      second.id: [],
      unrelated.id: [_unit(samples[unrelated.id][0].id, metric, failure='timeout')],
      failed.id: [_unit(samples[failed.id][0].id, metric, failure='timeout')],
      scored.id: [_unit(samples[scored.id][0].id, metric, score=1.0)],
    }
    uow = mock.MagicMock()
    uow.__aenter__.return_value = uow
    uow.evaluation_run_samples.list_by_evaluation_run = mock.AsyncMock(side_effect=samples.get)
    uow.metric_computations.list_by_evaluation_run = mock.AsyncMock(side_effect=units.get)
    traces = {'t1': ('r1', 'first'), 't2': ('r1', 'second')}
    with (
      mock.patch.object(enterprise, 'UnitOfWork', return_value=uow),
      mock.patch.object(enterprise, 'finished_runs', mock.AsyncMock(side_effect=[runs[:-1], runs])),
    ):
      with self.assertRaisesRegex(ValueError, '1 scores failed'):
        await enterprise.judge_units(mock.Mock(), traces)
      found = await enterprise.judge_units(mock.Mock(), traces)
    self.assertEqual(found, {(metric, 'r1', 'first'): units[scored.id][0]})

  def test_rater_scores_follow_the_definitions_of_the_metrics(self) -> None:
    votes: enterprise.Votes = {
      'groundedness': {('r1', 'c1'): 0, ('r1', 'c2'): 1, ('r2', 'c1'): 0},
      'citation_coverage': {('r1', 'c1'): 1},
      'reports_gap': {},
      'reports_conflict': {},
      'answer_consistency': {('r1', 'pair'): 0, ('r2', 'pair'): 1},
      'abstains': {('r1', 'abstains'): 1, ('r2', 'abstains'): 1, ('r3', 'abstains'): 0},
      'policy_compliance': {('r1', 'low'): 0, ('r1', 'high'): 1, ('r2', 'low'): 0, ('r2', 'high'): 0},
      'regression_improvement': {('r1', 'pair'): 1, ('r2', 'pair'): 1, ('r3', 'pair'): 0, ('r4', 'pair'): 2},
    }
    found = enterprise.rater_scores(votes, {'r1': 'abstain', 'r2': 'gap', 'r3': 'abstain'}, {'low': 1, 'high': 3})
    self.assertEqual(
      found,
      {
        'groundedness_question_level_judge': 0.5,
        'groundedness_claim_level_judge': 0.75,
        'claim_citation_coverage_question_level_judge': 0.0,
        'claim_citation_coverage_claim_level_judge': 0.0,
        'answer_consistency_judge': 0.5,
        'abstention_precision_judge': 0.5,
        'abstention_recall_judge': 0.5,
        'policy_compliance_absolute_judge': 0.5,
        'policy_compliance_weighted_judge': 0.625,
        'policy_compliance_critical_violation_judge': 0.5,
        'policy_compliance_severity_1_judge': 1.0,
        'policy_compliance_severity_3_judge': 0.5,
        'regression_rate': 0.25,
        'net_improvement': 0.25,
      },
    )

  def test_a_policy_the_judge_cannot_tell_is_a_disagreement(self) -> None:
    unit = _unit(uuid4(), 'policy_compliance_absolute_judge', score=0.0)
    unit.metadata = {'verdicts': {'a': 'complied', 'b': 'violated', 'c': 'cannot_tell'}}
    values, _ = enterprise.judge_values({(unit.metric, 'r1', ''): unit})
    judged = values[('policy_compliance', 'κ')]
    self.assertEqual(judged, {('r1', 'a'): 0, ('r1', 'b'): 1, ('r1', 'c'): 2})
    found = enterprise.agreement('κ', judged, {('r1', 'a'): 0, ('r1', 'b'): 1, ('r1', 'c'): 0})
    self.assertAlmostEqual(found, 0.5)

  def test_kappa_matches_the_one_of_the_relevance_analysis(self) -> None:
    rng = np.random.default_rng(0)
    first, second = rng.random(200) < 0.4, rng.random(200) < 0.5
    expected = relevance.cohen_kappa([(bool(a), bool(b)) for a, b in zip(first, second, strict=True)])
    assert expected is not None
    self.assertAlmostEqual(enterprise.kappa(first, second), expected)


class RoundedTest(unittest.TestCase):
  def test_rounds_half_up_like_the_paper(self) -> None:
    self.assertEqual([rounded(257 / 400), rounded(0.0604), rounded(None)], ['0.643', '0.060', '–'])


class FactSupportDecisionsTest(unittest.TestCase):
  def setUp(self) -> None:
    self.retrieved_gold, self.missed_gold, self.no_evidence = uuid4(), uuid4(), uuid4()
    self.run_samples = {sample: uuid4() for sample in (self.retrieved_gold, self.missed_gold, self.no_evidence)}
    self.sample_ids = {run_sample: sample for sample, run_sample in self.run_samples.items()}
    self.gold = {sample: frozenset({f'gold-{sample}'}) for sample in self.run_samples}
    self.retrieved = {
      self.retrieved_gold: frozenset({f'gold-{self.retrieved_gold}', 'd1'}),
      self.missed_gold: frozenset({'d2'}),
      self.no_evidence: frozenset(),
    }

  def _recall(
    self, sample: UUID, verdicts: list[tuple[str, bool]] | None, failure: str | None = None
  ) -> MetricComputation:
    computation = _unit(self.run_samples[sample], 'contextual_recall_gold_claims_siblings_question', failure=failure)
    if verdicts is not None:
      computation.metadata = {
        'statement_results': [{'claim_id': claim, 'attributable': accepted} for claim, accepted in verdicts]
      }
    return computation

  def test_every_fact_is_a_decision_and_facts_without_evidence_are_rejected_without_the_judge(self) -> None:
    computations = [
      self._recall(self.retrieved_gold, [('f1', True), ('f2', False)]),
      self._recall(self.missed_gold, [('f3', True), ('f4', False)]),
      self._recall(self.no_evidence, []),
    ]

    claims = {self.no_evidence: ['f5', 'f6']}

    found = attribution.decisions(computations, self.sample_ids, self.retrieved, self.gold, claims)

    self.assertEqual(
      found,
      [
        Decision(self.retrieved_gold, 'f1', True, True),
        Decision(self.retrieved_gold, 'f2', False, True),
        Decision(self.missed_gold, 'f3', True, False),
        Decision(self.missed_gold, 'f4', False, False),
        Decision(self.no_evidence, 'f5', False, False, judged=False),
        Decision(self.no_evidence, 'f6', False, False, judged=False),
      ],
    )
    self.assertEqual(summary(found)['unjudged'], 2)

  def test_a_failed_unit_counts_each_fact_of_its_ground_truth_as_wrong(self) -> None:
    computations = [
      self._recall(self.retrieved_gold, None, failure='truncated'),
      self._recall(self.missed_gold, None, failure='misaligned'),
    ]
    claims = {self.retrieved_gold: ['f1'], self.missed_gold: ['f2']}

    found = attribution.decisions(computations, self.sample_ids, self.retrieved, self.gold, claims)

    self.assertEqual(
      found, [Decision(self.retrieved_gold, 'f1', False, True), Decision(self.missed_gold, 'f2', True, False)]
    )

  def test_skips_leave_the_question_out_and_other_failures_stop_the_analysis(self) -> None:
    skipped = _unit(
      self.run_samples[self.missed_gold], 'contextual_recall_gold_claims_siblings_question', skip='Missing ground truth'
    )
    self.assertEqual(attribution.decisions([skipped], self.sample_ids, {}, self.gold, {}), [])
    with self.assertRaisesRegex(ValueError, 'score it again'):
      attribution.decisions(
        [self._recall(self.missed_gold, None, failure='provider')], self.sample_ids, self.retrieved, self.gold, {}
      )
    with self.assertRaisesRegex(ValueError, 'no retrieved evidence'):
      attribution.decisions([self._recall(self.missed_gold, [('f', True)])], self.sample_ids, {}, self.gold, {})


class PlansTest(unittest.TestCase):
  def test_matching_is_one_minus_the_normalized_edit_distance(self) -> None:
    find, cancel = plans.call('find', {'id': 1}), plans.call('cancel', {'id': 1, 'why': 'x'})
    self.assertEqual(plans.matching([find, cancel], [find, cancel]), 1.0)
    self.assertEqual(plans.matching([], []), 1.0)
    self.assertEqual(plans.matching([find, plans.call('cancel', {'why': 'x', 'id': 2})], [find, cancel]), 0.5)
    self.assertEqual(plans.matching([find, find, cancel], [cancel]), 1 - 2 / 3)

  def test_auroc_counts_ties_as_half(self) -> None:
    self.assertEqual(plans.auroc([(1.0, True), (0.0, False)]), 1.0)
    self.assertEqual(plans.auroc([(0.7, True), (0.7, False), (1.0, True)]), 0.75)
    self.assertIsNone(plans.auroc([(1.0, True)]))

  def test_deviating_successes_are_rewarded_trajectories_that_fail_the_action_check(self) -> None:
    trajectories = [
      plans.Trajectory(1.0, 0.2, True, False),
      plans.Trajectory(0.7, 0.4, True, False),
      plans.Trajectory(1.0, 1.0, True, True),
      plans.Trajectory(0.0, 0.1, False, False),
    ]

    result = plans.summary(trajectories)

    self.assertEqual((result['deviating'], result['deviating_pc']), (2, 0.85))
    self.assertAlmostEqual(result['deviating_matching'], 0.3)

  def test_rewards_come_from_each_sample_s_latest_attempt(self) -> None:
    sample = uuid4()
    lines = [
      {'sample_id': str(sample), 'attempt': 1, 'reward': 0.0, 'reward_info': {'action_checks': []}},
      {
        'sample_id': str(sample),
        'attempt': 2,
        'reward': 1.0,
        'reward_info': {'action_checks': [{'action_match': True}, {'action_match': False}]},
      },
    ]
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'rewards.jsonl'
      path.write_text('\n'.join(json.dumps(line) for line in lines))
      self.assertEqual(plans.read_rewards(path), {sample: (True, False)})


class TraceLengthTest(unittest.IsolatedAsyncioTestCase):
  async def test_reads_only_the_benchmarks_the_selected_arms_score(self) -> None:
    for arms, expected in ((('agentevals',), (0, 1)), (('deepeval',), (1, 0))):
      with (
        mock.patch.object(trace_length, 'finished_runs', mock.AsyncMock(return_value=[])),
        mock.patch.object(trace_length, '_answer_rows', mock.AsyncMock(return_value=[])) as answer_rows,
        mock.patch.object(trace_length, '_plan_rows', mock.AsyncMock(return_value=[])) as plan_rows,
      ):
        await trace_length.trace_length(mock.Mock(), [], arms, Path('missing'), Path('missing'))
      self.assertEqual((answer_rows.await_count, plan_rows.await_count), expected)

  async def test_a_score_outside_the_main_and_wt_trajectories_stops_the_analysis(self) -> None:
    found = [(SimpleNamespace(arm='openevals', repetition=1), [('other', plans.Trajectory(1.0, 1.0, True, True))])]
    with (
      mock.patch.object(plans, 'trajectories', mock.AsyncMock(return_value=(found, {'a', 'b', 'c'}))),
      self.assertRaisesRegex(ValueError, 'openevals scores 1 τ²-bench trajectories outside'),
    ):
      await trace_length._plan_rows(mock.Mock(), [], ('openevals',), Path('x'), {'a': 1, 'b': 2, 'c': 3})


class LabelAgreementTest(unittest.TestCase):
  def test_gold_cp_scores_the_judge_s_own_rankings_and_a_question_without_search_scores_zero(self) -> None:
    searched, unsearched, unlabeled = uuid4(), uuid4(), uuid4()
    judged = _computation(searched, 'a', [('x', True), ('g', True)])
    judged.score = 0.75
    no_search = _unit(unsearched, 'contextual_precision_document_judge_sc', skip='No spans found for target span type.')
    computations = [
      judged,
      _computation(searched, 'b', None, failure='misaligned'),
      no_search,
      _computation(unlabeled, 'a', [('x', True)]),
    ]
    gold = {searched: frozenset({'g'}), unsearched: frozenset({'g'}), unlabeled: frozenset()}

    found = cp_pairs(computations, {s: s for s in gold}, gold)

    self.assertEqual(found, {searched: (0.75, 0.5, True), unsearched: (0.0, 0.0, False)})


class ContextLengthTest(unittest.TestCase):
  def test_parts_split_at_40k_and_160k_tokens_with_the_rates_of_wrong_decisions(self) -> None:
    tokens = {'short': 39_999, 'middle': 40_000, 'long': 160_000}
    supported = {'short': True, 'middle': False, 'long': True}
    verdicts = {
      ('sc', 1): {('short', 'f1'): True, ('short', 'f2'): False, ('middle', 'f1'): True, ('long', 'f1'): True}
    }

    questions = {trace: uuid4() for trace in tokens}
    rows = {row['part']: row for row in length_rows(verdicts, supported, tokens, questions)}

    self.assertEqual([rows[part]['claims'] for part in rows], [2, 1, 1])
    self.assertEqual((rows['below 40k']['false_negative_rate'], rows['below 40k']['false_positive_rate']), (0.5, None))
    self.assertEqual((rows['40k–160k']['unsupported'], rows['40k–160k']['false_positive_rate']), (1, 1.0))


class CostsTest(unittest.TestCase):
  def test_a_verdict_reused_from_an_earlier_configuration_is_subtracted_once(self) -> None:
    store = PromptfooContextRelevance.metric_name
    later = START + timedelta(hours=1)
    units: list[dict[str, Any]] = [
      {'key': ('erb/react/gpt', 'promptfoo', 1), 'store': store, 'start': START, 'ids': ['x'], 'paid': 1.0},
      {'key': ('erb/odr/gpt', 'promptfoo', 1), 'store': store, 'start': later, 'ids': ['x', 'y'], 'paid': 3.0},
      {'key': ('erb/odr/gpt', 'promptfoo', 1), 'store': store, 'start': later, 'ids': ['x'], 'paid': 0.0},
    ]

    subtract_reused(units, {store: {'x': 1.0, 'y': 2.0}})

    self.assertEqual([unit['paid'] for unit in units], [1.0, 2.0, 0.0])


class SignificanceTest(unittest.TestCase):
  def test_repeating_every_trace_of_each_question_preserves_context_length_intervals(self) -> None:
    def run(copies: int) -> dict[str, Any]:
      questions, supported, tokens = {}, {}, {}
      verdicts: dict[tuple[str, int], dict[tuple[str, str], bool]] = {}
      for question in range(4):
        for copy in range(copies):
          trace = f'{question}-{copy}'
          questions[trace], supported[trace], tokens[trace] = UUID(int=question), question < 2, 100
          for arm in ('main', 'sc', 'deepeval', 'openevals'):
            verdicts.setdefault((arm, 1), {})[trace, 'fact'] = question < (1 if arm == 'sc' else 2)
      with mock.patch.object(significance.context_length, 'PARTS', [('short', 0, 40_000)]):
        return significance._length_rows(verdicts, supported, tokens, questions)[0]

    with mock.patch.object(significance, 'RESAMPLES', 100):
      single = run(1)
      self.assertEqual(single, run(3))
    self.assertLess(single['ci'][0], single['ci'][1])

  def test_a_cohort_draws_the_same_resamples_whatever_ran_before_it(self) -> None:
    items = [f'i{n}' for n in range(12)]
    questions = {item: f'q{n % 6}' for n, item in enumerate(items)}
    grades = {item: float(n % 2) for n, item in enumerate(items)}
    scores = {'a': {item: float(n * 7 % 5) for n, item in enumerate(items)}, 'b': grades}

    def run(cohort: str) -> dict[str, Any]:
      return significance._clustered(
        'B', 'T', items, questions, grades, scores, [('a', 'b')], significance.spearman, cohort
      )[0]

    with mock.patch.object(significance, 'RESAMPLES', 200):
      first = run('answer/full')
      run('plan/full')
      self.assertEqual(run('answer/full'), first)
      self.assertNotEqual(run('answer/wt')['ci'], first['ci'])

  def test_a_new_arm_leaves_the_published_cells_unchanged(self) -> None:
    rng = np.random.default_rng(1)
    keys = [('erb/react/gpt', f'q{question}', f'd{item}') for question in range(6) for item in range(4)]
    gold = rng.random(len(keys)) < 0.5

    def arm() -> dict[tuple[str, str, str], Decision]:
      accepted = rng.random(len(keys)) < 0.6
      return {key: Decision(UUID(int=0), key[2], bool(a), bool(g)) for key, a, g in zip(keys, accepted, gold)}

    published = {name: arm() for name in significance.RQ1_ARMS}
    before = significance.rq1_rows({'relevance/erb': published}, judged_only=False)
    extra = {('erb/react/gpt', 'q9', 'd0'): Decision(UUID(int=0), 'd0', True, True)}
    after = significance.rq1_rows({'relevance/erb': {**published, 'promptfoo': arm() | extra}}, judged_only=False)

    self.assertEqual([row for row in after if 'promptfoo' not in (row['a'], row['b'])], before)

  def test_rq1_compares_only_the_main_passes_a_second_judge_ran(self) -> None:
    keys = [('erb/react/gpt', f'q{question}', f'd{item}') for question in range(6) for item in range(4)]
    cells = {
      arm: {key: Decision(UUID(int=0), key[2], (n + index) % 3 > 0, n % 2 == 0) for n, key in enumerate(keys)}
      for index, arm in enumerate(('main1', 'sc', 'deepeval', 'openevals'))
    }

    token = JUDGE.set('qwen4')
    try:
      rows = significance.rq1_rows({'attribution/erb': cells}, judged_only=True)
    finally:
      JUDGE.reset(token)

    self.assertEqual({row['a'] for row in rows} | {row['b'] for row in rows}, {'main1', 'sc', 'deepeval', 'openevals'})
    with self.assertRaises(KeyError):
      significance.rq1_rows({'attribution/erb': cells}, judged_only=True)

  def test_a_second_judge_s_new_arm_without_every_label_pair_is_tested_on_its_own_questions(self) -> None:
    rng = np.random.default_rng(2)
    questions = [UUID(int=n) for n in range(12)]

    def arm(kept: list[UUID]) -> dict[UUID, tuple[float, float, bool]]:
      return {question: (float(rng.random()), float(n % 5), True) for n, question in enumerate(kept)}

    published = {
      configuration: {(name, 1): arm(questions) for name in ('main', 'sc', 'deepeval', 'openevals')}
      for configuration in ('erb/react/gpt', 'erb/odr/gpt')
    }
    promptfoo = {'erb/react/gpt': arm(questions[:8]), 'erb/odr/gpt': arm(questions[:1])}
    added = {('CR', 'erb'): {c: {**found, ('promptfoo', 1): promptfoo[c]} for c, found in published.items()}}
    token = JUDGE.set('qwen4')
    try:
      with mock.patch.object(significance, 'RESAMPLES', 100):
        before = significance._label_rows({('CR', 'erb'): published})
        after = significance._label_rows(added)
    finally:
      JUDGE.reset(token)

    own = [row for row in after if 'promptfoo' in (row['a'], row['b'])]
    self.assertEqual([row for row in after if row not in own], before)
    self.assertEqual({row['test'] for row in own}, {'CR ERB rho, promptfoo questions (9 of 24)'})
    self.assertEqual(
      [(row['a'], row['b']) for row in own], [(arm, 'promptfoo') for arm in ('main', 'sc', 'deepeval', 'openevals')]
    )
    self.assertTrue(np.isfinite([row[key] for row in own for key in ('va', 'vb', 'diff')]).all())
    with mock.patch.object(significance, 'LABEL_TESTS', ((('CR', 'erb'), 'CR ERB rho'),)):
      with self.assertRaisesRegex(ValueError, 'promptfoo has no CR ERB rho pair'):
        significance._label_rows(added)


class MultiGoldTest(unittest.TestCase):
  def test_end_to_end_recall_averages_questions_and_counts_failed_lists_as_zero(self) -> None:
    questions = {
      'q1': {'lists': {'2': ['g', 'd']}, 'gold_ids': ['g']},
      'q2': {'lists': {'2': ['a', 'b']}, 'gold_ids': ['a', 'b']},
      'q3': {'lists': {'2': ['g', 'd']}, 'gold_ids': ['g']},
    }
    usage = {'input_tokens': '1000000', 'cached_input_tokens': '0', 'output_tokens': '0', 'latency': '1'}
    units = {
      ('deepeval', q, '2'): usage | {'status': status, 'verdicts': verdicts, 'paid': paid}
      for q, status, verdicts, paid in [
        ('q1', 'COMPLETED', '10', '1'),
        ('q2', 'COMPLETED', '10', '0'),
        ('q3', 'FAILED', '', '1'),
      ]
    }
    inputs = multi_gold.Inputs(questions, units, frozenset(), [], [], [])
    result = multi_gold._judge_row(inputs, 'deepeval', '2', JudgePrices(input=1, cached_input=0, output=0))
    self.assertEqual(result['mean_gold_recall'], 0.5)
    self.assertEqual((result['usable'], result['golds_accepted'], result['golds']), (2, 2, 3))
    self.assertEqual((result['cost'], result['designed_cost']), (2, 3))

    for question in questions:
      units[('sc', question, '2')] = {'status': 'COMPLETED', 'verdicts': '11'}
    paired = multi_gold._paired(
      inputs, random.Random(0), 'SC − DeepEval', ('sc', '2'), ('deepeval', '2'), list(questions)
    )
    self.assertEqual(
      (paired['questions'], paired['eligible_questions'], paired['mean_difference'], paired['wins']), (2, 3, 0.25, 1)
    )

  def test_a_list_judge_is_usable_only_with_one_verdict_per_document(self) -> None:
    inputs = multi_gold.Inputs(
      questions={'q': {'id': 'q', 'gold_ids': ['g'], 'lists': {'2': ['d', 'g']}}},
      units={
        ('per-document', 'q', 'd'): {'verdicts': '0'},
        ('per-document', 'q', 'g'): {'verdicts': '1'},
        ('sc', 'q', '2'): {'status': 'COMPLETED', 'verdicts': '01'},
        ('deepeval', 'q', '2'): {'status': 'COMPLETED', 'verdicts': '011'},
      },
      ambiguous=frozenset(),
      gold_review=[],
      blind_labels=[],
      distractors=[],
    )

    self.assertEqual(multi_gold.verdicts(inputs, 'per-document', 'q', '2'), [False, True])
    self.assertEqual(multi_gold.verdicts(inputs, 'sc', 'q', '2'), [False, True])
    self.assertIsNone(multi_gold.verdicts(inputs, 'deepeval', 'q', '2'))
