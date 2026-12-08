from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from statistics import StatisticsError, correlation, mean
from typing import Any
from uuid import UUID

from syllo_eval.infrastructure import DatabaseManager
from syllo_eval.model import MetricComputation, MetricComputationStatus

from ablation_metrics import RetrievedSetRecall
from analysis.relevance import CP_METRICS, search_rankings
from analysis.runs import (
  JudgeRun,
  finished_runs,
  gold_documents,
  judge_runs,
  load_attempts,
  reported,
  require_judge_outcome,
  rounded,
)
from analysis.scores import NO_SEARCH, UNAVAILABLE, gold_cp, run_scores
from config import Configuration

ARMS = ('main', 'sc', 'deepeval', 'openevals', 'promptfoo')
MEASURES = {'CP': 'Gold CP', 'CR': 'R'}
STATISTICS = ('questions', 'r', 'rho', 'gap')
Pair = tuple[float, float, bool]
Pairs = dict[tuple[str, str], dict[str, dict[tuple[str, int], dict[UUID, Pair]]]]


def cp_pairs(
  computations: Sequence[MetricComputation], sample_ids: Mapping[UUID, UUID], gold: Mapping[UUID, frozenset[str]]
) -> dict[UUID, Pair]:
  units: defaultdict[UUID, list[MetricComputation]] = defaultdict(list)
  for computation in computations:
    if computation.metric in CP_METRICS:
      units[sample_ids[computation.evaluation_run_sample_id]].append(computation)
  pairs: dict[UUID, Pair] = {}
  for sample_id, group in units.items():
    skips = [c.error_message or '' for c in group if c.status is MetricComputationStatus.SKIPPED]
    if any(skip.startswith(UNAVAILABLE) for skip in skips) or not gold.get(sample_id):
      continue
    for computation in group:
      if computation.status is MetricComputationStatus.FAILED:
        require_judge_outcome(computation)
    done = [c for c in group if c.status is MetricComputationStatus.COMPLETED and c.score is not None]
    if done:
      pairs[sample_id] = (
        mean(c.score for c in done if c.score is not None),
        mean(
          gold_cp(
            (
              [result['retrieved_id'] for result in ranking['rank_results']]
              for ranking in search_rankings(c.metadata or {})
            ),
            gold[sample_id],
          )
          for c in done
        ),
        True,
      )
    elif any(skip.startswith(NO_SEARCH) for skip in skips):
      pairs[sample_id] = (0.0, 0.0, False)
  return pairs


async def cr_pairs(db_manager: DatabaseManager, run: JudgeRun, gold: Mapping[UUID, frozenset[str]]) -> dict[UUID, Pair]:
  scores = await run_scores(db_manager, run, gold)
  source, sample_ids = await load_attempts(db_manager, (run.source_run_id,), {RetrievedSetRecall.metric_name})
  empty = {
    sample_ids[c.evaluation_run_sample_id]
    for c in source
    if c.status is MetricComputationStatus.COMPLETED and not (c.metadata or {}).get('predicted_ids')
  }
  cr, recall = scores.get('CR', {}), scores.get('R', {})
  return {question: (cr[question], recall[question], question not in empty) for question in cr.keys() & recall.keys()}


async def label_pairs(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str]
) -> Pairs:
  gold = await gold_documents(db_manager)
  pairs: Pairs = defaultdict(lambda: defaultdict(dict))
  for run in judge_runs(await finished_runs(db_manager), configurations, arms):
    benchmark = run.configuration.benchmark
    if not run.reported or benchmark not in ('erb', 'wixqa'):
      continue
    key = (run.arm, run.repetition)
    computations, sample_ids = await load_attempts(db_manager, run.run_ids, CP_METRICS)
    if found := cp_pairs(computations, sample_ids, gold):
      pairs[('CP', benchmark)][run.configuration.id][key] = found
    if found := await cr_pairs(db_manager, run, gold):
      pairs[('CR', benchmark)][run.configuration.id][key] = found
  return pairs


def _correlation(xs: Sequence[float], ys: Sequence[float], method: str) -> float | None:
  try:
    return correlation(xs, ys, method=method)  # type: ignore[arg-type]
  except StatisticsError:
    return None


def agreement(pairs: Sequence[Pair]) -> dict[str, Any]:
  xs, ys = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
  return {
    'questions': len(pairs),
    'r': _correlation(xs, ys, 'linear'),
    'rho': _correlation(xs, ys, 'ranked'),
    'gap': mean(abs(x - y) for x, y in zip(xs, ys)) if pairs else None,
  }


def _mean(rows: Sequence[Mapping[str, Any]], subset: str) -> dict[str, Any]:
  values = {statistic: [row[subset][statistic] for row in rows] for statistic in STATISTICS}
  return {
    statistic: sum(found) if statistic == 'questions' else None if None in found else mean(found)
    for statistic, found in values.items()
  }


def agreement_rows(pairs: Pairs, expected: Mapping[str, Sequence[str]]) -> list[dict[str, Any]]:
  rows: list[dict[str, Any]] = []
  for (measure, benchmark), by_configuration in pairs.items():
    keys = sorted({key for found in by_configuration.values() for key in found})
    for arm, repetition in keys:
      group = [
        {
          'benchmark': benchmark,
          'measure': f'{measure} vs {MEASURES[measure]}',
          'arm': arm,
          'repetition': repetition,
          'configuration': configuration,
          'with_retrieval': agreement([p for p in found.values() if p[2]]),
          'all': agreement(list(found.values())),
        }
        for configuration in expected[benchmark]
        if (found := by_configuration.get(configuration, {}).get((arm, repetition))) is not None
      ]
      complete = len(group) == len(expected[benchmark])
      rows.extend(group)
      rows.append(
        {
          **group[0],
          'configuration': f'{benchmark}/mean',
          'with_retrieval': _mean(group, 'with_retrieval') if complete else None,
          'all': _mean(group, 'all') if complete else None,
        }
      )
  return rows


async def label_agreement(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str]
) -> list[dict[str, Any]]:
  expected: defaultdict[str, list[str]] = defaultdict(list)
  for configuration in configurations:
    if reported(configuration):
      expected[configuration.benchmark].append(configuration.id)
  return agreement_rows(await label_pairs(db_manager, configurations, arms), expected)


def table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  lines = [
    'Agreement uses questions with retrieval. Parentheses include (0, 0) pairs for questions without retrieval.',
    '',
    '| Benchmark | Measure | Arm | Rep | Configuration | Questions | r | ρ | Mean gap |',
    '|---|---|---|--:|---|--:|--:|--:|--:|',
  ]
  for row in rows:
    retrieval, every = row['with_retrieval'], row['all']
    cells = (
      ['–'] * len(STATISTICS)
      if retrieval is None
      else [str(retrieval['questions']) + f' ({every["questions"]})']
      + [f'{rounded(retrieval[s])} ({rounded(every[s])})' for s in STATISTICS[1:]]
    )
    lines.append(
      f'| {row["benchmark"]} | {row["measure"]} | {row["arm"]} | {row["repetition"]} | {row["configuration"]} | '
      + ' | '.join(cells)
      + ' |'
    )
  return lines
