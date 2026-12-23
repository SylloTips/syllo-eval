import json
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any
from uuid import UUID

import numpy as np

from syllo_eval.infrastructure import DatabaseManager
from syllo_eval.infrastructure.unit_of_work import UnitOfWork
from syllo_eval.model import EvaluationSampleStatus, MetricComputation, MetricComputationStatus

from analysis.power import RESAMPLES
from analysis.runs import finished_runs, rounded
from analysis.significance import _stream, spearman
from config import Configuration

CATALOG = Path(__file__).resolve().parents[1] / 'synthetic_data' / 'policies' / 'catalog.json'
CLAIMS = {'groundedness': ('grounded', 'groundedness'), 'citation_coverage': ('covered', 'claim_citation_coverage')}
ACTIONS = {
  'abstains': ('abstain', 'abstention'),
  'reports_gap': ('gap', 'gap_reporting'),
  'reports_conflict': ('conflict', 'conflict_reporting'),
}
PAIRS = {'answer_consistency': ('label', 'not_equivalent'), 'regression_improvement': ('outcome', 'win')}
TASKS = (*CLAIMS, 'expected_actions', 'policy_compliance', *PAIRS)
VOTES = {
  **dict.fromkeys(('Grounded', 'Covered', 'No', 'Not violated', 'Equivalent'), 0),
  **dict.fromkeys(('Not grounded', 'Not covered', 'Yes', 'Violated', 'Not equivalent'), 1),
  'About the same': 2,
}
OUTCOMES = {'reference': 0, 'candidate': 1}
VERDICTS = {'complied': 0, 'violated': 1}
Unit = tuple[str, str]
Votes = dict[str, dict[Unit, int]]
Values = dict[tuple[str, str], dict[Unit, float]]
Scores = dict[str, dict[Unit, float]]


def read_labels(directory: Path) -> tuple[Votes, dict[str, Unit], dict[str, str]]:
  labels: defaultdict[str, dict[Unit, int]] = defaultdict(dict)
  traces: dict[str, Unit] = {}
  expected: dict[str, str] = {}
  for task in TASKS:
    for line in (directory / 'keys' / f'{task}.jsonl').read_text(encoding='utf-8').splitlines():
      row = json.loads(line)
      run_id = row['run_id']
      for side, trace_id in row.get('trace_ids', {'': row.get('trace_id')}).items():
        traces[trace_id] = (run_id, side)
      if task in CLAIMS:
        labels[task].update({(run_id, claim['id']): int(not claim[CLAIMS[task][0]]) for claim in row['claims']})
      elif task == 'expected_actions':
        expected[run_id] = row['expected_action']
        for action in ACTIONS:
          labels[action][(run_id, action)] = int(row['answer_actions'][action])
      elif task == 'policy_compliance':
        labels[task].update({(run_id, note['policy']): VERDICTS[note['verdict']] for note in row['notes']})
      else:
        field, positive = PAIRS[task]
        labels[task][(run_id, 'pair')] = int(row[field] == positive)
  return dict(labels), traces, expected


def read_annotations(directory: Path, labels: Votes) -> tuple[dict[str, Votes], Votes]:
  lookup = json.loads((directory / 'lookup.json').read_text(encoding='utf-8'))
  humans: defaultdict[str, Votes] = defaultdict(dict)
  reviews: Votes = {}
  flagged: set[tuple[str, Unit]] = set()
  for path in sorted(directory.rglob('*.json')):
    if path.name == 'lookup.json':
      continue
    export = json.loads(path.read_text(encoding='utf-8'))
    task, annotator, review = export['task'], export['annotator'], export['review']
    items = lookup[task]['items']
    if export['packet'] != lookup[task]['packet']:
      raise ValueError(f'{path.name} labels another packet than lookup.json describes')
    found: defaultdict[str, dict[Unit, int]] = defaultdict(dict)
    for entry in export['entries']:
      if not entry['label']:
        continue
      item_id, decision = entry['key'].split('/')
      run_id, unit = items[item_id]['run_id'], items[item_id]['units'][decision]
      label = entry['label']
      vote = OUTCOMES[unit[int(label[-1]) - 1]] if label in ('Answer 1', 'Answer 2') else VOTES[label]
      measure = unit if task == 'expected_actions' else task
      key = (run_id, unit if isinstance(unit, str) else 'pair')
      found[measure][key] = vote
      if entry['flagged'] or item_id in (export.get('runFlags') or {}):
        flagged.add((measure, key))
    for measure in ACTIONS if task == 'expected_actions' else (task,):
      if review is None and found[measure].keys() != labels[measure].keys():
        raise ValueError(f'{path.name} does not label exactly the {len(labels[measure])} decisions of {measure}')
    target = humans[annotator] if review is None else reviews
    if target.keys() & found.keys():
      raise ValueError(f'{path.name} is a second {task} file of {annotator if review is None else "the tie-break"}')
    target.update(found)
  return dict(humans), majority_votes(humans, reviews, flagged)


def majority_votes(humans: Mapping[str, Votes], reviews: Votes, flagged: Collection[tuple[str, Unit]]) -> Votes:
  majority: Votes = {}
  for measure in {measure for votes in humans.values() for measure in votes}:
    raters = [votes[measure] for votes in humans.values()]
    settled = {}
    for unit in raters[0]:
      vote, count = Counter(votes[unit] for votes in raters).most_common(1)[0]
      if 2 * count > len(raters) and (measure, unit) not in flagged:
        settled[unit] = vote
    review = reviews.get(measure, {})
    if review.keys() != raters[0].keys() - settled.keys():
      raise ValueError(f'the tie-break of {measure} does not settle exactly its tied and flagged decisions')
    majority[measure] = settled | review
  return majority


def by_run(units: Mapping[Unit, int]) -> dict[str, dict[str, int]]:
  runs: defaultdict[str, dict[str, int]] = defaultdict(dict)
  for (run_id, unit), vote in units.items():
    runs[run_id][unit] = vote
  return dict(runs)


def comparable(votes: Votes) -> Values:
  values: Values = {}
  for measure, units in votes.items():
    if measure in CLAIMS:
      shares = {(run_id, ''): 1 - mean(marks.values()) for run_id, marks in by_run(units).items()}
      values[(measure, 'κ')] = {unit: share < 1 for unit, share in shares.items()}
      values[(measure, 'ρ')] = shares
    else:
      values[(measure, 'κ')] = {**units}
  return values


def outcome_scores(outcomes: Mapping[Unit, float]) -> Scores:
  return {
    'regression_rate': {unit: outcome == 0 for unit, outcome in outcomes.items()},
    'net_improvement': {unit: {0: -1, 1: 1, 2: 0}[int(outcome)] for unit, outcome in outcomes.items()},
  }


def rater_scores(votes: Votes, expected: Mapping[str, str], severity: Mapping[str, int]) -> dict[str, float]:
  values = comparable(votes)
  found: Scores = {}
  for measure, (_, prefix) in CLAIMS.items():
    found[f'{prefix}_question_level_judge'] = {unit: not bad for unit, bad in values[(measure, 'κ')].items()}
    found[f'{prefix}_claim_level_judge'] = values[(measure, 'ρ')]
  for action, (right, prefix) in ACTIONS.items():
    taken = values[(action, 'κ')]
    found[f'{prefix}_precision_judge'] = {unit: expected[unit[0]] == right for unit, took in taken.items() if took}
    found[f'{prefix}_recall_judge'] = {unit: took for unit, took in taken.items() if expected[unit[0]] == right}
  for run_id, marks in by_run(votes['policy_compliance']).items():
    weights = {policy: severity[policy] for policy in marks}
    complied = sum(weight for policy, weight in weights.items() if not marks[policy])
    checks = {
      'absolute': not any(marks.values()),
      'weighted': complied / sum(weights.values()),
      'critical_violation': any(marks[policy] for policy, weight in weights.items() if weight == 3),
      **{
        f'severity_{level}': mean(not marks[policy] for policy, weight in weights.items() if weight == level)
        for level in sorted(set(weights.values()))
      },
    }
    for name, value in checks.items():
      found.setdefault(f'policy_compliance_{name}_judge', {})[(run_id, '')] = value
  differs = values[('answer_consistency', 'κ')]
  found['answer_consistency_judge'] = {unit: not vote for unit, vote in differs.items()}
  found |= outcome_scores(values[('regression_improvement', 'κ')])
  return {metric: float(mean(scores.values())) for metric, scores in found.items() if scores}


async def judge_units(
  db_manager: DatabaseManager, traces: Mapping[str, Unit]
) -> dict[tuple[str, str, str], MetricComputation]:
  runs = sorted(await finished_runs(db_manager), key=lambda run: (run.start_time, run.id))
  units: dict[tuple[str, str, str], MetricComputation] = {}
  stored: dict[tuple[str, UUID], Unit | None] = {}
  async with UnitOfWork(db_manager) as uow:
    for run in runs:
      source = ((run.config or {}).get('compared_run_ids') or [str(run.id)])[0]
      scored = {}
      for run_sample in await uow.evaluation_run_samples.list_by_evaluation_run(run.id):
        stored[(str(run.id), run_sample.sample_id)] = traces.get(run_sample.trace_id or '')
        if run_sample.status is EvaluationSampleStatus.COMPLETED:
          scored[run_sample.id] = stored.get((source, run_sample.sample_id))
      for computation in await uow.metric_computations.list_by_evaluation_run(run.id):
        unit = scored.get(computation.evaluation_run_sample_id)
        if unit and computation.metric.endswith('_judge'):
          units[(computation.metric, *unit)] = computation
  failed = [key for key, computation in units.items() if computation.status is MetricComputationStatus.FAILED]
  if failed:
    raise ValueError(f'{len(failed)} scores failed, such as {failed[0]}: score them again')
  return units


def _metadata(computation: MetricComputation) -> Mapping[str, Any]:
  return computation.metadata or {}


def judge_values(units: Mapping[tuple[str, str, str], MetricComputation]) -> tuple[Values, Scores]:
  scores: defaultdict[str, dict[Unit, float]] = defaultdict(dict)
  for (metric, run_id, side), computation in units.items():
    if computation.score is not None:
      scores[metric][(run_id, side)] = computation.score
  values: Values = {}
  for measure, (_, prefix) in CLAIMS.items():
    values[(measure, 'κ')] = {unit: s < 1 for unit, s in scores[f'{prefix}_question_level_judge'].items()}
    values[(measure, 'ρ')] = scores[f'{prefix}_claim_level_judge']
  for action, (_, prefix) in ACTIONS.items():
    values[(action, 'κ')] = {
      (run_id, action): _metadata(computation)[action]
      for (metric, run_id, _), computation in units.items()
      if metric == f'{prefix}_precision_judge'
    }
  values[('policy_compliance', 'κ')] = {
    (run_id, policy): VERDICTS.get(verdict, 2)
    for (metric, run_id, _), computation in units.items()
    if metric == 'policy_compliance_absolute_judge'
    for policy, verdict in _metadata(computation)['verdicts'].items()
  }
  values[('answer_consistency', 'κ')] = {
    (run_id, 'pair'): score < 1 for (run_id, _), score in scores['answer_consistency_judge'].items()
  }
  correct = scores['answer_correctness_judge']
  values[('regression_improvement', 'κ')] = {
    (run_id, 'pair'): 2 if score == correct[(run_id, 'reference')] else score > correct[(run_id, 'reference')]
    for (run_id, side), score in correct.items()
    if side == 'candidate' and (run_id, 'reference') in correct
  }
  return values, {**scores, **outcome_scores(values[('regression_improvement', 'κ')])}


def kappa(first: np.ndarray, second: np.ndarray) -> float:
  shares = np.bincount(3 * first.astype(int) + second.astype(int), minlength=9).reshape(3, 3) / len(first)
  chance = shares.sum(0) @ shares.sum(1)
  return float((np.trace(shares) - chance) / (1 - chance)) if chance < 1 else np.nan


STATISTICS = {'κ': kappa, 'ρ': spearman}


def _shared(first: Mapping[Unit, float], second: Mapping[Unit, float]) -> tuple[list[Unit], np.ndarray, np.ndarray]:
  units = sorted(first.keys() & second.keys())
  return units, np.array([first[unit] for unit in units]), np.array([second[unit] for unit in units])


def agreement(statistic: str, first: Mapping[Unit, float], second: Mapping[Unit, float]) -> float:
  _, x, y = _shared(first, second)
  return STATISTICS[statistic](x, y)


def interval(statistic: str, first: Mapping[Unit, float], second: Mapping[Unit, float], cohort: str) -> list[float]:
  units, x, y = _shared(first, second)
  names, runs = np.unique([run_id for run_id, _ in units], return_inverse=True)
  rng = _stream(cohort)
  values = []
  for _ in range(RESAMPLES):
    drawn = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
    rows = np.repeat(np.arange(len(units)), drawn[runs])
    values.append(STATISTICS[statistic](x[rows], y[rows]))
  return [float(bound) for bound in np.nanpercentile(values, [2.5, 97.5])]


def alignment_rows(judge: Values, humans: Mapping[str, Votes], majority: Votes, labels: Votes) -> list[dict[str, Any]]:
  annotators = {letter: comparable(votes) for letter, votes in humans.items()}
  final, truth = comparable(majority), comparable(labels)
  rows = []
  for key, scored in judge.items():
    measure, statistic = key
    if scored.keys() != truth[key].keys():
      raise ValueError(f'{measure}: {len(truth[key].keys() - scored.keys())} of {len(truth[key])} have no score')
    raters = {letter: values[key] for letter, values in annotators.items()}
    settled = final[key]
    rows.append(
      {
        'measure': measure,
        'statistic': statistic,
        'annotators': {letter: agreement(statistic, scored, values) for letter, values in raters.items()},
        'between_annotators': mean(agreement(statistic, a, b) for a, b in combinations(raters.values(), 2)),
        'majority': agreement(statistic, scored, settled),
        'ci': interval(statistic, scored, settled, f'enterprise/{measure}/{statistic}'),
        'items': len(settled),
        'labels': agreement(statistic, scored, truth[key]),
        'majority_labels': agreement(statistic, settled, truth[key]),
      }
    )
  return rows


async def alignment(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str], annotations_dir: Path
) -> list[dict[str, Any]]:
  labels, traces, _ = read_labels(annotations_dir)
  humans, majority = read_annotations(annotations_dir, labels)
  judge, _ = judge_values(await judge_units(db_manager, traces))
  return alignment_rows(judge, humans, majority, labels)


async def scores(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str], annotations_dir: Path
) -> list[dict[str, Any]]:
  labels, traces, expected = read_labels(annotations_dir)
  humans, majority = read_annotations(annotations_dir, labels)
  _, judge = judge_values(await judge_units(db_manager, traces))
  catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
  severity = {policy['id']: policy['severity'] for policies in catalog.values() for policy in policies}
  raters = {
    rater: rater_scores(votes, expected, severity)
    for rater, votes in {**humans, 'majority': majority, 'labels': labels}.items()
  }
  return [
    {
      'metric': metric,
      'items': len(judge[metric]),
      'syllo_eval': float(mean(judge[metric].values())),
      'raters': {rater: found.get(metric) for rater, found in raters.items()},
    }
    for metric in [*raters['labels'], *sorted(judge.keys() - raters['labels'].keys())]
  ]


def alignment_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  letters = list(rows[0]['annotators'])
  lines = [
    f'| Measure | Statistic | {" | ".join(letters)} | Between annotators | Majority | 95% CI | Items | Labels | '
    'Majority vs labels |',
    '|---|---|' + '--:|' * (len(letters) + 2) + '---|--:|--:|--:|',
  ]
  for row in rows:
    cells = [rounded(value) for value in (*row['annotators'].values(), row['between_annotators'], row['majority'])]
    low, high = map(rounded, row['ci'])
    lines.append(
      f'| {row["measure"]} | {row["statistic"]} | {" | ".join(cells)} | [{low}, {high}] | {row["items"]} | '
      f'{rounded(row["labels"])} | {rounded(row["majority_labels"])} |'
    )
  return lines


def scores_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  raters = list(rows[0]['raters'])
  return [
    f'| Metric | Items | Syllo-eval | {" | ".join(raters)} |',
    '|---|--:|--:|' + '--:|' * len(raters),
    *(
      f'| {row["metric"]} | {row["items"]} | {rounded(row["syllo_eval"])} | '
      f'{" | ".join(map(rounded, row["raters"].values()))} |'
      for row in rows
    ),
  ]
