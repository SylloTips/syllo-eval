import csv
import hashlib
import json
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

from syllo_eval.infrastructure import DatabaseManager
from syllo_eval.infrastructure.unit_of_work import UnitOfWork

from analysis.power import compare_pairs
from analysis.rankings import kendall_tau_b
from analysis.retest import agreement
from analysis.runs import finished_runs, judge_runs, load_attempts, rounded
from analysis.scores import LABELS, question_scores
from config import Configuration

ARMS = ('main', 'wt', 'deepeval', 'openevals', 'promptfoo', 'strands')
AC = {metric: label for metric, label in LABELS.items() if label == 'AC'}
Key = dict[str, tuple[str, str, str, str]]


def _one(directory: Path, pattern: str) -> dict[str, Any]:
  paths = sorted(directory.glob(pattern))
  if len(paths) != 1:
    raise ValueError(f'{directory} needs exactly one {pattern}, found {len(paths)}')
  return json.loads(paths[0].read_text(encoding='utf-8'))


def read_annotations(directory: Path) -> tuple[dict[str, dict[str, int]], set[str], dict[str, Any], Key]:
  with (directory / 'coordinator-key.csv').open(encoding='utf-8', newline='') as handle:
    key = {
      row['item_id']: (row['configuration'], row['collection_run_id'], row['trace_id'], row['sample_key'])
      for row in csv.DictReader(handle)
    }
  letters = sorted({path.name.split('-')[2] for path in directory.glob('erb-task1-?-*.json')})
  if len(letters) < 2:
    raise ValueError(f'{directory} needs two or more annotator exports erb-task1-<letter>-*.json, found {len(letters)}')
  exports = {letter: _one(directory, f'erb-task1-{letter}-*.json') for letter in letters}
  ties = _one(directory, 'erb-task1-ties-*.json')
  packet = (directory / 'task1-items.json').read_bytes()
  packets = {export['packet'] for export in (*exports.values(), ties)}
  if packets != {hashlib.sha256(packet).hexdigest()}:
    raise ValueError(f'the annotation files do not all come from task1-items.json: {sorted(packets)}')
  loaded = {letter: file['grades'] for letter, file in ties.get('files', {}).items()}
  if loaded != {letter: export['grades'] for letter, export in exports.items()}:
    raise ValueError(f'the annotator exports {letters} are not the ones the tie-break loaded: {sorted(loaded)}')
  shown = {item['item_id']: (item['question'], item['agent_answer']) for item in json.loads(packet)}
  with (directory / 'answers.jsonl').open(encoding='utf-8') as handle:
    traced = {
      record['trace_id']: (
        record['configuration'],
        record['collection_run_id'],
        record['trace_id'],
        record['sample_key'],
        (record['question'], record['agent_answer']),
      )
      for record in map(json.loads, handle)
    }
  wrong = [item for item, fields in key.items() if traced.get(fields[2]) != (*fields, shown.get(item))]
  if shown.keys() != key.keys() or wrong:
    raise ValueError(f'the coordinator key does not match the packet: {len(wrong)} of its items disagree')
  for letter, export in exports.items():
    if export['grades'].keys() != key.keys():
      raise ValueError(f'annotator {letter} graded other items than the coordinator key lists')
  humans = {
    letter: {item: grade['grade'] for item, grade in export['grades'].items() if grade['grade'] is not None}
    for letter, export in exports.items()
  }
  flagged = {item for export in exports.values() for item, grade in export['grades'].items() if grade['flagged']}
  return humans, flagged, {item: final['grade'] for item, final in ties['finals'].items()}, key


def final_grades(
  humans: Mapping[str, Mapping[str, int]], flagged: Collection[str], ties: Mapping[str, Any]
) -> dict[str, int]:
  finals: dict[str, int] = {}
  settled: set[str] = set()
  for item in sorted(set().union(*humans.values(), flagged)):
    votes = [grades[item] for grades in humans.values() if item in grades]
    if any(vote not in (0, 1) for vote in votes):
      raise ValueError(f'{item} has a grade other than 0 and 1')
    if item in flagged or 2 * sum(votes) == len(votes):
      if ties.get(item) not in (0, 1):
        raise ValueError(f'{item} is tied or flagged and needs a tie-break grade of 0 or 1')
      finals[item] = ties[item]
      settled.add(item)
    else:
      finals[item] = int(2 * sum(votes) > len(votes))
  if extra := sorted(ties.keys() - settled):
    raise ValueError(f'tie-break grades for items with a majority: {extra}')
  return finals


def fleiss_kappa(ratings: Sequence[Sequence[int]]) -> float | None:
  if not ratings:
    return None
  raters = len(ratings[0])
  share = mean(map(sum, ratings)) / raters
  observed = mean((sum(r) ** 2 + (raters - sum(r)) ** 2 - raters) / (raters * (raters - 1)) for r in ratings)
  chance = share**2 + (1 - share) ** 2
  return None if chance == 1 else (observed - chance) / (1 - chance)


def _row(
  rater: str, repetition: int | None, reference: str, statistic: str, value: float | None, items: int | None
) -> dict[str, Any]:
  return {
    'rater': rater,
    'repetition': repetition,
    'reference': reference,
    'statistic': statistic,
    'items': items,
    'value': value,
  }


def _mean(rater: str, repetition: int | None, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  values = [row['value'] for row in rows]
  return _row(rater, repetition, 'annotators (mean)', 'ρ', None if None in values else mean(values), None)


def human_rows(
  humans: Mapping[str, Mapping[str, int]], flagged: Collection[str], ties: Mapping[str, Any], finals: Mapping[str, int]
) -> list[dict[str, Any]]:
  pairs = [_row(a, None, b, 'ρ', *agreement('ρ', humans[a], humans[b])) for a, b in combinations(humans, 2)]
  complete = [item for item in finals if all(item in grades for grades in humans.values())]
  ratings = [[grades[item] for grades in humans.values()] for item in complete]
  splits = Counter(max(sum(r), len(r) - sum(r)) for r in ratings)
  return [
    *pairs,
    _mean('annotators', None, pairs),
    _row('annotators', None, 'Fleiss', 'κ', fleiss_kappa(ratings), len(complete)),
    *(
      _row('annotators', None, f'{v}–{len(humans) - v}', 'items', None, splits[v])
      for v in range(len(humans), (len(humans) - 1) // 2, -1)
    ),
    _row('annotators', None, 'flagged', 'items', None, len(flagged)),
    _row('annotators', None, 'tie-break', 'items', None, len(ties)),
    *(
      _row(letter, None, 'graded correct', 'share', mean(humans[letter].values()), len(humans[letter]))
      for letter in humans
    ),
    _row('final', None, 'graded correct', 'share', mean(finals.values()), len(finals)),
  ]


def rater_rows(
  arm: str,
  repetition: int,
  scores: Mapping[str, float],
  humans: Mapping[str, Mapping[str, int]],
  finals: Mapping[str, int],
) -> list[dict[str, Any]]:
  per = [_row(arm, repetition, letter, 'ρ', *agreement('ρ', scores, grades)) for letter, grades in humans.items()]
  return [_row(arm, repetition, 'final', 'ρ', *agreement('ρ', scores, finals)), *per, _mean(arm, repetition, per)]


async def item_scores(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str], key: Key
) -> dict[tuple[str, int], dict[str, float]]:
  annotated = {(configuration, run_id) for configuration, run_id, *_ in key.values()}
  runs = [
    run
    for run in await finished_runs(db_manager)
    if ((run.metadata or {}).get('configuration'), str(run.source_run_id)) in annotated
  ]
  scores: dict[tuple[str, int], dict[str, float]] = {}
  for run in judge_runs(runs, configurations, arms):
    configuration = run.configuration.id
    async with UnitOfWork(db_manager) as uow:
      run_samples = await uow.evaluation_run_samples.list_by_evaluation_run(run.source_run_id)
    samples = {run_sample.trace_id: run_sample.sample_id for run_sample in run_samples}
    traces = {
      item: trace_id
      for item, (item_configuration, _, trace_id, _) in key.items()
      if item_configuration == configuration
    }
    if missing := sorted(set(traces.values()) - samples.keys()):
      raise ValueError(f'run {run.source_run_id} has no trace {missing[0]}')
    annotated_samples = {samples[trace_id] for trace_id in traces.values()}
    computations, sample_ids = await load_attempts(db_manager, run.run_ids, AC)
    computations = [c for c in computations if sample_ids[c.evaluation_run_sample_id] in annotated_samples]
    ac = question_scores(computations, sample_ids, AC, {}).get('AC', {})
    for item, trace_id in traces.items():
      if samples[trace_id] in ac:
        scores.setdefault((run.arm, run.repetition), {})[item] = ac[samples[trace_id]]
  return scores


async def answers(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str], annotations_dir: Path
) -> list[dict[str, Any]]:
  humans, flagged, ties, key = read_annotations(annotations_dir)
  finals = final_grades(humans, flagged, ties)
  rows = human_rows(humans, flagged, ties, finals)
  scores = await item_scores(db_manager, configurations, arms, key)
  for arm, repetition in sorted(scores, key=lambda found: (ARMS.index(found[0]), found[1])):
    rows.extend(rater_rows(arm, repetition, scores[(arm, repetition)], humans, finals))
  return rows


def table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  lines = ['| Rater | Rep | Reference | Statistic | Items | Value |', '|---|--:|---|---|--:|--:|']
  lines.extend(
    f'| {row["rater"]} | {"–" if row["repetition"] is None else row["repetition"]} | {row["reference"]} | '
    f'{row["statistic"]} | {"–" if row["items"] is None else row["items"]} | {rounded(row["value"])} |'
    for row in rows
  )
  return lines


def by_configuration(grades: Mapping[str, float], key: Key, labels: Mapping[str, str]) -> dict[str, dict[str, float]]:
  scored: dict[str, dict[str, float]] = {label: {} for label in labels.values()}
  for item, grade in grades.items():
    configuration, _, _, question = key[item]
    scored[labels[configuration]][question] = grade
  return scored


def ranking_row(
  rater: str,
  repetition: int | None,
  scored: Mapping[str, Mapping[str, float]],
  human: Mapping[str, float | None] | None,
) -> dict[str, Any]:
  means = {label: mean(questions.values()) if questions else None for label, questions in scored.items()}
  present = [value for value in means.values() if value is not None]
  pairs, significant = compare_pairs(scored, list(scored))
  return {
    'rater': rater,
    'repetition': repetition,
    'means': means,
    'questions': {label: len(questions) for label, questions in scored.items()},
    'ranks': {
      label: None if value is None else 1 + sum(other > value for other in present) for label, value in means.items()
    },
    'tau_b': None
    if human is None or None in (*means.values(), *human.values())
    else kendall_tau_b(present, [value for value in human.values() if value is not None]),
    'significant': significant,
    'power': None if significant is None else significant / len(pairs),
    'pairs': pairs,
  }


async def answer_rankings(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str], annotations_dir: Path
) -> list[dict[str, Any]]:
  humans, flagged, ties, key = read_annotations(annotations_dir)
  annotated = {configuration for configuration, *_ in key.values()}
  labels = {c.id: f'{c.agent}/{c.model}' for c in configurations if c.id in annotated}
  if labels.keys() != annotated:
    raise ValueError(f'the configs have no configuration {sorted(annotated - labels.keys())}')
  human = ranking_row('final', None, by_configuration(final_grades(humans, flagged, ties), key, labels), None)
  scores = await item_scores(db_manager, configurations, arms, key)
  return [
    human,
    *(
      ranking_row(arm, repetition, by_configuration(scores[(arm, repetition)], key, labels), human['means'])
      for arm, repetition in sorted(scores, key=lambda found: (ARMS.index(found[0]), found[1]))
    ),
  ]


def rankings_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  labels = list(rows[0]['means']) if rows else []
  lines = [
    '| Rater | Rep | ' + ' | '.join(labels) + ' | τ-b vs final | Significant pairs | Power |',
    '|---|--:|' + '--:|' * len(labels) + '--:|--:|--:|',
  ]
  for row in rows:
    cells = [
      '–'
      if row['means'][label] is None
      else f'{rounded(row["means"][label])} ({row["questions"][label]}) #{row["ranks"][label]}'
      for label in labels
    ]
    significant = '–' if row['significant'] is None else f'{row["significant"]}/{len(row["pairs"])}'
    lines.append(
      f'| {row["rater"]} | {"–" if row["repetition"] is None else row["repetition"]} | '
      + ' | '.join(cells)
      + f' | {rounded(row["tau_b"])} | {significant} | {rounded(row["power"])} |'
    )
  return lines
