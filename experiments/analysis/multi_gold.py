import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analysis.costs import price
from analysis.runs import rounded
from config import EXPERIMENTS_DIR, JudgePrices

INPUTS = EXPERIMENTS_DIR / 'rq3' / 'multi-gold'
JUDGES = ('per-document', 'sc', 'deepeval')
SIZES = ('80', '320')
RESAMPLES = 10_000
THIRDS = ('first third', 'middle third', 'last third')


@dataclass(frozen=True)
class Inputs:
  questions: dict[str, dict[str, Any]]
  units: dict[tuple[str, str, str], dict[str, str]]
  ambiguous: frozenset[tuple[str, str]]
  gold_review: list[dict[str, str]]
  blind_labels: list[dict[str, str]]
  distractors: list[dict[str, str]]


def _csv(path: Path) -> list[dict[str, str]]:
  with path.open(newline='') as handle:
    return list(csv.DictReader(handle))


def read_inputs(directory: Path) -> Inputs:
  questions = {question['id']: question for question in json.loads((directory / 'lists.json').read_text())}
  units = {
    (unit['judge'], unit['question'], unit['document'] or unit['n']): unit for unit in _csv(directory / 'verdicts.csv')
  }
  gold_review = _csv(directory / 'gold-review.csv')
  return Inputs(
    questions,
    units,
    frozenset((row['question'], row['document']) for row in gold_review if row['ambiguous'] == '1'),
    gold_review,
    _csv(directory / 'blind-labels.csv'),
    _csv(directory / 'deepeval-accepted-distractors.csv'),
  )


def verdicts(inputs: Inputs, judge: str, question: str, n: str) -> list[bool] | None:
  documents = inputs.questions[question]['lists'][n]
  if judge == 'per-document':
    return [inputs.units[(judge, question, document)]['verdicts'] == '1' for document in documents]
  unit = inputs.units.get((judge, question, n))
  if unit is None or unit['status'] != 'COMPLETED' or len(unit['verdicts']) != int(n):
    return None
  return [verdict == '1' for verdict in unit['verdicts']]


def gold_slots(inputs: Inputs, question: str, n: str, exclude_ambiguous: bool = False) -> list[int]:
  golds = set(inputs.questions[question]['gold_ids'])
  return [
    slot
    for slot, document in enumerate(inputs.questions[question]['lists'][n])
    if document in golds and not (exclude_ambiguous and (question, document) in inputs.ambiguous)
  ]


def _recall(inputs: Inputs, judge: str, question: str, n: str, exclude_ambiguous: bool) -> float | None:
  found, golds = verdicts(inputs, judge, question, n), gold_slots(inputs, question, n, exclude_ambiguous)
  return None if found is None or not golds else sum(found[slot] for slot in golds) / len(golds)


def _sign_p(wins: int, losses: int) -> float | None:
  n, k = wins + losses, min(wins, losses)
  return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else None


def _paired(
  inputs: Inputs,
  rng: random.Random,
  name: str,
  a: tuple[str, str],
  b: tuple[str, str],
  questions: Sequence[str],
  exclude_ambiguous: bool = False,
) -> dict[str, Any]:
  pairs = [
    (_recall(inputs, a[0], question, a[1], exclude_ambiguous), _recall(inputs, b[0], question, b[1], exclude_ambiguous))
    for question in questions
  ]
  kept = [(x, y) for x, y in pairs if x is not None and y is not None]
  differences = [x - y for x, y in kept]
  means = sorted(statistics.fmean(rng.choices(differences, k=len(differences))) for _ in range(RESAMPLES))
  wins, losses = sum(d > 0 for d in differences), sum(d < 0 for d in differences)
  left_out = [statistics.fmean(differences[:i] + differences[i + 1 :]) for i in range(len(differences))]
  return {
    'kind': 'paired',
    'comparison': name,
    'questions': len(differences),
    'eligible_questions': len(questions),
    'mean_difference': statistics.fmean(differences),
    'ci': [means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]],
    'wins': wins,
    'ties': len(differences) - wins - losses,
    'losses': losses,
    'sign_p': _sign_p(wins, losses),
    'leave_one_out': [min(left_out), max(left_out)],
    'mean_recall': [statistics.fmean(x for x, _ in kept), statistics.fmean(y for _, y in kept)],
  }


def contextual_precision(relevant: Sequence[bool]) -> float:
  hits, total = 0, 0.0
  for rank, found in enumerate(relevant, 1):
    if found:
      hits += 1
      total += hits / rank
  return total / hits if hits else 0.0


def _judge_row(inputs: Inputs, judge: str, n: str, prices: JudgePrices) -> dict[str, Any]:
  usable = accepted_golds = golds_seen = accepted_others = others = 0
  errors, judge_cp, label_cp, recalls = [], [], [], []
  thirds = [[0, 0] for _ in THIRDS]
  for question, entry in inputs.questions.items():
    found = verdicts(inputs, judge, question, n)
    if found is None:
      recalls.append(0.0)
      continue
    usable += 1
    golds = set(gold_slots(inputs, question, n))
    hits = sum(found[slot] for slot in golds)
    accepted_golds += hits
    recalls.append(hits / len(golds))
    golds_seen += len(golds)
    accepted_others += sum(1 for slot, verdict in enumerate(found) if verdict and slot not in golds)
    others += len(found) - len(golds)
    labels = [document in entry['gold_ids'] for document in entry['lists'][n]]
    judge_cp.append(contextual_precision(found))
    label_cp.append(contextual_precision(labels))
    errors.append(judge_cp[-1] - label_cp[-1])
    for slot in golds:
      third = thirds[min(2, 3 * slot // int(n))]
      third[0] += found[slot]
      third[1] += 1
  keys = (
    [(judge, question, document) for question, entry in inputs.questions.items() for document in entry['lists'][n]]
    if judge == 'per-document'
    else [(judge, question, n) for question in inputs.questions]
  )
  units = [inputs.units[key] for key in keys]
  paid = [unit for unit in units if unit['paid'] == '1']
  seconds = [float(unit['latency']) for unit in paid]
  unit_costs = [
    price({field: int(unit[field] or 0) for field in ('input_tokens', 'cached_input_tokens', 'output_tokens')}, prices)
    for unit in units
  ]
  return {
    'kind': 'judge',
    'judge': judge,
    'n': n,
    'usable': usable,
    'questions': len(inputs.questions),
    'golds_accepted': accepted_golds,
    'golds': golds_seen,
    'mean_gold_recall': statistics.fmean(recalls),
    'others_accepted': accepted_others,
    'others': others,
    'judge_cp': statistics.fmean(judge_cp),
    'label_cp': statistics.fmean(label_cp),
    'cp_mae': statistics.fmean(abs(error) for error in errors),
    'cp_bias': statistics.fmean(errors),
    'thirds': {name: third for name, third in zip(THIRDS, thirds)},
    'calls': len(paid),
    'cost': sum(cost for cost, unit in zip(unit_costs, units) if unit['paid'] == '1'),
    'designed_cost': sum(unit_costs),
    'seconds_mean': statistics.fmean(seconds),
    'seconds_max': max(seconds),
  }


def multi_gold(*, inputs_dir: Path, prices: JudgePrices | None) -> list[dict[str, Any]]:
  if prices is None:
    raise ValueError('configs/models.yaml gives the judge no prices')
  inputs = read_inputs(inputs_dir)
  questions = sorted(inputs.questions)
  # One stream for every comparison, drawn in this order, as the published run drew it.
  rng = random.Random('rq3-full:bootstrap')
  per_document_sc = (('per-document', '320'), ('sc', '320'))
  types = sorted({entry['type'] for entry in inputs.questions.values()})
  batches = sorted({entry['batch'] for entry in inputs.questions.values()})
  rows = [
    _paired(inputs, rng, 'per-document − SC, 320', *per_document_sc, questions),
    _paired(inputs, rng, 'per-document − SC, 320, no ambiguous golds', *per_document_sc, questions, True),
    *(
      _paired(
        inputs,
        rng,
        f'per-document − SC, 320, {kind}',
        *per_document_sc,
        [q for q in questions if inputs.questions[q]['type'] == kind],
      )
      for kind in types
    ),
    *(
      _paired(
        inputs,
        rng,
        f'per-document − SC, 320, batch {batch}',
        *per_document_sc,
        [q for q in questions if inputs.questions[q]['batch'] == batch],
      )
      for batch in batches
    ),
    _paired(inputs, rng, 'per-document − SC, 80', ('per-document', '80'), ('sc', '80'), questions),
    _paired(inputs, rng, 'SC 320 − SC 80', ('sc', '320'), ('sc', '80'), questions),
    _paired(inputs, rng, 'DeepEval 320 − DeepEval 80', ('deepeval', '320'), ('deepeval', '80'), questions),
    _paired(inputs, rng, 'per-document − DeepEval, 320', ('per-document', '320'), ('deepeval', '320'), questions),
    _paired(inputs, rng, 'SC − DeepEval, 320', ('sc', '320'), ('deepeval', '320'), questions),
    _paired(inputs, rng, 'SC − DeepEval, 80', ('sc', '80'), ('deepeval', '80'), questions),
  ]
  rows += [_judge_row(inputs, judge, n, prices) for judge in JUDGES for n in SIZES]
  gold = {(question, document) for question, entry in inputs.questions.items() for document in entry['gold_ids']}
  by_category: defaultdict[str, Counter[str]] = defaultdict(Counter)
  for label in inputs.blind_labels:
    for category in label['categories'].split(';'):
      by_category[category][label['label']] += 1
  rows.append(
    {
      'kind': 'labels',
      'gold_review': dict(Counter(row['label'] for row in inputs.gold_review)),
      'gold_review_ambiguous': len(inputs.ambiguous),
      'blind_labels': {category: dict(labels) for category, labels in sorted(by_category.items())},
      'blind_labels_agreeing': sum(
        (row['label'] == 'supports') == ((row['question'], row['document']) in gold) for row in inputs.blind_labels
      ),
      'blind_labels_total': len(inputs.blind_labels),
      'deepeval_accepted_distractors': len(inputs.distractors),
      'nearest_gold_rejected': sum(row['nearest_gold_verdict'] == '0' for row in inputs.distractors),
      'reason_fits_another_document': sum(row['best_offset'] != '0' for row in inputs.distractors),
    }
  )
  return rows


def table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  lines = [
    'Paired rows include only questions where both sides scored the list.',
    '',
    '| Exploratory comparison | Paired / eligible questions | Difference (points) | Unadjusted 95% CI (points) | '
    'Higher / same / lower | Raw sign p | '
    'Leave one out (points) |',
    '|---|--:|--:|---|---|--:|---|',
  ]
  for row in rows:
    if row['kind'] == 'paired':
      low, high = row['ci']
      first, last = row['leave_one_out']
      lines.append(
        f'| {row["comparison"]} | {row["questions"]}/{row["eligible_questions"]} | '
        f'{100 * row["mean_difference"]:+.1f} | [{100 * low:+.1f}, {100 * high:+.1f}] | '
        f'{row["wins"]} / {row["ties"]} / {row["losses"]} | '
        f'{rounded(row["sign_p"])} | {100 * first:+.1f} to {100 * last:+.1f} |'
      )
  lines += [
    '',
    'End-to-end recall includes every question. A failed list scores zero.',
    '',
    '| Judge | n | Usable | End-to-end recall | Golds on usable lists | Others accepted | Judge CP | Label CP | '
    'By third | Paid calls | $ paid | $/question paid | $/question designed | s mean / max |',
    '|---|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|---|',
  ]
  for row in rows:
    if row['kind'] == 'judge':
      thirds = ' · '.join(f'{hits}/{total}' for hits, total in row['thirds'].values())
      lines.append(
        f'| {row["judge"]} | {row["n"]} | {row["usable"]}/{row["questions"]} | {row["mean_gold_recall"]:.1%} | '
        f'{row["golds_accepted"]}/{row["golds"]} | {row["others_accepted"]}/{row["others"]} | '
        f'{rounded(row["judge_cp"])} | {rounded(row["label_cp"])} | '
        f'{thirds} | {row["calls"]} | {row["cost"]:.2f} | {row["cost"] / row["questions"]:.2f} | '
        f'{row["designed_cost"] / row["questions"]:.2f} | {row["seconds_mean"]:.1f} / {row["seconds_max"]:.1f} |'
      )
  for row in rows:
    if row['kind'] == 'labels':
      lines += ['', *(f'{key}: {value}' for key, value in row.items() if key != 'kind')]
  return lines
