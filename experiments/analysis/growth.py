from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from analysis.power import RESAMPLES, SEED, TOLERANCE
from analysis.runs import rounded
from input_growth import FRAMEWORKS, lists, record_key

COHORTS = ('all', 'absent', 'first', 'middle', 'last')
PER_DOCUMENT = FRAMEWORKS[0]


def contextual_precision(verdicts: Sequence[bool]) -> float:
  hits, total = 0, 0.0
  for rank, relevant in enumerate(verdicts, 1):
    if relevant:
      hits += 1
      total += hits / rank
  return total / hits if hits else 0.0


def list_verdicts(
  framework: str, question: Mapping[str, Any], n: int, documents: Sequence[Mapping[str, Any]], found: Mapping
) -> tuple[list[bool] | None, str | None] | None:
  units = [document['id'] for document in documents] if framework == PER_DOCUMENT else [n]
  keys = [(framework, question['sample_id'], unit) for unit in units]
  if any(key not in found for key in keys):
    return None
  records = [found[key] for key in keys]
  failed = next((record for record in records if record['status'] != 'COMPLETED'), None)
  if failed is not None:
    return None, failed['failure'] or failed['status']
  return [verdict for record in records for verdict in record['verdicts']], None


def rows(
  questions: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], sizes: Sequence[int]
) -> list[dict[str, Any]]:
  found = {record_key(record): record for record in records}
  out = []
  for framework in FRAMEWORKS:
    for n in sizes:
      units = []
      for question in questions:
        _, documents = next(lists(question, [n]))
        judged = list_verdicts(framework, question, n, documents, found)
        if judged is None:
          continue
        labels = [document['id'] == question['gold']['id'] for document in documents]
        reference = list_verdicts(PER_DOCUMENT, question, n, documents, found)
        units.append((question['cohort'], labels, *judged, reference and reference[0]))
      for cohort in COHORTS:
        chosen = [unit[1:] for unit in units if cohort in ('all', unit[0])]
        if chosen:
          out.append({'framework': framework, 'n': n, 'cohort': cohort, **summary(chosen, framework != PER_DOCUMENT)})
  return out


def summary(
  units: Sequence[tuple[list[bool], list[bool] | None, str | None, list[bool] | None]], compare: bool
) -> dict:
  counts = []
  for labels, verdicts, _, _ in units:
    decisions = [not label for label in labels] if verdicts is None else verdicts
    pairs = list(zip(decisions, labels, strict=True))
    counts.append(
      [sum(d and g for d, g in pairs), sum(labels), sum(not d and not g for d, g in pairs), labels.count(False)]
    )
  totals = np.array(counts, dtype=float)
  resampled = totals[np.random.default_rng(SEED).integers(0, len(totals), (RESAMPLES, len(totals)))].sum(axis=1)
  completed = [(labels, verdicts, reference) for labels, verdicts, _, reference in units if verdicts is not None]
  errors = [contextual_precision(verdicts) - contextual_precision(labels) for labels, verdicts, _ in completed]
  agreeing = [(v == r) for _, verdicts, reference in completed if reference for v, r in zip(verdicts, reference)]
  sensitivity, specificity, accuracy = _rates(totals.sum(axis=0))
  _, _, accuracies = _rates(resampled.T)
  return {
    'lists': len(units),
    'failed': dict(Counter(failure for _, verdicts, failure, _ in units if verdicts is None)),
    'sensitivity': sensitivity,
    'specificity': specificity,
    'balanced_accuracy': accuracy,
    'ci': None if accuracy is None else [float(q) for q in np.nanpercentile(accuracies, [2.5, 97.5])],
    'cp_exact': sum(abs(error) < TOLERANCE for error in errors) / len(errors) if errors else None,
    'cp_mae': float(np.mean(np.abs(errors))) if errors else None,
    'cp_over': sum(error > TOLERANCE for error in errors),
    'cp_under': sum(error < -TOLERANCE for error in errors),
    'agreement': sum(agreeing) / len(agreeing) if compare and agreeing else None,
  }


def _rates(counts: np.ndarray) -> tuple[Any, Any, Any]:
  true_positives, positives, true_negatives, negatives = counts
  with np.errstate(invalid='ignore', divide='ignore'):
    sensitivity = true_positives / positives
    specificity = true_negatives / negatives
  if np.ndim(counts) > 1:
    return sensitivity, specificity, (sensitivity + specificity) / 2
  sensitivity = float(sensitivity) if positives else None
  specificity = float(specificity) if negatives else None
  accuracy = None if sensitivity is None or specificity is None else (sensitivity + specificity) / 2
  return sensitivity, specificity, accuracy


def table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  lines = [
    '| Framework | n | Cohort | Lists | Failed | Sensitivity | Specificity | BA | 95% CI | CP exact | CP MAE '
    '| Agreement |',
    '|---|--:|---|--:|--:|--:|--:|--:|---|--:|--:|--:|',
  ]
  for row in rows:
    ci = '–' if row['ci'] is None else f'{rounded(row["ci"][0])}–{rounded(row["ci"][1])}'
    failed = sum(row['failed'].values())
    lines.append(
      f'| {row["framework"]} | {row["n"]} | {row["cohort"]} | {row["lists"]} | {failed} | '
      f'{rounded(row["sensitivity"])} | {rounded(row["specificity"])} | {rounded(row["balanced_accuracy"])} | {ci} | '
      f'{rounded(row["cp_exact"])} | '
      f'{rounded(row["cp_mae"])} | {rounded(row["agreement"])} |'
    )
  return lines
