from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from analysis.multi_gold import contextual_precision
from analysis.power import RESAMPLES, SEED, TOLERANCE
from analysis.runs import rounded
from input_growth import FRAMEWORKS, lists, record_key
from judge import JUDGE_OUTCOMES

COHORTS = ('all', 'absent', 'first', 'middle', 'last')
PER_DOCUMENT = FRAMEWORKS[0]


@dataclass(frozen=True)
class DocumentList:
  sample_id: str
  cohort: str
  doc_ids: tuple[str, ...]
  gold_ids: frozenset[str]


def list_verdicts(
  framework: str, documents: DocumentList, found: Mapping
) -> tuple[list[bool] | None, str | None] | None:
  units = documents.doc_ids if framework == PER_DOCUMENT else (documents.doc_ids,)
  keys = [(framework, documents.sample_id, unit) for unit in units]
  records = [found[key] for key in keys if key in found]
  for record in records:
    if record.get('status') not in (None, 'COMPLETED') and (failure := record.get('failure')) not in JUDGE_OUTCOMES:
      raise ValueError(
        f'{framework} unit of {documents.sample_id} failed with {failure!r}; score it again before the analysis'
      )
  if len(records) < len(keys):
    return None
  failed = next((record for record in records if record['status'] != 'COMPLETED'), None)
  if failed is not None:
    return None, failed['failure']
  verdicts = [verdict for record in records for verdict in record['verdicts']]
  return (verdicts, None) if len(verdicts) == len(documents.doc_ids) else (None, 'misaligned')


def rows(
  questions: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], sizes: Sequence[int]
) -> list[dict[str, Any]]:
  planned = [
    DocumentList(
      question['sample_id'],
      question['cohort'],
      tuple(document['id'] for document in documents),
      frozenset((question['gold']['id'],)),
    )
    for n in sizes
    for question in questions
    for _, documents in lists(question, [n])
  ]
  return _rows(planned, records)


def archived_rows(records: Sequence[Mapping[str, Any]], sizes: Sequence[int] = ()) -> list[dict[str, Any]]:
  gold_by_sample: defaultdict[str, set[str]] = defaultdict(set)
  attempts: dict[tuple[int, str], tuple[str, tuple[str, ...]]] = {}
  for record in records:
    sample = record['sample_id']
    if 'doc_ids' not in record:
      if record['gold']:
        gold_by_sample[sample].add(record['doc_id'])
      continue
    n = record['n']
    if sizes and n not in sizes:
      continue
    gold_by_sample[sample].update(record.get('gold_ids', ()))
    ordered = tuple(record['doc_ids'])
    list_attempt = (record['cohort'], ordered)
    if len(ordered) != n or attempts.setdefault((n, sample), list_attempt) != list_attempt:
      raise ValueError(f'inconsistent archived list for {sample} at size {n}')
  if not attempts:
    raise ValueError('no archived lists at the requested sizes')
  planned = []
  for (n, sample), (cohort, ordered) in sorted(attempts.items()):
    gold_ids = frozenset(gold_by_sample[sample].intersection(ordered))
    if len(gold_ids) != (0 if cohort == 'absent' else 1):
      raise ValueError(f'incorrect gold count for archived list {sample} at size {n}')
    planned.append(DocumentList(sample, cohort, ordered, gold_ids))
  return _rows(planned, records, pool_sizes=True)


def _rows(
  planned: Sequence[DocumentList], records: Sequence[Mapping[str, Any]], *, pool_sizes: bool = False
) -> list[dict[str, Any]]:
  found = {record_key(record): record for record in records}
  by_size: defaultdict[int, list[DocumentList]] = defaultdict(list)
  for documents in planned:
    by_size[len(documents.doc_ids)].append(documents)
  out = []
  for framework in FRAMEWORKS:
    groups: list[tuple[int | str, list[Any]]] = []
    for n, requested in by_size.items():
      judged = [(documents, list_verdicts(framework, documents, found)) for documents in requested]
      if all(judgment is None for _, judgment in judged):
        continue
      units = []
      for documents, judgment in judged:
        verdicts, failure = judgment or (None, 'missing')
        labels = [document in documents.gold_ids for document in documents.doc_ids]
        reference = list_verdicts(PER_DOCUMENT, documents, found)
        units.append((documents.cohort, documents.sample_id, labels, verdicts, failure, reference and reference[0]))
      groups.append((n, units))
    if pool_sizes and len(groups) > 1:
      groups.append(('all', [unit for _, units in groups for unit in units]))
    for size, units in groups:
      for cohort in COHORTS:
        chosen = [unit[1:] for unit in units if cohort in ('all', unit[0])]
        if chosen:
          out.append(
            {'framework': framework, 'n': size, 'cohort': cohort, **summary(chosen, framework != PER_DOCUMENT)}
          )
  return out


def summary(
  units: Sequence[tuple[str, list[bool], list[bool] | None, str | None, list[bool] | None]], compare: bool
) -> dict:
  counts = np.asarray([_counts(labels, verdicts) for _, labels, verdicts, _, _ in units], dtype=float)
  by_question: defaultdict[str, np.ndarray] = defaultdict(lambda: np.zeros(4))
  for (sample, _, _, _, _), count in zip(units, counts, strict=True):
    by_question[sample] += count
  totals = np.asarray(list(by_question.values()))
  resampled = totals[np.random.default_rng(SEED).integers(0, len(totals), (RESAMPLES, len(totals)))].sum(axis=1)
  completed = [(labels, verdicts, reference) for _, labels, verdicts, _, reference in units if verdicts is not None]
  completed_counts = counts[[verdicts is not None for _, _, verdicts, _, _ in units]].sum(axis=0)
  errors = [contextual_precision(verdicts) - contextual_precision(labels) for labels, verdicts, _ in completed]
  agreeing = [(v == r) for _, verdicts, reference in completed if reference for v, r in zip(verdicts, reference)]
  sensitivity, specificity, accuracy = _rates(totals.sum(axis=0))
  _, _, accuracies = _rates(resampled.T)
  return {
    'lists': len(units),
    'complete_lists': len(completed),
    'verdicts': int(counts[:, [1, 3]].sum()),
    'usable_verdicts': int(completed_counts[[1, 3]].sum()),
    'failed': dict(Counter(failure for _, _, verdicts, failure, _ in units if verdicts is None)),
    'sensitivity': sensitivity,
    'specificity': specificity,
    'balanced_accuracy': accuracy,
    'completed_balanced_accuracy': _rates(completed_counts)[2],
    'ci': None if accuracy is None else [float(q) for q in np.nanpercentile(accuracies, [2.5, 97.5])],
    'cp_exact': sum(abs(error) < TOLERANCE for error in errors) / len(errors) if errors else None,
    'cp_mae': float(np.mean(np.abs(errors))) if errors else None,
    'cp_over': sum(error > TOLERANCE for error in errors),
    'cp_under': sum(error < -TOLERANCE for error in errors),
    'agreement': sum(agreeing) / len(agreeing) if compare and agreeing else None,
  }


def _counts(labels: list[bool], verdicts: list[bool] | None) -> tuple[int, int, int, int]:
  if verdicts is None:
    return 0, sum(labels), 0, labels.count(False)
  pairs = list(zip(verdicts, labels, strict=True))
  return sum(v and g for v, g in pairs), sum(labels), sum(not v and not g for v, g in pairs), labels.count(False)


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
    '| Framework | n | Cohort | Complete lists | Usable verdicts | Sensitivity | Specificity | BA | 95% CI | '
    'Completed-list BA | CP exact | CP MAE | Agreement |',
    '|---|--:|---|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|',
  ]
  for row in rows:
    ci = '–' if row['ci'] is None else f'{row["ci"][0]:.2%}–{row["ci"][1]:.2%}'
    ba, completed = row['balanced_accuracy'], row['completed_balanced_accuracy']
    accuracy = '–' if ba is None else f'{ba:.2%}'
    completed_accuracy = '–' if completed is None else f'{completed:.2%}'
    lines.append(
      f'| {row["framework"]} | {row["n"]} | {row["cohort"]} | {row["complete_lists"]}/{row["lists"]} | '
      f'{row["usable_verdicts"]}/{row["verdicts"]} | {rounded(row["sensitivity"])} | {rounded(row["specificity"])} | '
      f'{accuracy} | {ci} | {completed_accuracy} | {rounded(row["cp_exact"])} | '
      f'{rounded(row["cp_mae"])} | {rounded(row["agreement"])} |'
    )
  return lines
