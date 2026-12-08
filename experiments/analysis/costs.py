import json
import sqlite3
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from math import fsum
from pathlib import Path
from statistics import mean, median
from typing import Any

from syllo_eval.evaluation.metrics.implementations.rag.contextual_precision_judge import (
  ContextualPrecisionDocumentJudgeMetric,
)
from syllo_eval.infrastructure import DatabaseManager
from syllo_eval.infrastructure.unit_of_work import UnitOfWork
from syllo_eval.model import EvaluationSampleStatus

from analysis.runs import REPORTED_AGENTS, finished_runs, judge_runs, latest_attempts
from analysis.scores import LABELS
from config import Configuration, JudgePrices
from openevals_baseline import OpenEvalsRetrievalRelevance
from promptfoo_baseline import PromptfooContextRelevance

ARMS = ('main', 'sc', 'wt', 'deepeval', 'agentevals', 'openevals', 'promptfoo', 'strands')
STORES = {
  ContextualPrecisionDocumentJudgeMetric.metric_name: 'judge_verdicts.sqlite',
  OpenEvalsRetrievalRelevance.metric_name: 'openevals_verdicts.sqlite',
  PromptfooContextRelevance.metric_name: 'promptfoo_verdicts.sqlite',
}
TOKENS = ('input_tokens', 'cached_input_tokens', 'cache_creation_input_tokens', 'output_tokens')
SUMS = ('judged', 'calls', *TOKENS, 'designed', 'paid')


def price(usage: Mapping[str, Any] | None, prices: JudgePrices) -> float:
  usage = usage or {}
  uncached = (usage.get('input_tokens') or 0) - (usage.get('cached_input_tokens') or 0)
  return (
    (uncached + (usage.get('cache_creation_input_tokens') or 0)) * prices.input
    + (usage.get('cached_input_tokens') or 0) * prices.cached_input
    + (usage.get('output_tokens') or 0) * prices.output
  ) / 1e6


def store_costs(path: Path, prices: JudgePrices) -> dict[str, float]:
  db = sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True)
  try:
    records = [json.loads(response) for (response,) in db.execute('SELECT response FROM verdicts')]
  finally:
    db.close()
  return {r['response_id']: price(r.get('usage'), prices) + price(r.get('retry_usage'), prices) for r in records}


def _response_ids(metadata: Mapping[str, Any]) -> list[str]:
  ids = metadata.get('judge_response_ids')
  return ids if isinstance(ids, list) else [metadata['judge_response_id']] if metadata.get('judge_response_id') else []


def _summed(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  return {key: sum(row[key] for row in rows) for key in SUMS}


def _latency(seconds: Sequence[float]) -> dict[str, float | None]:
  return {'latency_mean': mean(seconds) if seconds else None, 'latency_median': median(seconds) if seconds else None}


async def costs(
  db_manager: DatabaseManager,
  configurations: Sequence[Configuration],
  arms: Collection[str],
  *,
  stores_dir: Path,
  prices: JudgePrices | None,
) -> list[dict[str, Any]]:
  if prices is None:
    raise ValueError('configs/models.yaml gives the judge no prices')
  runs = await finished_runs(db_manager)
  starts = {run.id: run.start_time for run in runs}
  units: list[dict[str, Any]] = []
  latencies: dict[tuple[str, str, int], list[float]] = {}
  questions: dict[tuple[str, str, int], int] = {}
  for run in judge_runs(runs, configurations, arms):
    if run.configuration.benchmark != 'tau2' and run.configuration.agent not in REPORTED_AGENTS:
      continue
    if run.configuration.degradation:
      continue
    async with UnitOfWork(db_manager) as uow:
      attempts = [
        (
          await uow.evaluation_run_samples.list_by_evaluation_run(run_id),
          await uow.metric_computations.list_by_evaluation_run(run_id),
        )
        for run_id in run.run_ids
      ]
    computations, sample_ids = latest_attempts(attempts, LABELS)
    run_of = {run_sample.id: run_sample.evaluation_run_id for run_samples, _ in attempts for run_sample in run_samples}
    key = (run.configuration.id, run.arm, run.repetition)
    questions[key] = len(set(sample_ids.values()))
    # Latency comes from the first run over the most metrics: a superseded partial pass can precede it, and later runs
    # re-score some samples or metrics.
    widths = [len({c.metric for c in run_computations if c.metric in LABELS}) for _, run_computations in attempts]
    latencies[key] = [
      (run_sample.ended_at - run_sample.started_at).total_seconds()
      for run_sample in attempts[widths.index(max(widths))][0]
      if run_sample.status is EvaluationSampleStatus.COMPLETED and run_sample.started_at and run_sample.ended_at
    ]
    for computation in computations:
      metadata = computation.metadata or {}
      usage = metadata.get('judge_usage') or {}
      designed = price(usage, prices)
      unit: dict[str, Any] = {
        'key': key,
        'benchmark': run.configuration.benchmark,
        'metric': LABELS[computation.metric],
        'sample': sample_ids[computation.evaluation_run_sample_id],
        'calls': metadata.get('judge_calls') or 0,
        **{token: usage.get(token) or 0 for token in TOKENS},
        'designed': designed,
        'paid': designed,
        'ids': [],
      }
      if computation.metric in STORES:
        unit['store'] = computation.metric
        unit['ids'] = _response_ids(metadata)
        unit['start'] = starts[run_of[computation.evaluation_run_sample_id]]
      units.append(unit)
  stored = {
    metric: store_costs(stores_dir / STORES[metric], prices) for metric in {u['store'] for u in units if u['ids']}
  }
  subtract_reused(units, stored)
  return cost_rows(units, questions, latencies)


def subtract_reused(units: Sequence[dict[str, Any]], stored: Mapping[str, Mapping[str, float]]) -> None:
  first_use: dict[tuple[str, int, str, str], tuple[datetime, str]] = {}
  for unit in units:
    configuration, arm, repetition = unit['key']
    for response_id in unit['ids']:
      owner = (arm, repetition, unit['store'], response_id)
      first_use[owner] = min(first_use.get(owner, (unit['start'], configuration)), (unit['start'], configuration))
  # A configuration's usage counts each verdict it used once; a verdict reused from an earlier one was not paid again.
  reused: set[tuple[str, tuple[str, int, str, str]]] = set()
  for unit in units:
    configuration, arm, repetition = unit['key']
    for response_id in unit['ids']:
      owner = (arm, repetition, unit['store'], response_id)
      if first_use[owner][1] != configuration and (configuration, owner) not in reused:
        reused.add((configuration, owner))
        if response_id not in stored[unit['store']]:
          raise ValueError(f'{STORES[unit["store"]]} lacks the reused verdict {response_id}')
        unit['paid'] -= stored[unit['store']][response_id]


def cost_rows(
  units: Sequence[Mapping[str, Any]],
  questions: Mapping[tuple[str, str, int], int],
  latencies: Mapping[tuple[str, str, int], Sequence[float]],
) -> list[dict[str, Any]]:
  groups: defaultdict[tuple[str, str, int, str], dict[Any, dict[str, Any]]] = defaultdict(dict)
  for unit in units:
    configuration, arm, repetition = unit['key']
    for metric in (unit['metric'], 'all'):
      sample = groups[(configuration, arm, repetition, metric)].setdefault(unit['sample'], dict.fromkeys(SUMS, 0))
      for field in SUMS[1:]:
        sample[field] += unit[field]
      sample['judged'] = int(sample['calls'] > 0)
  benchmark_of = {unit['key'][0]: unit['benchmark'] for unit in units}
  rows: list[dict[str, Any]] = []
  pooled: defaultdict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
  for (configuration, arm, repetition, metric), samples in groups.items():
    key = (configuration, arm, repetition)
    row = {
      'benchmark': benchmark_of[configuration],
      'configuration': configuration,
      'arm': arm,
      'repetition': repetition,
      'metric': metric,
      'questions': questions[key],
      **_summed(list(samples.values())),
      **_latency(latencies[key] if metric == 'all' else []),
    }
    rows.append(row)
    pooled[(row['benchmark'], arm, repetition, metric)].append(row)
  for (benchmark, arm, repetition, metric), found in pooled.items():
    seconds = (
      [s for row in found for s in latencies[(row['configuration'], arm, repetition)]] if metric == 'all' else []
    )
    rows.append(
      {
        'benchmark': benchmark,
        'configuration': f'{benchmark}/reported',
        'arm': arm,
        'repetition': repetition,
        'metric': metric,
        'questions': sum(row['questions'] for row in found),
        **_summed(found),
        **_latency(seconds),
      }
    )
  return rows


def table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  lines: list[str] = []
  for title, per, metric_rows in (
    ('Per metric, per judged question', 'judged', True),
    ('All metrics, per question', 'questions', False),
  ):
    lines += [
      *([''] if lines else []),
      f'{title}:',
      '| Configuration | Arm | Rep | Metric | Questions | Judged | Calls | Input (k) | Cached | Output (k) | $ '
      '| Designed $ | Paid $ | Latency mean (s) | Latency median (s) |',
      '|---|---|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|',
    ]
    for row in rows:
      if (row['metric'] != 'all') != metric_rows or (metric_rows and not row['configuration'].endswith('/reported')):
        continue
      count = row[per] or 1
      prompt = row['input_tokens'] + row['cache_creation_input_tokens']
      cached = row['cached_input_tokens'] / row['input_tokens'] if row['input_tokens'] else 0
      latency = ['–' if row[field] is None else f'{row[field]:.1f}' for field in ('latency_mean', 'latency_median')]
      lines.append(
        f'| {row["configuration"]} | {row["arm"]} | {row["repetition"]} | {row["metric"]} | {row["questions"]} | '
        f'{row["judged"]} | {row["calls"] / count:.1f} | {prompt / count / 1e3:.1f} | {cached:.0%} | '
        f'{row["output_tokens"] / count / 1e3:.2f} | {row["designed"] / count:.4f} | {row["designed"]:.2f} | '
        f'{row["paid"]:.2f} | ' + ' | '.join(latency) + ' |'
      )
  lines += [
    '',
    '| CP reuse (latest attempts) | Arm | Rep | Designed $ | Paid $ | Saved | Designed $/judged q | Paid $/judged q |',
    '|---|---|--:|--:|--:|--:|--:|--:|',
  ]
  totals: defaultdict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
  for row in rows:
    if not row['configuration'].endswith('/reported'):
      continue
    arm, repetition = row['arm'], row['repetition']
    if row['metric'] == 'all':
      totals[(arm, repetition)].append(row)
    if row['metric'] == 'CP' and row['designed'] != row['paid']:
      designed, paid, judged = row['designed'], row['paid'], row['judged']
      lines.append(
        f'| {row["benchmark"]} | {arm} | {repetition} | {designed:.2f} | {paid:.2f} | {1 - paid / designed:.0%} | '
        f'{designed / judged:.4f} | {paid / judged:.4f} |'
      )
  lines += [
    '',
    '| All reported benchmarks | Rep | Designed $ | Paid $ |',
    '|---|--:|--:|--:|',
  ]
  for (arm, repetition), found in sorted(totals.items()):
    designed, paid = (fsum(row[field] for row in found) for field in ('designed', 'paid'))
    lines.append(f'| {arm} | {repetition} | {designed:.2f} | {paid:.2f} |')
  return lines
