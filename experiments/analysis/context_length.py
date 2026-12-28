from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any
from uuid import UUID

from syllo_eval.infrastructure import DatabaseManager
from syllo_eval.infrastructure.unit_of_work import UnitOfWork
from syllo_eval.model import MetricComputationStatus

from ablation_metrics import GoldClaimsContextualRecallSC
from analysis import attribution
from analysis.relevance import cohen_kappa
from analysis.runs import JudgeRun, finished_runs, gold_documents, judge_runs, load_attempts, rounded
from config import Configuration

ARMS = ('main', 'sc', 'deepeval', 'openevals', 'promptfoo')
PARTS = (('below 40k', 0, 40_000), ('40k–160k', 40_000, 160_000), ('above 160k', 160_000, None))
Claim = tuple[str, str]


async def source_traces(db_manager: DatabaseManager, run: JudgeRun) -> dict[UUID, str]:
  async with UnitOfWork(db_manager) as uow:
    run_samples = await uow.evaluation_run_samples.list_by_evaluation_run(run.source_run_id)
  return {run_sample.sample_id: run_sample.trace_id for run_sample in run_samples if run_sample.trace_id}


async def claim_verdicts(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str]
) -> tuple[dict[tuple[str, int], dict[Claim, bool]], dict[str, bool], dict[str, int], dict[str, UUID]]:
  finished = await finished_runs(db_manager)
  runs = [
    run for run in judge_runs(finished, configurations, arms) if run.reported and run.configuration.benchmark == 'erb'
  ]
  tokens: dict[str, int] = {}
  questions: dict[str, UUID] = {}
  claims: set[Claim] = set()
  for run in judge_runs(finished, configurations, ('sc',), campaign=True):
    if not run.reported or run.configuration.benchmark != 'erb':
      continue
    traces = await source_traces(db_manager, run)
    computations, sample_ids = await load_attempts(db_manager, run.run_ids, {GoldClaimsContextualRecallSC.metric_name})
    for computation in computations:
      if sample_ids[computation.evaluation_run_sample_id] in run.long_recall:
        continue
      metadata = computation.metadata or {}
      if computation.status is MetricComputationStatus.FAILED:
        raise ValueError(
          f'unit {computation.id} failed with {metadata.get("failure")!r}; score it again before the analysis'
        )
      if computation.status is MetricComputationStatus.COMPLETED and metadata.get('statement_results'):
        question = sample_ids[computation.evaluation_run_sample_id]
        trace = traces[question]
        questions[trace] = question
        tokens[trace] = metadata['judge_usage']['input_tokens']
        claims.update((trace, result['claim_id']) for result in metadata['statement_results'])
  gold = await gold_documents(db_manager)
  verdicts: defaultdict[tuple[str, int], dict[Claim, bool]] = defaultdict(dict)
  supported: dict[str, bool] = {}
  for run in runs:
    if run.arm not in arms:
      continue
    traces = await source_traces(db_manager, run)
    for decision in await attribution.run_decisions(db_manager, run, gold):
      claim = (traces[decision.sample_id], decision.item_id)
      if claim in claims:
        verdicts[(run.arm, run.repetition)][claim] = decision.accepted
        supported[claim[0]] = decision.gold
  for (arm, repetition), found in verdicts.items():
    if missing := claims - found.keys():
      raise ValueError(f'{arm} {repetition} has no verdict on {len(missing)} claims, such as {min(missing)}')
  return dict(verdicts), supported, tokens, questions


def length_rows(
  verdicts: Mapping[tuple[str, int], Mapping[Claim, bool]],
  supported: Mapping[str, bool],
  tokens: Mapping[str, int],
  questions: Mapping[str, UUID],
) -> list[dict[str, Any]]:
  rows: list[dict[str, Any]] = []
  for part, low, high in PARTS:
    traces = {trace for trace, count in tokens.items() if low <= count and (high is None or count < high)}
    for (arm, repetition), found in sorted(verdicts.items()):
      pairs = [(accepted, supported[trace]) for (trace, _), accepted in found.items() if trace in traces]
      negatives = [accepted for accepted, label in pairs if not label]
      positives = [accepted for accepted, label in pairs if label]
      rows.append(
        {
          'part': part,
          'tokens_min': low,
          'tokens_max': high,
          'traces': len(traces),
          'questions': len({questions[trace] for trace in traces}),
          'claims': len(pairs),
          'unsupported': len(negatives),
          'arm': arm,
          'repetition': repetition,
          'kappa': cohen_kappa(pairs),
          'false_positive_rate': sum(negatives) / len(negatives) if negatives else None,
          'false_negative_rate': 1 - sum(positives) / len(positives) if positives else None,
        }
      )
  return rows


async def context_length(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str]
) -> list[dict[str, Any]]:
  return length_rows(*await claim_verdicts(db_manager, configurations, arms))


def table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  lines = [
    '| Part | Questions | Traces | Claims | Unsupported | Arm | Rep | κ | False positives | False negatives |',
    '|---|--:|--:|--:|--:|---|--:|--:|--:|--:|',
  ]
  for row in rows:
    unsupported = f'{row["unsupported"]} ({row["unsupported"] / row["claims"]:.1%})' if row['claims'] else '0'
    rates = [
      '–' if row[rate] is None else f'{row[rate]:.1%}' for rate in ('false_positive_rate', 'false_negative_rate')
    ]
    lines.append(
      f'| {row["part"]} | {row["questions"]} | {row["traces"]} | {row["claims"]} | {unsupported} | '
      f'{row["arm"]} | {row["repetition"]} | '
      f'{rounded(row["kappa"])} | ' + ' | '.join(rates) + ' |'
    )
  return lines
