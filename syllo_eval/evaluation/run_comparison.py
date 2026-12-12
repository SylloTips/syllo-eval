import asyncio
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel

from syllo_eval.evaluation.evaluation_report import EvaluationReportNotAvailableError
from syllo_eval.evaluation.metrics.contracts import EvaluationMetric
from syllo_eval.infrastructure.database import DatabaseManager
from syllo_eval.infrastructure.exceptions import NotFoundError
from syllo_eval.infrastructure.unit_of_work import UnitOfWork
from syllo_eval.model import (
  Agent,
  Dataset,
  EvaluationRun,
  EvaluationRunSample,
  EvaluationSampleStatus,
  EvaluationStatus,
  MetricComputation,
  MetricComputationStatus,
)

State = Literal['scored', 'agent_failed', 'sample_failed', 'scoring_failed', 'skipped', 'unprocessed']
Outcome = Literal['win', 'loss', 'tie', 'excluded']
MetricDefinition = EvaluationMetric | type[EvaluationMetric]

_REPORT_VERSION = '1.0'
_PER_METRIC_SETTINGS = ('prompt_versions', 'rubric_additions')
_MISSING = object()
_FAILURE_OUTCOMES: dict[tuple[State, State], Outcome] = {
  ('scored', 'agent_failed'): 'loss',
  ('agent_failed', 'scored'): 'win',
  ('agent_failed', 'agent_failed'): 'tie',
}


class ComparisonNotAllowedError(ValueError):
  pass


class RunComparisonRun(BaseModel):
  id: UUID
  status: EvaluationStatus
  agent_name: str
  agent_version_tag: str


class RunComparisonDataset(BaseModel):
  id: UUID
  name: str


class RunComparisonQuestionCounts(BaseModel):
  paired: int
  reference_only: int
  candidate_only: int


class RunComparisonMetric(BaseModel):
  name: str
  higher_is_better: bool
  decided: int
  wins: int
  losses: int
  ties: int
  regression_rate: float | None
  net_improvement: float | None
  mean_difference: float | None
  states: dict[str, dict[str, int]]


class RunComparisonSample(BaseModel):
  evaluation_run_sample_id: UUID | None = None
  trace_id: str | None = None
  status: EvaluationSampleStatus | None = None


class RunComparisonQuestionMetric(BaseModel):
  reference: float | None
  candidate: float | None
  reference_state: State
  candidate_state: State
  outcome: Outcome


class RunComparisonQuestion(BaseModel):
  sample_id: UUID
  reference: RunComparisonSample
  candidate: RunComparisonSample
  metrics: dict[str, RunComparisonQuestionMetric]


class RunComparison(BaseModel):
  report_version: str
  generated_at: datetime
  reference: RunComparisonRun
  candidate: RunComparisonRun
  dataset: RunComparisonDataset
  questions: RunComparisonQuestionCounts
  metrics: list[RunComparisonMetric]
  metrics_not_compared: dict[str, str]
  per_question: list[RunComparisonQuestion]


@dataclass(frozen=True)
class RunData:
  run: EvaluationRun
  agent: Agent
  dataset: Dataset
  planned_sample_ids: list[UUID]
  metrics: list[str]
  samples: list[EvaluationRunSample]
  computations: list[MetricComputation]


async def load_run_data(db_manager: DatabaseManager, run_id: UUID) -> RunData:
  async with UnitOfWork(db_manager) as uow:
    run = await uow.evaluation_runs.get_by_id(run_id)
    if run is None:
      raise NotFoundError('evaluation_run', run_id)
    if run.status == EvaluationStatus.RUNNING:
      raise EvaluationReportNotAvailableError('Evaluation run is still running.')
    return RunData(
      run=run,
      agent=await uow.agents.get_by_id_or_raise(run.agent_id),
      dataset=await uow.datasets.get_by_id_or_raise(run.dataset_id),
      planned_sample_ids=await uow.evaluation_run_plan_samples.list_sample_ids(run.id),
      metrics=await uow.evaluation_run_metrics.list_metrics(run.id),
      samples=await uow.evaluation_run_samples.list_by_evaluation_run(run.id),
      computations=await uow.metric_computations.list_by_evaluation_run(run.id),
    )


async def build_run_comparison(
  db_manager: DatabaseManager,
  reference_run_id: UUID,
  candidate_run_id: UUID,
  metrics_by_name: Mapping[str, MetricDefinition],
  metrics: Sequence[str] | None = None,
) -> RunComparison:
  reference, candidate = await asyncio.gather(
    load_run_data(db_manager, reference_run_id), load_run_data(db_manager, candidate_run_id)
  )
  return compare_runs(reference, candidate, metrics_by_name, metrics)


def compare_runs(
  reference: RunData,
  candidate: RunData,
  metrics_by_name: Mapping[str, MetricDefinition],
  metrics: Sequence[str] | None = None,
) -> RunComparison:
  if reference.run.dataset_id != candidate.run.dataset_id:
    raise ComparisonNotAllowedError('The runs evaluate different datasets.')
  for data in (reference, candidate):
    if (data.run.config or {}).get('plan_snapshot_version') is None:
      raise ComparisonNotAllowedError(
        f'Run {data.run.id} has no saved plan: re-score it with a repeat that names its metrics.'
      )

  selected = [name for name in reference.metrics if name in candidate.metrics]
  if metrics is not None:
    outside = [name for name in metrics if name not in selected]
    if outside:
      raise ComparisonNotAllowedError(f'Metrics not selected in both runs: {", ".join(outside)}')
    selected = list(dict.fromkeys(metrics))
  not_compared = {
    **{name: 'only_in_reference' for name in reference.metrics if name not in candidate.metrics},
    **{name: 'only_in_candidate' for name in candidate.metrics if name not in reference.metrics},
    **{name: 'unknown_metric' for name in selected if name not in metrics_by_name},
    **{
      name: 'unrecorded_settings'
      for name in selected
      if isinstance(metrics_by_name.get(name), EvaluationMetric) and _run_settings(metrics_by_name[name])
    },
  }
  compared = [name for name in selected if name not in not_compared]

  reference_samples = {sample.sample_id: sample for sample in reference.samples}
  candidate_samples = {sample.sample_id: sample for sample in candidate.samples}
  reference_planned, candidate_planned = set(reference.planned_sample_ids), set(candidate.planned_sample_ids)
  paired = [sample_id for sample_id in reference.planned_sample_ids if sample_id in candidate_planned]

  reference_config, candidate_config = reference.run.config, candidate.run.config
  mismatches = [
    f'{key}[{name}]'
    for name in compared
    for key in _PER_METRIC_SETTINGS
    if _differs(reference_config, candidate_config, key, name)
  ]
  run_settings = dict.fromkeys(key for name in compared for key in _run_settings(metrics_by_name[name]))
  mismatches.extend(
    key
    for key in run_settings
    if _differs(reference_config, candidate_config, key, nullable=key == 'orbitals_ai_service_description')
  )
  if (reference_config or {}).get('pii_masking') != (candidate_config or {}).get('pii_masking'):
    mismatches.append('pii_masking')
  if _differs(reference_config, candidate_config, 'sample_trace_timeout_seconds') and any(
    _agent_failed(reference_samples.get(sample_id)) or _agent_failed(candidate_samples.get(sample_id))
    for sample_id in paired
  ):
    mismatches.append('sample_trace_timeout_seconds')
  if mismatches:
    raise ComparisonNotAllowedError(f'The runs were not scored the same way: {", ".join(mismatches)}')

  computations: defaultdict[tuple[UUID, str], list[MetricComputation]] = defaultdict(list)
  for computation in (*reference.computations, *candidate.computations):
    computations[(computation.evaluation_run_sample_id, computation.metric)].append(computation)

  questions = [
    _compare_question(
      sample_id,
      reference_samples.get(sample_id),
      candidate_samples.get(sample_id),
      compared,
      metrics_by_name,
      computations,
    )
    for sample_id in paired
  ]
  return RunComparison(
    report_version=_REPORT_VERSION,
    generated_at=datetime.now(timezone.utc),
    reference=_run(reference),
    candidate=_run(candidate),
    dataset=RunComparisonDataset(id=reference.dataset.id, name=reference.dataset.name),
    questions=RunComparisonQuestionCounts(
      paired=len(paired),
      reference_only=len(reference_planned - candidate_planned),
      candidate_only=len(candidate_planned - reference_planned),
    ),
    metrics=[
      _summarize(name, metrics_by_name[name].higher_is_better, [question.metrics[name] for question in questions])
      for name in compared
    ],
    metrics_not_compared=not_compared,
    per_question=questions,
  )


def _compare_question(
  sample_id: UUID,
  reference: EvaluationRunSample | None,
  candidate: EvaluationRunSample | None,
  compared: Sequence[str],
  metrics_by_name: Mapping[str, MetricDefinition],
  computations: Mapping[tuple[UUID, str], list[MetricComputation]],
) -> RunComparisonQuestion:
  results = {}
  for name in compared:
    reference_state, reference_value = _state(reference, name, computations)
    candidate_state, candidate_value = _state(candidate, name, computations)
    if reference_value is not None and candidate_value is not None:
      better = (candidate_value > reference_value) == metrics_by_name[name].higher_is_better
      outcome: Outcome = 'tie' if candidate_value == reference_value else 'win' if better else 'loss'
    else:
      outcome = _FAILURE_OUTCOMES.get((reference_state, candidate_state), 'excluded')
    results[name] = RunComparisonQuestionMetric(
      reference=reference_value,
      candidate=candidate_value,
      reference_state=reference_state,
      candidate_state=candidate_state,
      outcome=outcome,
    )
  return RunComparisonQuestion(
    sample_id=sample_id, reference=_sample(reference), candidate=_sample(candidate), metrics=results
  )


def _state(
  sample: EvaluationRunSample | None, metric: str, computations: Mapping[tuple[UUID, str], list[MetricComputation]]
) -> tuple[State, float | None]:
  if sample is None or sample.status == EvaluationSampleStatus.RUNNING:
    return 'unprocessed', None
  if sample.status == EvaluationSampleStatus.FAILED:
    return ('agent_failed' if _agent_failed(sample) else 'sample_failed'), None
  metric_computations = computations.get((sample.id, metric), [])
  scores = [
    computation.score
    for computation in metric_computations
    if computation.status == MetricComputationStatus.COMPLETED and computation.score is not None
  ]
  if any(computation.status == MetricComputationStatus.FAILED for computation in metric_computations) or not all(
    map(math.isfinite, scores)
  ):
    return 'scoring_failed', None
  return ('scored', statistics.mean(scores)) if scores else ('skipped', None)


def _agent_failed(sample: EvaluationRunSample | None) -> bool:
  return (
    sample is not None
    and sample.status == EvaluationSampleStatus.FAILED
    and (sample.metadata or {}).get('failure_phase') == 'agent_call'
  )


def _summarize(
  name: str, higher_is_better: bool, results: Sequence[RunComparisonQuestionMetric]
) -> RunComparisonMetric:
  outcomes = Counter(result.outcome for result in results)
  wins, losses, ties = outcomes['win'], outcomes['loss'], outcomes['tie']
  decided = wins + losses + ties
  differences = [
    result.candidate - result.reference
    for result in results
    if result.candidate is not None and result.reference is not None
  ]
  return RunComparisonMetric(
    name=name,
    higher_is_better=higher_is_better,
    decided=decided,
    wins=wins,
    losses=losses,
    ties=ties,
    regression_rate=losses / decided if decided else None,
    net_improvement=(wins - losses) / decided if decided else None,
    mean_difference=statistics.mean(differences) if differences else None,
    states={
      'reference': dict(Counter(result.reference_state for result in results)),
      'candidate': dict(Counter(result.candidate_state for result in results)),
    },
  )


def _run_settings(metric: MetricDefinition) -> tuple[str, ...]:
  return (
    *(('llm_judge_provider', 'llm_judge_models') if metric.requires_judge_client else ()),
    *(
      ('orbitals_claim_extractor_model', 'orbitals_ai_service_description')
      if metric.requires_claim_extractor_client
      else ()
    ),
    *(('retrieval_span_types',) if metric.accepts_target_span_types else ()),
    *(('latency_sla_seconds',) if metric.requires_latency_sla else ()),
  )


def _setting(config: Mapping[str, Any] | None, key: str, metric: str | None) -> Any:
  if config is None or key not in config:
    return _MISSING
  value = config[key]
  if metric is None:
    return value
  return value.get(metric) if isinstance(value, Mapping) else _MISSING


def _differs(
  reference: Mapping[str, Any] | None,
  candidate: Mapping[str, Any] | None,
  key: str,
  metric: str | None = None,
  *,
  nullable: bool = True,
) -> bool:
  values = _setting(reference, key, metric), _setting(candidate, key, metric)
  return values[0] != values[1] or any(value is _MISSING or (value is None and not nullable) for value in values)


def _run(data: RunData) -> RunComparisonRun:
  return RunComparisonRun(
    id=data.run.id, status=data.run.status, agent_name=data.agent.name, agent_version_tag=data.agent.version_tag
  )


def _sample(sample: EvaluationRunSample | None) -> RunComparisonSample:
  if sample is None:
    return RunComparisonSample()
  return RunComparisonSample(evaluation_run_sample_id=sample.id, trace_id=sample.trace_id, status=sample.status)
