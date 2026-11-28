"""Metric planning for metric execution."""

import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from syllo_eval.evaluation.metric_registry import MetricRegistry
from syllo_eval.evaluation.metrics.contracts import EvaluationMetric
from syllo_eval.infrastructure.database import DatabaseManager
from syllo_eval.infrastructure.unit_of_work import UnitOfWork
from syllo_eval.model import GroundTruth, MetricTargetingMode, Span
from syllo_eval.pii_masking import PiiMasker

logger = logging.getLogger(__name__)

_TOO_FEW_TRACES_REASON = 'Fewer than two runs have a stored trace for this sample.'


@dataclass(frozen=True, slots=True)
class MetricTarget(ABC):
  """Span target selected for a metric computation."""

  target_span_type: str

  @property
  @abstractmethod
  def targeting_mode(self) -> MetricTargetingMode:
    raise NotImplementedError

  @property
  @abstractmethod
  def span_ids(self) -> list[str]:
    raise NotImplementedError

  @property
  @abstractmethod
  def log_target(self) -> str:
    raise NotImplementedError

  @property
  @abstractmethod
  def compute_input(self) -> Any:
    raise NotImplementedError


@dataclass(frozen=True, slots=True)
class SpanTarget(MetricTarget):
  """One span selected for a single-span metric."""

  span: Span

  @property
  def targeting_mode(self) -> MetricTargetingMode:
    return MetricTargetingMode.SINGLE

  @property
  def span_ids(self) -> list[str]:
    return [self.span.external_id]

  @property
  def log_target(self) -> str:
    return f'span_id={self.span.external_id}'

  @property
  def compute_input(self) -> Span:
    return self.span


@dataclass(frozen=True, slots=True)
class SpanGroupTarget(MetricTarget):
  """Ordered span group selected for a group metric."""

  spans: tuple[Span, ...]

  @property
  def targeting_mode(self) -> MetricTargetingMode:
    return MetricTargetingMode.GROUP

  @property
  def span_ids(self) -> list[str]:
    return [span.external_id for span in self.spans]

  @property
  def log_target(self) -> str:
    return f'span_ids={",".join(self.span_ids)}'

  @property
  def compute_input(self) -> tuple[Span, ...]:
    return self.spans


@dataclass(frozen=True, slots=True)
class MissingTarget(MetricTarget):
  """A metric target without spans: its configured span type is absent, or a comparison has fewer than two traces."""

  target_mode: MetricTargetingMode

  @property
  def targeting_mode(self) -> MetricTargetingMode:
    return self.target_mode

  @property
  def span_ids(self) -> list[str]:
    return []

  @property
  def log_target(self) -> str:
    return f'span_type={self.target_span_type}'

  @property
  def compute_input(self) -> None:
    return None


@dataclass(frozen=True, slots=True)
class MetricPlanItem:
  """Metric paired with its target and any pre-compute skip reason."""

  metric: EvaluationMetric
  target: MetricTarget
  ground_truths: Mapping[str, GroundTruth]
  skip_reason: str | None = None

  @property
  def metric_name(self) -> str:
    return self.metric.name

  @property
  def target_span_type(self) -> str:
    return self.target.target_span_type

  @property
  def targeting_mode(self) -> MetricTargetingMode:
    return self.target.targeting_mode

  @property
  def span_ids(self) -> list[str]:
    return self.target.span_ids

  @property
  def log_target(self) -> str:
    return self.target.log_target


class MetricPlanner:
  """Builds metric plan items for all applicable spans and span groups in a trace, or in the traces it compares."""

  def __init__(self, metric_registry: MetricRegistry, db_manager: DatabaseManager, pii_masker: PiiMasker | None = None):
    self.metric_registry = metric_registry
    self.db_manager = db_manager
    self.pii_masker = pii_masker

  async def iter_plan_items(self, trace_id: str, sample_id: UUID) -> AsyncIterator[MetricPlanItem]:
    """
    Yield metric plan items for all applicable span/metric pairs in a trace.

    Each item carries the sample's ground truths for the keys its metric declares; the metric's
    ``ground_truth_skip_reason`` decides whether they are enough, and insufficient ones are skipped and logged.
    With a masker, metrics receive masked spans and ground truths, even ones stored before masking was turned on.
    """
    async with UnitOfWork(self.db_manager) as uow:
      spans = await uow.spans.list_by_trace(trace_id)
      ground_truths = await uow.ground_truths.list_by_sample(sample_id)
      if self.pii_masker is not None:
        spans = [self.pii_masker.mask_model(span) for span in spans]
        ground_truths = [self.pii_masker.mask_ground_truth(ground_truth) for ground_truth in ground_truths]

    for item in self._plan_items(spans, ground_truths, sample_id):
      yield item

  async def iter_comparison_plan_items(
    self, trace_ids: Sequence[str], sample_id: UUID
  ) -> AsyncIterator[MetricPlanItem]:
    """
    Yield metric plan items that compare the traces that several runs stored for one sample.

    A target groups the matching spans of every trace, so the registered metrics must be ones that compare runs, such
    as answer consistency. With fewer than two traces there is nothing to compare, and every item is skipped.
    """
    if len(trace_ids) < 2:
      for metric in self.metric_registry.list_registered():
        for span_type in metric.target_span_types:
          yield MetricPlanItem(
            metric=metric,
            target=MissingTarget(target_span_type=span_type, target_mode=metric.targeting_mode),
            ground_truths={},
            skip_reason=_TOO_FEW_TRACES_REASON,
          )
      return

    async with UnitOfWork(self.db_manager) as uow:
      spans = [span for trace_id in trace_ids for span in await uow.spans.list_by_trace(trace_id)]
      ground_truths = await uow.ground_truths.list_by_sample(sample_id)

    for item in self._plan_items(spans, ground_truths, sample_id):
      yield item

  def _plan_items(
    self, spans: Sequence[Span], ground_truths: Sequence[GroundTruth], sample_id: UUID
  ) -> Iterator[MetricPlanItem]:
    ground_truth_by_key = {gt.key: gt for gt in ground_truths}
    warned_metrics: set[str] = set()
    spans_by_span_type: dict[str, list[Span]] = defaultdict(list)

    for span in spans:
      spans_by_span_type[span.span_type].append(span)

    for metric in self.metric_registry.list_registered():
      normalized_metric_name = self._normalize_metric_name(metric.name)
      metric_ground_truths = {
        key: ground_truth_by_key[key] for key in metric.ground_truth_keys if key in ground_truth_by_key
      }
      ground_truth_skip_reason = metric.ground_truth_skip_reason(metric_ground_truths)

      for span_type in metric.target_span_types:
        grouped_spans = [span for span in spans_by_span_type.get(span_type, []) if metric.matches_span(span)]
        targets: tuple[MetricTarget, ...]
        skip_reason = None
        if not grouped_spans:
          targets = (
            MissingTarget(
              target_span_type=span_type,
              target_mode=metric.targeting_mode,
            ),
          )
          skip_reason = f'No spans found for target span type "{span_type}".'
        else:
          targets = self._build_targets(metric, span_type, grouped_spans)
          skip_reason = ground_truth_skip_reason
          if skip_reason is not None and normalized_metric_name not in warned_metrics:
            logger.warning('Skipping metric=%s for sample_id=%s: %s', metric.name, sample_id, skip_reason)
            warned_metrics.add(normalized_metric_name)

        for target in targets:
          yield MetricPlanItem(
            metric=metric,
            target=target,
            ground_truths=metric_ground_truths,
            skip_reason=skip_reason or self._input_skip_reason(metric, target),
          )

  @staticmethod
  def _build_targets(metric: EvaluationMetric, span_type: str, grouped_spans: list[Span]) -> tuple[MetricTarget, ...]:
    ordered_spans = sorted(grouped_spans, key=lambda span: (span.start_time, span.external_id))
    if metric.targeting_mode == MetricTargetingMode.SINGLE:
      return tuple(SpanTarget(target_span_type=span_type, span=span) for span in ordered_spans)

    if metric.targeting_mode == MetricTargetingMode.GROUP:
      groups = metric.group_spans(ordered_spans)
      return tuple(SpanGroupTarget(target_span_type=span_type, spans=tuple(group)) for group in groups if group)

    raise ValueError(f'Unsupported targeting mode for metric={metric.name}: {metric.targeting_mode!r}')

  @staticmethod
  def _input_skip_reason(metric: EvaluationMetric, target: MetricTarget) -> str | None:
    if isinstance(target, MissingTarget):
      return None
    spans = (target.span,) if isinstance(target, SpanTarget) else target.compute_input
    return next((reason for span in spans if (reason := metric.input_skip_reason(span))), None)

  @staticmethod
  def _normalize_metric_name(metric_name: str) -> str:
    return metric_name.strip().lower()
