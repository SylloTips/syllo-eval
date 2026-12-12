"""Fetch, normalize, validate, and transactionally persist agent traces."""

from typing import Any, Protocol

from syllo_eval.evaluation.trace_adapter import PhoenixTraceAdapter, TraceAdapter, TraceProcessingResult
from syllo_eval.infrastructure.database import DatabaseManager
from syllo_eval.infrastructure.unit_of_work import TransactionalUnitOfWork
from syllo_eval.model import SpanType
from syllo_eval.pii_masking import PiiMasker


class TraceSourceClient(Protocol):
  async def get_trace_id_by_request_id(self, request_id: str) -> str | None: ...

  async def get_trace_json(self, trace_id: str) -> list[dict[str, Any]]: ...


class TraceIntegration(Protocol):
  """Caller-owned integration returning a validated trace persisted in the evaluation database."""

  async def process_trace(self, request_id: str) -> TraceProcessingResult: ...


class TraceProcessor:
  def __init__(
    self,
    trace_client: TraceSourceClient,
    db_manager: DatabaseManager,
    adapter: TraceAdapter | None = None,
    pii_masker: PiiMasker | None = None,
  ):
    self.trace_client = trace_client
    self.db_manager = db_manager
    self.adapter = adapter if adapter is not None else PhoenixTraceAdapter()
    self.pii_masker = pii_masker

  async def process_trace(self, request_id: str) -> TraceProcessingResult:
    trace_id = await self.trace_client.get_trace_id_by_request_id(request_id)
    if trace_id is None:
      raise ValueError(f'No trace found for request_id={request_id}')
    records = await self.trace_client.get_trace_json(trace_id)
    result = normalize_trace(self.adapter, trace_id, records, self.pii_masker)
    async with TransactionalUnitOfWork(self.db_manager) as uow:
      return await persist_trace(uow, result)


def normalize_trace(
  adapter: TraceAdapter, trace_id: str, records: list[dict[str, Any]], pii_masker: PiiMasker | None = None
) -> TraceProcessingResult:
  """Normalize and validate a trace; with a masker, mask its free text after validation, so identifiers stay intact."""
  normalized = adapter.normalize(trace_id, records)
  # Validate even when an injected adapter used model_construct or mutated its result.
  result = TraceProcessingResult.model_validate(_storable(normalized.model_dump()))
  if pii_masker is None:
    return result
  return mask_trace(result, pii_masker)


def mask_trace(result: TraceProcessingResult, pii_masker: PiiMasker) -> TraceProcessingResult:
  return result.model_copy(update={'spans': [pii_masker.mask_model(span) for span in result.spans]})


def _storable(value: Any) -> Any:
  if isinstance(value, str):
    return value.replace('\x00', '').encode('utf-8', 'replace').decode('utf-8')
  if isinstance(value, dict):
    storable = {_storable(key): _storable(item) for key, item in value.items()}
    if len(storable) != len(value):
      raise ValueError('Keys collide once NUL characters and lone surrogates are made storable')
    return storable
  if isinstance(value, (list, tuple)):
    return [_storable(item) for item in value]
  return value


async def persist_trace(uow: TransactionalUnitOfWork, result: TraceProcessingResult) -> TraceProcessingResult:
  existing = await uow.traces.get_by_id(result.trace.external_id)
  if existing is not None:
    stored = TraceProcessingResult(trace=existing, spans=await uow.spans.list_by_trace(existing.external_id))
    if stored != result:
      raise ValueError('Trace already exists with different normalized content; use a new trace identity')
    return stored
  await uow.traces.create(result.trace)
  for span_type in sorted({span.span_type for span in result.spans}):
    await uow.span_types.upsert_from_registry(SpanType(name=span_type))
  await uow.spans.bulk_create(result.spans)
  return result
