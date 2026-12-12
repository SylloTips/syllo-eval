import argparse
import asyncio
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from pydantic import JsonValue, TypeAdapter, ValidationError

from syllo_eval.service import (
  AgentCallerSelectionError,
  EvaluationService,
  MetricSelectionError,
  ServiceFactory,
  build_db_manager,
  load_service_factory,
  resolve_selected_metric_names_csv,
)
from syllo_eval.datasets import (
  DatasetAlreadyExistsError,
  DatasetImportSummary,
  DatasetJsonPayload,
  DatasetListPage,
  DatasetService,
  load_dataset_json,
)
from syllo_eval.evaluation.evaluation_report import EvaluationReportNotAvailableError
from syllo_eval.evaluation.run_comparison import ComparisonNotAllowedError, RunComparison
from syllo_eval.evaluation.trace_import import load_trace_file
from syllo_eval.infrastructure.exceptions import NotFoundError
from syllo_eval.logging_utils import LoggingSettings, configure_logging
from syllo_eval.model import EvaluationRun, EvaluationStatus
from syllo_eval.pii_masking import PiiMasker
from syllo_eval.settings import Settings, load_settings_env

logger = logging.getLogger(__name__)

EXIT_RUN_FAILED = 4
EXIT_UNEXPECTED_STATUS = 5
EXIT_COMPARISON_FAILED = 6
_COMPARISON_ERRORS = (ComparisonNotAllowedError, NotFoundError, EvaluationReportNotAvailableError)


def _exit_code_for_status(status: EvaluationStatus) -> int:
  """Map a terminal run status to a process exit code.

  COMPLETED and PARTIALLY_COMPLETED both succeed (0); a partial run only warns.
  """
  if status in (EvaluationStatus.COMPLETED, EvaluationStatus.PARTIALLY_COMPLETED):
    if status is EvaluationStatus.PARTIALLY_COMPLETED:
      logger.warning('Evaluation completed partially; some samples failed. See the report for details.')
    return 0
  if status is EvaluationStatus.FAILED:
    return EXIT_RUN_FAILED
  logger.warning('Evaluation finished with unexpected status %s', status.value)
  return EXIT_UNEXPECTED_STATUS


def _parse_uuid(value: str) -> UUID:
  try:
    return UUID(value)
  except ValueError as err:
    raise argparse.ArgumentTypeError(f'Invalid UUID value: {value}') from err


def _parse_non_empty(value: str) -> str:
  stripped = value.strip()
  if not stripped:
    raise argparse.ArgumentTypeError('Value cannot be empty')
  return stripped


def _parse_existing_file(value: str) -> Path:
  path = Path(value).expanduser().resolve()
  if not path.is_file():
    raise argparse.ArgumentTypeError(f'File not found: {value}')
  return path


def _parse_rubric_additions(value: str) -> dict[str, str]:
  try:
    return TypeAdapter(dict[str, str]).validate_json(_parse_existing_file(value).read_bytes())
  except ValidationError as err:
    raise argparse.ArgumentTypeError(f'Invalid rubric additions file {value}: {err}') from err


def _add_rubric_additions_argument(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    '--rubric-additions',
    type=_parse_rubric_additions,
    help='JSON file mapping LLM-judge metric names to extra requirements that make grading stricter.',
  )


def _parse_metadata(value: str) -> dict[str, JsonValue]:
  try:
    return TypeAdapter(dict[str, JsonValue]).validate_json(value)
  except ValidationError as err:
    raise argparse.ArgumentTypeError(f'Invalid metadata {value}: {err}') from err


def _add_metadata_argument(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    '--metadata', type=_parse_metadata, help='JSON object recorded on the run, e.g. \'{"arm": "main"}\'.'
  )


def _add_mask_pii_argument(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    '--mask-pii',
    action='store_true',
    help='Mask personal data, such as emails, phone numbers and IBANs, before storing it or sending it to a model. '
    'Same as PII_MASKING_ENABLED=true; without the flag, the configured setting applies.',
  )


def _settings(mask_pii: bool) -> Settings:
  """Settings from the environment; `--mask-pii` turns masking on and never turns it off."""
  settings = Settings()
  if not mask_pii:
    return settings
  return settings.model_copy(update={'pii_masking': settings.pii_masking.model_copy(update={'enabled': True})})


def _add_compare_to_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    '--compare-to',
    type=_parse_uuid,
    default=None,
    help='Reference run UUID: after the run finishes, compare it with this run. Needs --comparison-path.',
  )
  parser.add_argument(
    '--comparison-path', type=Path, default=None, help='Write the JSON comparison to this path. Needs --compare-to.'
  )


def _check_comparison_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
  if (args.compare_to is None) != (args.comparison_path is None):
    parser.error('--compare-to and --comparison-path go together')
  if args.comparison_path and args.report_path and args.comparison_path.resolve() == Path(args.report_path).resolve():
    parser.error('--comparison-path must differ from --report-path')


def build_main_parser(prog: str = 'syllo-eval') -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(prog=prog, description='Evaluate agents from the traces they leave.')
  parser.add_argument(
    '--service-factory',
    type=_parse_non_empty,
    default=None,
    help='module:attr of a callable that builds the EvaluationService from Settings. '
    'Overrides the factory set in code and SYLLO_EVAL_SERVICE_FACTORY.',
  )
  parser.add_argument(
    'command',
    choices=['run', 'import', 'repeat', 'consistency', 'report', 'compare', 'dataset'],
    help='Command to run; see <command> --help.',
  )
  parser.add_argument('args', nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
  return parser


def build_parser(prog: str = 'syllo-eval') -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog=f'{prog} run',
    description='Run an evaluation for one agent/dataset by calling the agent for each sample.',
  )
  parser.add_argument(
    '--agent-name',
    required=True,
    type=_parse_non_empty,
    help='Agent name to evaluate.',
  )
  parser.add_argument(
    '--agent-version-tag',
    required=True,
    type=_parse_non_empty,
    help='Agent version tag to evaluate.',
  )
  parser.add_argument(
    '--dataset-id',
    required=True,
    type=_parse_uuid,
    help='Dataset UUID to evaluate.',
  )
  parser.add_argument(
    '--sample-trace-timeout-seconds',
    type=float,
    default=None,
    help='Optional timeout in seconds for trace ingestion per sample.',
  )
  parser.add_argument(
    '--sample-compute-timeout-seconds',
    type=float,
    default=None,
    help='Optional timeout in seconds for metric computation per sample.',
  )
  parser.add_argument(
    '--max-concurrent-tasks',
    type=int,
    default=None,
    help='Maximum number of concurrent metric computations per sample.',
  )
  parser.add_argument(
    '--log-level',
    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
    default=None,
    help='Logging level.',
  )
  parser.add_argument(
    '--metrics',
    help=(
      'Optional comma-separated list of metric names to run. '
      'Defaults to all metrics available in the current environment, except claim citation coverage, which runs '
      'only when named.'
    ),
  )
  parser.add_argument(
    '--report-path',
    type=str,
    default=None,
    help='If set, write the JSON evaluation report to this path after the run finishes.',
  )
  _add_compare_to_arguments(parser)
  _add_rubric_additions_argument(parser)
  _add_metadata_argument(parser)
  _add_mask_pii_argument(parser)
  return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  return build_parser().parse_args(argv)


async def _run(
  service: EvaluationService,
  agent_name: str,
  agent_version_tag: str,
  dataset_id: UUID,
  max_concurrent_tasks: int | None,
  sample_trace_timeout: float | None,
  sample_compute_timeout: float | None,
  selected_metric_names: Sequence[str] | None,
  report_path: Path | None,
  rubric_additions: dict[str, str] | None,
  metadata: dict[str, JsonValue] | None = None,
  compare_to: UUID | None = None,
  comparison_path: Path | None = None,
) -> tuple[EvaluationRun, bool]:
  try:
    await service.initialize()
    run = await service.run_evaluation(
      agent_name=agent_name,
      agent_version_tag=agent_version_tag,
      dataset_id=dataset_id,
      max_concurrent_tasks=max_concurrent_tasks,
      sample_trace_timeout=sample_trace_timeout,
      sample_compute_timeout=sample_compute_timeout,
      selected_metric_names=selected_metric_names,
      rubric_additions=rubric_additions,
      metadata=metadata,
    )
    await _write_report(service, run.id, report_path)
    return run, await _write_comparison(service, compare_to, run.id, comparison_path)
  finally:
    await service.close()


async def _write_comparison(
  service: EvaluationService, reference_run_id: UUID | None, candidate_run_id: UUID, path: Path | None
) -> bool:
  if reference_run_id is None or path is None:
    return True
  try:
    _save_comparison(
      await service.compare_evaluations(reference_run_id=reference_run_id, candidate_run_id=candidate_run_id), path
    )
    return True
  except _COMPARISON_ERRORS as err:
    logger.error('Comparison with run %s failed: %s', reference_run_id, err)
  except Exception:
    logger.exception('Comparison with run %s failed', reference_run_id)
  return False


def _save_comparison(comparison: RunComparison, path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(comparison.model_dump_json(indent=2))
  logger.info('Run comparison written to %s', path)


async def _write_report(service: EvaluationService, run_id: UUID, report_path: Path | None) -> None:
  if report_path is None:
    return
  report = await service.get_evaluation_report(run_id)
  report_path.parent.mkdir(parents=True, exist_ok=True)
  report_path.write_text(report.model_dump_json(indent=2))
  logger.info('Evaluation report written to %s', report_path)


async def _import(service: EvaluationService, args: argparse.Namespace) -> tuple[EvaluationRun, bool]:
  try:
    await service.initialize()
    started = await service.import_evaluation(
      agent_name=args.agent_name,
      agent_version_tag=args.agent_version_tag,
      dataset_id=args.dataset_id,
      traces=[load_trace_file(path) for path in args.trace_paths],
      trace_adapter_name=args.trace_adapter,
      max_concurrent_tasks=args.max_concurrent_tasks,
      sample_compute_timeout=args.sample_compute_timeout_seconds,
      selected_metric_names=None if args.metrics is None else args.metrics.split(','),
      rubric_additions=args.rubric_additions,
      metadata=args.metadata,
    )
    run = await started.execute()
    await _write_report(service, run.id, args.report_path)
    return run, await _write_comparison(service, args.compare_to, run.id, args.comparison_path)
  finally:
    await service.close()


async def _repeat(
  service: EvaluationService,
  source_run_id: UUID,
  max_concurrent_tasks: int | None,
  sample_compute_timeout: float | None,
  selected_metric_names: Sequence[str] | None,
  rubric_additions: dict[str, str] | None,
  report_path: Path | None,
  sample_ids: Sequence[UUID] | None = None,
  metadata: dict[str, JsonValue] | None = None,
) -> EvaluationRun:
  try:
    await service.initialize()
    started = await service.repeat_evaluation(
      source_run_id=source_run_id,
      metrics=selected_metric_names,
      rubric_additions=rubric_additions,
      sample_ids=sample_ids,
      metadata=metadata,
      max_concurrent_tasks=max_concurrent_tasks,
      sample_compute_timeout=sample_compute_timeout,
    )
    run = await started.execute()
    await _write_report(service, run.id, report_path)
    return run
  finally:
    await service.close()


async def _consistency(service: EvaluationService, args: argparse.Namespace) -> EvaluationRun:
  try:
    await service.initialize()
    started = await service.evaluate_consistency(
      run_ids=args.run_ids,
      max_concurrent_tasks=args.max_concurrent_tasks,
      sample_compute_timeout=args.sample_compute_timeout_seconds,
      rubric_additions=args.rubric_additions,
      metadata=args.metadata,
    )
    run = await started.execute()
    await _write_report(service, run.id, args.report_path)
    return run
  finally:
    await service.close()


async def _report(service: EvaluationService, run_id: UUID, report_path: Path | None) -> None:
  try:
    await service.initialize()
    if report_path is None:
      print((await service.get_evaluation_report(run_id)).model_dump_json(indent=2))
    else:
      await _write_report(service, run_id, report_path)
  finally:
    await service.close()


async def _compare(service: EvaluationService, args: argparse.Namespace) -> None:
  try:
    await service.initialize()
    comparison = await service.compare_evaluations(
      reference_run_id=args.reference,
      candidate_run_id=args.candidate,
      metrics=None if args.metrics is None else [metric.strip() for metric in args.metrics.split(',')],
    )
    if args.report_path is None:
      print(comparison.model_dump_json(indent=2))
    else:
      _save_comparison(comparison, args.report_path)
  finally:
    await service.close()


async def _import_dataset(service: DatasetService, *, name: str, payload: DatasetJsonPayload) -> DatasetImportSummary:
  try:
    await service.initialize()
    return await service.import_dataset(name=name, payload=payload)
  finally:
    await service.close()


async def _list_datasets(service: DatasetService, *, limit: int, offset: int) -> DatasetListPage:
  try:
    await service.initialize()
    return await service.list_datasets(limit=limit, offset=offset)
  finally:
    await service.close()


def build_dataset_parser(prog: str = 'syllo-eval') -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(prog=f'{prog} dataset', description='Manage evaluation datasets.')
  subparsers = parser.add_subparsers(dest='command', required=True)

  import_parser = subparsers.add_parser('import', help='Import a dataset JSON file as a new dataset.')
  import_parser.add_argument('dataset_path', type=_parse_existing_file, help='Path to the dataset JSON file.')
  import_parser.add_argument(
    '--name',
    type=_parse_non_empty,
    default=None,
    help='Optional dataset name. Defaults to the JSON filename stem.',
  )
  import_parser.add_argument(
    '--log-level',
    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
    default=None,
    help='Logging level.',
  )
  _add_mask_pii_argument(import_parser)

  list_parser = subparsers.add_parser('list', help='List registered datasets.')
  list_parser.add_argument('--limit', type=int, default=50, help='Maximum number of datasets to return.')
  list_parser.add_argument('--offset', type=int, default=0, help='Number of datasets to skip.')
  list_parser.add_argument(
    '--log-level',
    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
    default=None,
    help='Logging level.',
  )
  return parser


def build_repeat_parser(prog: str = 'syllo-eval') -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog=f'{prog} repeat',
    description='Repeat an evaluation by recomputing metrics over stored traces.',
  )
  parser.add_argument('source_run_id', type=_parse_uuid, help='Source evaluation run UUID.')
  parser.add_argument(
    '--metrics',
    help='Optional comma-separated metrics to recompute (any current-runtime metric). '
    'Defaults to the source run metric snapshot.',
  )
  parser.add_argument(
    '--sample-id',
    dest='sample_ids',
    action='append',
    type=_parse_uuid,
    default=None,
    help='Recompute only this sample (repeatable). Each must have a stored trace in the source run. '
    'Defaults to every traced sample.',
  )
  parser.add_argument(
    '--sample-compute-timeout-seconds',
    type=float,
    default=None,
    help='Optional timeout in seconds for metric recomputation per sample.',
  )
  parser.add_argument(
    '--max-concurrent-tasks',
    type=int,
    default=None,
    help='Maximum number of concurrent metric computations per sample.',
  )
  parser.add_argument('--report-path', type=Path, default=None, help='If set, write the JSON report to this path.')
  parser.add_argument(
    '--log-level',
    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
    default=None,
    help='Logging level.',
  )
  _add_rubric_additions_argument(parser)
  _add_metadata_argument(parser)
  _add_mask_pii_argument(parser)
  return parser


def build_consistency_parser(prog: str = 'syllo-eval') -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog=f'{prog} consistency',
    description='Judge whether finished runs of one agent version on one dataset give equivalent answers to each '
    'sample, without calling the agent.',
  )
  parser.add_argument(
    'run_ids',
    nargs='+',
    type=_parse_uuid,
    help='Evaluation run UUIDs to compare: at least two, each with its own traces.',
  )
  parser.add_argument(
    '--sample-compute-timeout-seconds',
    type=float,
    default=None,
    help='Optional timeout in seconds for comparing the answers of one sample.',
  )
  parser.add_argument(
    '--max-concurrent-tasks',
    type=int,
    default=None,
    help='Maximum number of concurrent metric computations per sample.',
  )
  parser.add_argument('--report-path', type=Path, default=None, help='If set, write the JSON report to this path.')
  parser.add_argument(
    '--log-level',
    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
    default=None,
    help='Logging level.',
  )
  _add_rubric_additions_argument(parser)
  _add_metadata_argument(parser)
  _add_mask_pii_argument(parser)
  return parser


def build_report_parser(prog: str = 'syllo-eval') -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(prog=f'{prog} report', description='Print the JSON report of a stored run.')
  parser.add_argument('run_id', type=_parse_uuid, help='Evaluation run UUID.')
  parser.add_argument('--report-path', type=Path, default=None, help='Write the report to this path instead.')
  parser.add_argument(
    '--log-level',
    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
    default=None,
    help='Logging level.',
  )
  return parser


def build_compare_parser(prog: str = 'syllo-eval') -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog=f'{prog} compare',
    description='Compare a candidate run with a reference run, question by question, and print the JSON comparison.',
  )
  parser.add_argument('--reference', required=True, type=_parse_uuid, help='Reference evaluation run UUID.')
  parser.add_argument('--candidate', required=True, type=_parse_uuid, help='Candidate evaluation run UUID.')
  parser.add_argument(
    '--metrics', help='Optional comma-separated metrics to compare. Defaults to every metric selected in both runs.'
  )
  parser.add_argument('--report-path', type=Path, default=None, help='Write the comparison to this path instead.')
  parser.add_argument(
    '--log-level',
    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
    default=None,
    help='Logging level.',
  )
  return parser


def build_import_parser(prog: str = 'syllo-eval') -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog=f'{prog} import',
    description='Evaluate exported trace JSON files without calling the agent or the trace source.',
  )
  parser.add_argument('trace_paths', nargs='+', type=_parse_existing_file, help='Trace JSON files: {trace_id, spans}.')
  parser.add_argument('--agent-name', required=True, type=_parse_non_empty, help='Agent name recorded for the run.')
  parser.add_argument('--agent-version-tag', required=True, type=_parse_non_empty, help='Agent version tag.')
  parser.add_argument('--dataset-id', required=True, type=_parse_uuid, help='Dataset UUID the traces answer.')
  parser.add_argument(
    '--trace-adapter',
    type=_parse_non_empty,
    help='Registered adapter that normalizes the spans. Defaults to the trace source of TRACE_SOURCE_PROVIDER.',
  )
  parser.add_argument(
    '--metrics',
    help=(
      'Optional comma-separated metrics. '
      'Defaults to all available metrics except claim citation coverage, which runs only when named.'
    ),
  )
  parser.add_argument(
    '--sample-compute-timeout-seconds',
    type=float,
    default=None,
    help='Optional timeout in seconds for metric computation per sample.',
  )
  parser.add_argument(
    '--max-concurrent-tasks',
    type=int,
    default=None,
    help='Maximum number of concurrent metric computations per sample.',
  )
  parser.add_argument('--report-path', type=Path, default=None, help='If set, write the JSON report to this path.')
  _add_compare_to_arguments(parser)
  _add_rubric_additions_argument(parser)
  _add_metadata_argument(parser)
  _add_mask_pii_argument(parser)
  parser.add_argument(
    '--log-level',
    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
    default=None,
    help='Logging level.',
  )
  return parser


def main(
  argv: Sequence[str] | None = None, service_factory: ServiceFactory | None = None, prog: str = 'syllo-eval'
) -> int:
  load_settings_env(override=False)
  main_parser = build_main_parser(prog)
  main_args = main_parser.parse_args(argv)
  if main_args.service_factory is not None or service_factory is None:
    try:
      service_factory = load_service_factory(main_args.service_factory)
    except (ImportError, AttributeError, ValueError) as err:
      main_parser.error(f'Cannot load service factory: {err}')

  if main_args.command == 'dataset':
    return _main_dataset(main_args.args, prog)
  commands = {
    'run': _main_run,
    'import': _main_import,
    'repeat': _main_repeat,
    'consistency': _main_consistency,
    'report': _main_report,
    'compare': _main_compare,
  }
  return commands[main_args.command](main_args.args, service_factory, prog)


def _main_run(argv: Sequence[str], service_factory: ServiceFactory, prog: str) -> int:
  parser = build_parser(prog)
  args = parser.parse_args(argv)
  _check_comparison_arguments(parser, args)
  configure_logging(LoggingSettings.from_env(level_override=args.log_level))

  try:
    settings = _settings(args.mask_pii)
    service = service_factory(settings)
    selected_metric_names = (
      None
      if args.metrics is None
      else resolve_selected_metric_names_csv(args.metrics, service.available_metric_names())
    )
  except MetricSelectionError as err:
    parser.error(str(err))
  except Exception:
    logger.exception('Evaluation run failed')
    return 1

  report_path = Path(args.report_path) if args.report_path else None

  try:
    run, compared = asyncio.run(
      _run(
        service=service,
        agent_name=args.agent_name,
        agent_version_tag=args.agent_version_tag,
        dataset_id=args.dataset_id,
        max_concurrent_tasks=args.max_concurrent_tasks,
        sample_trace_timeout=args.sample_trace_timeout_seconds,
        sample_compute_timeout=args.sample_compute_timeout_seconds,
        selected_metric_names=selected_metric_names,
        report_path=report_path,
        rubric_additions=args.rubric_additions,
        metadata=args.metadata,
        compare_to=args.compare_to,
        comparison_path=args.comparison_path,
      )
    )
  except AgentCallerSelectionError as err:
    logger.error('%s Pass --service-factory, or score exported traces with `%s import`.', err, prog)
    return 1
  except Exception:
    logger.exception('Evaluation run failed')
    return 1

  print(
    json.dumps(
      {
        'evaluation_run_id': str(run.id),
        'status': run.status.value,
        'agent_name': args.agent_name,
        'agent_version_tag': args.agent_version_tag,
        'dataset_id': str(run.dataset_id),
        'start_time': run.start_time.isoformat(),
        'end_time': run.end_time.isoformat() if run.end_time else None,
      }
    )
  )
  return _exit_code_for_status(run.status) or (0 if compared else EXIT_COMPARISON_FAILED)


def _main_dataset(argv: Sequence[str], prog: str) -> int:
  parser = build_dataset_parser(prog)
  args = parser.parse_args(argv)
  configure_logging(LoggingSettings.from_env(level_override=args.log_level))

  try:
    settings = _settings(args.command == 'import' and args.mask_pii)
    service = DatasetService(
      db_manager=build_db_manager(settings), pii_masker=PiiMasker.from_settings(settings.pii_masking)
    )

    if args.command == 'import':
      payload = load_dataset_json(args.dataset_path)
      dataset_name = args.name or args.dataset_path.stem
      summary = asyncio.run(_import_dataset(service, name=dataset_name, payload=payload))
      print(
        json.dumps(
          {
            'dataset_id': str(summary.dataset.id),
            'dataset_name': summary.dataset.name,
            'sample_count': summary.sample_count,
            'ground_truth_count': summary.ground_truth_count,
          }
        )
      )
      return 0

    page = asyncio.run(_list_datasets(service, limit=args.limit, offset=args.offset))
    print(
      json.dumps(
        {
          'items': [
            {
              'dataset_id': str(item.id),
              'dataset_name': item.name,
              'created_at': item.created_at.isoformat(),
              'sample_count': item.sample_count,
            }
            for item in page.items
          ],
          'total': page.total,
          'limit': page.limit,
          'offset': page.offset,
        }
      )
    )
    return 0
  except DatasetAlreadyExistsError as err:
    logger.error('%s', err)
    return 1
  except Exception:
    logger.exception('Dataset command failed')
    return 1


def _main_import(argv: Sequence[str], service_factory: ServiceFactory, prog: str) -> int:
  parser = build_import_parser(prog)
  args = parser.parse_args(argv)
  _check_comparison_arguments(parser, args)
  configure_logging(LoggingSettings.from_env(level_override=args.log_level))

  try:
    run, compared = asyncio.run(_import(service_factory(_settings(args.mask_pii)), args))
  except Exception:
    logger.exception('Evaluation import failed')
    return 1

  print(
    json.dumps(
      {
        'evaluation_run_id': str(run.id),
        'status': run.status.value,
        'agent_name': args.agent_name,
        'agent_version_tag': args.agent_version_tag,
        'dataset_id': str(run.dataset_id),
        'start_time': run.start_time.isoformat(),
        'end_time': run.end_time.isoformat() if run.end_time else None,
      }
    )
  )
  return _exit_code_for_status(run.status) or (0 if compared else EXIT_COMPARISON_FAILED)


def _main_repeat(argv: Sequence[str], service_factory: ServiceFactory, prog: str) -> int:
  parser = build_repeat_parser(prog)
  args = parser.parse_args(argv)
  configure_logging(LoggingSettings.from_env(level_override=args.log_level))

  try:
    settings = _settings(args.mask_pii)
    selected_metric_names = None if args.metrics is None else [metric.strip() for metric in args.metrics.split(',')]
  except Exception:
    logger.exception('Evaluation repeat failed')
    return 1

  service = service_factory(settings)
  try:
    run = asyncio.run(
      _repeat(
        service=service,
        source_run_id=args.source_run_id,
        max_concurrent_tasks=args.max_concurrent_tasks,
        sample_compute_timeout=args.sample_compute_timeout_seconds,
        selected_metric_names=selected_metric_names,
        rubric_additions=args.rubric_additions,
        report_path=args.report_path,
        sample_ids=args.sample_ids,
        metadata=args.metadata,
      )
    )
  except Exception:
    logger.exception('Evaluation repeat failed')
    return 1

  print(
    json.dumps(
      {
        'evaluation_run_id': str(run.id),
        'source_run_id': str(run.source_run_id) if run.source_run_id else None,
        'status': run.status.value,
        'dataset_id': str(run.dataset_id),
        'start_time': run.start_time.isoformat(),
        'end_time': run.end_time.isoformat() if run.end_time else None,
      }
    )
  )
  return _exit_code_for_status(run.status)


def _main_consistency(argv: Sequence[str], service_factory: ServiceFactory, prog: str) -> int:
  parser = build_consistency_parser(prog)
  args = parser.parse_args(argv)
  if len(args.run_ids) < 2:
    parser.error('Select at least two runs to compare.')
  configure_logging(LoggingSettings.from_env(level_override=args.log_level))

  try:
    run = asyncio.run(_consistency(service_factory(_settings(args.mask_pii)), args))
  except Exception:
    logger.exception('Consistency evaluation failed')
    return 1

  print(
    json.dumps(
      {
        'evaluation_run_id': str(run.id),
        'compared_run_ids': (run.config or {}).get('compared_run_ids'),
        'status': run.status.value,
        'dataset_id': str(run.dataset_id),
        'start_time': run.start_time.isoformat(),
        'end_time': run.end_time.isoformat() if run.end_time else None,
      }
    )
  )
  return _exit_code_for_status(run.status)


def _main_report(argv: Sequence[str], service_factory: ServiceFactory, prog: str) -> int:
  args = build_report_parser(prog).parse_args(argv)
  configure_logging(LoggingSettings.from_env(level_override=args.log_level))
  try:
    asyncio.run(_report(service_factory(Settings()), args.run_id, args.report_path))
  except Exception:
    logger.exception('Evaluation report failed')
    return 1
  return 0


def _main_compare(argv: Sequence[str], service_factory: ServiceFactory, prog: str) -> int:
  args = build_compare_parser(prog).parse_args(argv)
  configure_logging(LoggingSettings.from_env(level_override=args.log_level))
  try:
    asyncio.run(_compare(service_factory(Settings()), args))
  except _COMPARISON_ERRORS as err:
    logger.error('%s', err)
    return 1
  except Exception:
    logger.exception('Run comparison failed')
    return 1
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
