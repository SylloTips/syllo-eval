import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from syllo_eval.API.app import create_app
from syllo_eval.API.cli import EXIT_COMPARISON_FAILED, main
from syllo_eval.datasets import DatasetImportSummary
from syllo_eval.infrastructure.exceptions import NotFoundError
from syllo_eval.model import Dataset, EvaluationStatus
from syllo_eval.pii_masking import PiiMasker
from syllo_eval.settings import Settings

FACTORY = MagicMock()
FACTORY.return_value.available_metric_names.return_value = ['custom_metric']


class ServiceFactoryTest(unittest.TestCase):
  def test_cli_resolves_the_flag_then_the_code_factory_then_the_environment(self):
    run = MagicMock(status=EvaluationStatus.COMPLETED, start_time=datetime.now(timezone.utc), end_time=None)
    argv = ['run', '--agent-name', 'demo-agent', '--agent-version-tag', 'v1', '--dataset-id', str(uuid4())]
    path = f'{__name__}:FACTORY'
    missing = {'SYLLO_EVAL_SERVICE_FACTORY': 'missing_module:factory'}
    for prefix, code_factory, env in [
      (['--service-factory', path], MagicMock(), missing),
      ([], FACTORY, missing),
      ([], None, {'SYLLO_EVAL_SERVICE_FACTORY': path}),
    ]:
      with (
        self.subTest(prefix=prefix, env=env),
        patch.dict('os.environ', env, clear=True),
        patch('syllo_eval.API.cli.load_settings_env'),
        patch('syllo_eval.API.cli._run', new=AsyncMock(return_value=(run, True))) as run_mock,
      ):
        self.assertEqual(main(prefix + argv, service_factory=code_factory), 0)
      self.assertIs(run_mock.call_args.kwargs['service'], FACTORY.return_value)

  def test_cli_builds_the_runtime_with_the_injected_factory(self):
    run = MagicMock(status=EvaluationStatus.COMPLETED, start_time=datetime.now(timezone.utc), end_time=None)
    factory = MagicMock()
    factory.return_value.available_metric_names.return_value = ['custom_metric']
    argv = ['run', '--agent-name', 'demo-agent', '--agent-version-tag', 'v1', '--dataset-id', str(uuid4())]
    argv += ['--metrics', 'custom_metric']
    with (
      patch.dict('os.environ', {}, clear=True),
      patch('syllo_eval.API.cli.load_settings_env'),
      patch('syllo_eval.API.cli._run', new=AsyncMock(return_value=(run, True))) as run_mock,
    ):
      exit_code = main(argv, service_factory=factory)

    self.assertEqual(exit_code, 0)
    factory.assert_called_once()
    self.assertIsInstance(factory.call_args.args[0], Settings)
    self.assertIs(run_mock.call_args.kwargs['service'], factory.return_value)
    self.assertEqual(run_mock.call_args.kwargs['selected_metric_names'], ['custom_metric'])

  def test_cli_import_loads_trace_files_and_passes_the_adapter(self):
    run = MagicMock(status=EvaluationStatus.COMPLETED, start_time=datetime.now(timezone.utc), end_time=None)
    service = MagicMock(initialize=AsyncMock(), close=AsyncMock())
    service.import_evaluation = AsyncMock(return_value=MagicMock(execute=AsyncMock(return_value=run)))
    with tempfile.TemporaryDirectory() as directory:
      trace_path = Path(directory) / 'trace.json'
      trace_path.write_text('{"trace_id": "trace-1", "spans": [{"name": "root"}]}')
      additions_path = Path(directory) / 'additions.json'
      additions_path.write_text('{"answer_correctness_judge": "Cite a source."}')
      argv = ['import', str(trace_path), '--agent-name', 'demo-agent', '--agent-version-tag', 'v1']
      argv += ['--dataset-id', str(uuid4()), '--metrics', 'custom_metric']
      argv += ['--rubric-additions', str(additions_path)]
      default_service = MagicMock(initialize=AsyncMock(), close=AsyncMock())
      default_service.import_evaluation = AsyncMock(return_value=MagicMock(execute=AsyncMock(return_value=run)))
      with patch.dict('os.environ', {}, clear=True), patch('syllo_eval.API.cli.load_settings_env'):
        exit_code = main([*argv, '--trace-adapter', 'custom-source'], service_factory=MagicMock(return_value=service))
        default_exit_code = main(argv, service_factory=MagicMock(return_value=default_service))

    # Without --trace-adapter the service reads the traces with the one of its configured trace source.
    self.assertEqual((exit_code, default_exit_code), (0, 0))
    self.assertIsNone(cast(Any, default_service.import_evaluation.await_args).kwargs['trace_adapter_name'])
    kwargs = cast(Any, service.import_evaluation.await_args).kwargs
    self.assertEqual([trace.trace_id for trace in kwargs['traces']], ['trace-1'])
    self.assertEqual(
      (kwargs['trace_adapter_name'], kwargs['selected_metric_names']), ('custom-source', ['custom_metric'])
    )
    self.assertEqual(kwargs['rubric_additions'], {'answer_correctness_judge': 'Cite a source.'})
    service.close.assert_awaited_once()

  def test_cli_consistency_compares_the_given_runs_and_prints_the_compared_runs(self):
    first_run_id, second_run_id = uuid4(), uuid4()
    compared = [str(first_run_id), str(second_run_id)]
    for status, expected_exit_code in [(EvaluationStatus.COMPLETED, 0), (EvaluationStatus.FAILED, 4)]:
      run = MagicMock(
        id=uuid4(),
        status=status,
        dataset_id=uuid4(),
        config={'compared_run_ids': compared},
        start_time=datetime.now(timezone.utc),
        end_time=None,
      )
      service = MagicMock(initialize=AsyncMock(), close=AsyncMock(), get_evaluation_report=AsyncMock())
      service.evaluate_consistency = AsyncMock(return_value=MagicMock(execute=AsyncMock(return_value=run)))
      with tempfile.TemporaryDirectory() as directory:
        additions_path = Path(directory) / 'additions.json'
        additions_path.write_text('{"answer_consistency_judge": "Ignore the order of listed items."}')
        argv = ['consistency', str(second_run_id), str(first_run_id), '--max-concurrent-tasks', '3']
        argv += ['--sample-compute-timeout-seconds', '60', '--rubric-additions', str(additions_path)]
        argv += ['--metadata', '{"arm": "main"}']
        with (
          self.subTest(status=status),
          patch.dict('os.environ', {}, clear=True),
          patch('syllo_eval.API.cli.load_settings_env'),
          patch('sys.stdout', new_callable=io.StringIO) as stdout,
        ):
          exit_code = main(argv, service_factory=MagicMock(return_value=service))

          self.assertEqual(exit_code, expected_exit_code)
          service.evaluate_consistency.assert_awaited_once_with(
            run_ids=[second_run_id, first_run_id],
            max_concurrent_tasks=3,
            sample_compute_timeout=60.0,
            rubric_additions={'answer_consistency_judge': 'Ignore the order of listed items.'},
            metadata={'arm': 'main'},
          )
          output = json.loads(stdout.getvalue())
          self.assertEqual(
            (output['evaluation_run_id'], output['compared_run_ids'], output['status']),
            (str(run.id), compared, status.value),
          )
          service.get_evaluation_report.assert_not_awaited()
          service.close.assert_awaited_once()

  def test_cli_consistency_rejects_a_single_run_before_building_the_service(self):
    factory = MagicMock()
    with (
      patch('syllo_eval.API.cli.load_settings_env'),
      patch('sys.stderr', new_callable=io.StringIO) as stderr,
      self.assertRaises(SystemExit) as raised,
    ):
      main(['consistency', str(uuid4())], service_factory=factory)

    self.assertEqual(raised.exception.code, 2)
    self.assertIn('Select at least two runs to compare.', stderr.getvalue())
    factory.assert_not_called()

  def test_cli_mask_pii_turns_masking_on_and_never_off(self):
    run = MagicMock(status=EvaluationStatus.COMPLETED, start_time=datetime.now(timezone.utc), end_time=None)
    argv = ['run', '--agent-name', 'demo-agent', '--agent-version-tag', 'v1', '--dataset-id', str(uuid4())]
    for flag, env, enabled in [
      ([], {}, False),
      (['--mask-pii'], {}, True),
      ([], {'PII_MASKING_ENABLED': 'true'}, True),
    ]:
      factory = MagicMock()
      factory.return_value.available_metric_names.return_value = ['custom_metric']
      with (
        self.subTest(flag=flag, env=env),
        patch.dict('os.environ', env, clear=True),
        patch('syllo_eval.API.cli.load_settings_env'),
        patch('syllo_eval.API.cli._run', new=AsyncMock(return_value=(run, True))),
      ):
        self.assertEqual(main(argv + flag, service_factory=factory), 0)
      self.assertEqual(factory.call_args.args[0].pii_masking.enabled, enabled)

  def test_cli_consistency_mask_pii_turns_masking_on(self):
    run = MagicMock(
      status=EvaluationStatus.COMPLETED, config=None, start_time=datetime.now(timezone.utc), end_time=None
    )
    factory = MagicMock()
    with (
      patch.dict('os.environ', {}, clear=True),
      patch('syllo_eval.API.cli.load_settings_env'),
      patch('syllo_eval.API.cli._consistency', new=AsyncMock(return_value=run)),
      patch('sys.stdout', new_callable=io.StringIO),
    ):
      self.assertEqual(main(['consistency', str(uuid4()), str(uuid4()), '--mask-pii'], service_factory=factory), 0)
    self.assertTrue(factory.call_args.args[0].pii_masking.enabled)

  def test_cli_dataset_import_with_mask_pii_builds_a_masking_dataset_service(self):
    summary = DatasetImportSummary(dataset=Dataset(id=uuid4(), name='demo'), sample_count=1, ground_truth_count=0)
    with tempfile.TemporaryDirectory() as directory:
      dataset_path = Path(directory) / 'demo.json'
      dataset_path.write_text('{"samples": [{"input_prompt": "I am jane@example.com"}]}')
      for flag, masked in [([], False), (['--mask-pii'], True)]:
        with (
          self.subTest(flag=flag),
          patch.dict('os.environ', {}, clear=True),
          patch('syllo_eval.API.cli.load_settings_env'),
          patch('syllo_eval.API.cli.build_db_manager'),
          patch('syllo_eval.API.cli.DatasetService') as dataset_service,
          patch('syllo_eval.API.cli._import_dataset', new=AsyncMock(return_value=summary)),
          patch('sys.stdout', new_callable=io.StringIO),
        ):
          self.assertEqual(main(['dataset', 'import', str(dataset_path), *flag]), 0)
        self.assertEqual(isinstance(dataset_service.call_args.kwargs['pii_masker'], PiiMasker), masked)

  def test_cli_prints_the_run_when_its_comparison_fails(self):
    run = MagicMock(id=uuid4(), status=EvaluationStatus.COMPLETED, start_time=datetime.now(timezone.utc), end_time=None)
    service = MagicMock(initialize=AsyncMock(), close=AsyncMock())
    service.import_evaluation = AsyncMock(return_value=MagicMock(execute=AsyncMock(return_value=run)))
    service.compare_evaluations = AsyncMock(side_effect=NotFoundError('evaluation_run', uuid4()))
    with tempfile.TemporaryDirectory() as directory:
      trace_path = Path(directory) / 'trace.json'
      trace_path.write_text('{"trace_id": "trace-1", "spans": [{"name": "root"}]}')
      argv = ['import', str(trace_path), '--agent-name', 'demo-agent', '--agent-version-tag', 'v1']
      argv += ['--dataset-id', str(uuid4()), '--compare-to', str(uuid4())]
      argv += ['--comparison-path', str(Path(directory) / 'comparison.json')]
      with (
        patch.dict('os.environ', {}, clear=True),
        patch('syllo_eval.API.cli.load_settings_env'),
        patch('sys.stdout', new=io.StringIO()) as stdout,
        self.assertLogs('syllo_eval.API.cli', level='ERROR') as logs,
      ):
        exit_code = main(argv, service_factory=MagicMock(return_value=service))

    self.assertEqual(exit_code, EXIT_COMPARISON_FAILED)
    self.assertIsNone(logs.records[0].exc_info)
    self.assertEqual(json.loads(stdout.getvalue())['evaluation_run_id'], str(run.id))

  def test_app_builds_the_runtime_with_the_injected_factory(self):
    service = MagicMock(
      initialize=AsyncMock(), close=AsyncMock(), fail_orphaned_running_evaluations=AsyncMock(return_value=0)
    )
    factory = MagicMock(return_value=service)
    with (
      patch.dict('os.environ', {}, clear=True),
      patch('syllo_eval.API.app.load_settings_env'),
      TestClient(create_app(service_factory=factory)),
    ):
      pass

    self.assertIsInstance(factory.call_args.args[0], Settings)
    service.initialize.assert_awaited_once()
    service.close.assert_awaited_once()

  def test_app_loads_the_service_factory_from_the_environment(self):
    service = MagicMock(
      initialize=AsyncMock(), close=AsyncMock(), fail_orphaned_running_evaluations=AsyncMock(return_value=0)
    )
    with (
      patch.dict('os.environ', {'SYLLO_EVAL_SERVICE_FACTORY': f'{__name__}:FACTORY'}, clear=True),
      patch.object(FACTORY, 'return_value', service),
      patch('syllo_eval.API.app.load_settings_env'),
      TestClient(create_app()),
    ):
      pass

    service.initialize.assert_awaited_once()

  def test_cli_and_app_use_the_given_program_name(self):
    for argv, expected in [(['--help'], 'usage: my-eval '), (['dataset', '--help'], 'usage: my-eval dataset ')]:
      with (
        self.subTest(argv=argv),
        patch('syllo_eval.API.cli.load_settings_env'),
        patch('sys.stdout', new_callable=io.StringIO) as stdout,
        self.assertRaises(SystemExit),
      ):
        main(argv, prog='my-eval')
      self.assertTrue(stdout.getvalue().startswith(expected), stdout.getvalue()[:60])

    self.assertEqual(create_app(service=MagicMock(), title='my-eval').title, 'my-eval')

  def test_excluded_root_span_names_are_normalized(self):
    env = {'PHOENIX_REQUEST_ID_EXCLUDED_ROOT_SPAN_NAMES': '[" Helper_Root "]'}
    with patch.dict('os.environ', env, clear=True):
      settings = Settings()
    self.assertEqual(settings.phoenix.request_id_excluded_root_span_names, ('helper_root',))
