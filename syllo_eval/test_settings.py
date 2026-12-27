import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from syllo_eval.settings import (
  DatabaseSettings,
  EvaluationSettings,
  LangfuseSettings,
  LangSmithSettings,
  LlmJudgeSettings,
  OrbitalsSettings,
  PiiMaskingSettings,
  Settings,
  TraceSourceSettings,
  load_settings_env,
)


class SettingsTest(unittest.TestCase):
  def test_defaults_apply_when_no_environment_is_set(self) -> None:
    with patch.dict(os.environ, {}, clear=True):
      settings = Settings()

    self.assertEqual(settings.evaluation.max_concurrent_samples, 1)
    self.assertEqual(settings.evaluation.max_concurrent_tasks, 10)
    self.assertIsNone(settings.evaluation.sample_trace_timeout)
    self.assertIsNone(settings.evaluation.sample_compute_timeout)
    self.assertIsNone(settings.evaluation.latency_sla_seconds)
    self.assertIsNone(settings.llm_judge.provider)

  def test_deployment_defaults_are_stable(self) -> None:
    """Deployments set only what differs from these defaults, so changing one changes their behavior."""
    with patch.dict(os.environ, {}, clear=True):
      settings = Settings()

    self.assertEqual(settings.phoenix.timeout, 1000)
    self.assertEqual(settings.phoenix.max_retries, 5)
    self.assertEqual(settings.phoenix.trace_fetch_initial_backoff_seconds, 5.0)
    self.assertEqual(settings.phoenix.trace_fetch_max_backoff_seconds, 30.0)
    self.assertEqual(settings.phoenix.request_id_lookup_max_attempts, 10)
    self.assertEqual(settings.phoenix.request_id_lookup_initial_backoff_seconds, 2.0)
    self.assertEqual(settings.phoenix.request_id_lookup_max_backoff_seconds, 30.0)
    self.assertEqual(settings.phoenix.request_id_lookup_time_window_seconds, 600.0)
    self.assertEqual(settings.phoenix.request_id_attribute, 'request_id')
    self.assertEqual(settings.trace_source.provider, 'phoenix')
    self.assertEqual(settings.langfuse.base_url, 'https://cloud.langfuse.com')
    self.assertEqual(settings.langfuse.timeout_seconds, 60.0)
    self.assertEqual(settings.langfuse.max_retries, 5)
    self.assertEqual(settings.langfuse.trace_fetch_initial_backoff_seconds, 5.0)
    self.assertEqual(settings.langfuse.trace_fetch_max_backoff_seconds, 30.0)
    self.assertEqual(settings.langfuse.request_id_lookup_max_attempts, 10)
    self.assertEqual(settings.langfuse.request_id_lookup_initial_backoff_seconds, 2.0)
    self.assertEqual(settings.langfuse.request_id_lookup_max_backoff_seconds, 30.0)
    self.assertEqual(settings.langfuse.request_id_lookup_time_window_seconds, 600.0)
    self.assertEqual(settings.langfuse.request_id_metadata_key, 'request_id')
    self.assertEqual(settings.langsmith.endpoint, 'https://api.smith.langchain.com')
    self.assertEqual(settings.langsmith.project, 'default')
    self.assertIsNone(settings.langsmith.api_key)
    self.assertIsNone(settings.langsmith.workspace_id)
    self.assertEqual(settings.langsmith.timeout_seconds, 60.0)
    self.assertEqual(settings.langsmith.max_retries, 5)
    self.assertEqual(settings.langsmith.trace_fetch_initial_backoff_seconds, 5.0)
    self.assertEqual(settings.langsmith.trace_fetch_max_backoff_seconds, 30.0)
    self.assertEqual(settings.langsmith.request_id_lookup_max_attempts, 10)
    self.assertEqual(settings.langsmith.request_id_lookup_initial_backoff_seconds, 2.0)
    self.assertEqual(settings.langsmith.request_id_lookup_max_backoff_seconds, 30.0)
    self.assertEqual(settings.langsmith.request_id_lookup_time_window_seconds, 600.0)
    self.assertEqual(settings.langsmith.request_id_metadata_key, 'request_id')
    self.assertEqual(settings.llm_judge.gemini.model, 'gemini-3.1-flash-lite')
    self.assertEqual(settings.llm_judge.gemini.output_attempts, 3)
    self.assertEqual(settings.llm_judge.openai.output_attempts, 3)
    self.assertEqual(settings.evaluation.max_concurrent_samples, 1)
    self.assertEqual(settings.evaluation.retrieval_span_types, ('agent_root',))
    self.assertFalse(settings.pii_masking.enabled)
    self.assertEqual(
      settings.pii_masking.categories,
      ('url', 'email', 'iban', 'it_tax_code', 'mac', 'ip', 'card', 'ssn', 'it_vat', 'phone', 'handle'),
    )
    self.assertIsNone(settings.pii_masking.key)

  def test_pii_masking_reads_a_switch_a_json_list_of_categories_and_a_secret_key(self) -> None:
    key = 'a-secret-key-of-24-chars'
    environment = {'PII_MASKING_ENABLED': 'true', 'PII_MASKING_CATEGORIES': '["email", "iban"]', 'PII_MASKING_KEY': key}
    with patch.dict(os.environ, environment, clear=True):
      masking = PiiMaskingSettings()

    self.assertTrue(masking.enabled)
    self.assertEqual(masking.categories, ('email', 'iban'))
    assert masking.key is not None
    self.assertEqual(masking.key.get_secret_value(), key)
    self.assertNotIn(key, repr(masking))
    for invalid in (
      {'PII_MASKING_CATEGORIES': '["name"]'},
      {'PII_MASKING_CATEGORIES': '[]'},
      {'PII_MASKING_KEY': 'short'},
    ):
      with self.subTest(invalid=invalid), patch.dict(os.environ, invalid, clear=True):
        with self.assertRaises(ValueError):
          PiiMaskingSettings()

  def test_trace_source_selects_langfuse_whose_block_reads_the_langfuse_sdk_variables(self) -> None:
    secret = 'sk-lf-synthetic-secret'
    environment = {
      'TRACE_SOURCE_PROVIDER': ' Langfuse ',
      'LANGFUSE_BASE_URL': 'https://langfuse.example.com',
      'LANGFUSE_PUBLIC_KEY': 'pk-lf-synthetic',
      'LANGFUSE_SECRET_KEY': secret,
      'LANGFUSE_REQUEST_ID_METADATA_KEY': 'attributes.request_id',
    }
    with patch.dict(os.environ, environment, clear=True):
      settings = Settings()

    self.assertEqual(settings.trace_source.provider, 'langfuse')
    self.assertEqual(settings.langfuse.base_url, 'https://langfuse.example.com')
    self.assertEqual(settings.langfuse.public_key, 'pk-lf-synthetic')
    assert settings.langfuse.secret_key is not None
    self.assertEqual(settings.langfuse.secret_key.get_secret_value(), secret)
    self.assertNotIn(secret, repr(settings))
    self.assertEqual(settings.langfuse.request_id_metadata_key, 'attributes.request_id')
    with patch.dict(os.environ, {'TRACE_SOURCE_PROVIDER': 'datadog'}, clear=True):
      with self.assertRaises(ValueError):
        TraceSourceSettings()
    with patch.dict(os.environ, {'LANGFUSE_SECRET_KEY': '  '}, clear=True):
      self.assertIsNone(LangfuseSettings().secret_key)

  def test_trace_source_selects_langsmith_whose_block_reads_the_langsmith_sdk_variables(self) -> None:
    secret = 'lsv2-synthetic-secret'
    environment = {
      'TRACE_SOURCE_PROVIDER': 'LangSmith',
      'LANGSMITH_ENDPOINT': 'https://langsmith.example.com/api/v1',
      'LANGSMITH_API_KEY': secret,
      'LANGSMITH_PROJECT': 'support-agent',
      'LANGSMITH_WORKSPACE_ID': 'workspace-1',
    }
    with patch.dict(os.environ, environment, clear=True):
      settings = Settings()

    self.assertEqual(settings.trace_source.provider, 'langsmith')
    self.assertEqual(settings.langsmith.endpoint, 'https://langsmith.example.com/api/v1')
    assert settings.langsmith.api_key is not None
    self.assertEqual(settings.langsmith.api_key.get_secret_value(), secret)
    self.assertNotIn(secret, repr(settings))
    self.assertEqual((settings.langsmith.project, settings.langsmith.workspace_id), ('support-agent', 'workspace-1'))
    # A blank project falls back to the SDK's default project, and a blank key is no key.
    with patch.dict(os.environ, {'LANGSMITH_PROJECT': ' ', 'LANGSMITH_API_KEY': ''}, clear=True):
      blank = LangSmithSettings()
    self.assertEqual((blank.project, blank.api_key), ('default', None))

  def test_retrieval_span_types_are_a_json_list_of_names(self) -> None:
    with patch.dict(os.environ, {'EVALUATION_RETRIEVAL_SPAN_TYPES': '[" retrieval "]'}, clear=True):
      self.assertEqual(EvaluationSettings().retrieval_span_types, ('retrieval',))
    for value in ('[]', '[" "]'):
      with self.subTest(value=value), patch.dict(os.environ, {'EVALUATION_RETRIEVAL_SPAN_TYPES': value}, clear=True):
        with self.assertRaises(ValueError):
          EvaluationSettings()

  def test_latency_sla_is_a_positive_number_of_seconds(self) -> None:
    for value, expected in (('2.5', 2.5), (' ', None)):
      with self.subTest(value=value), patch.dict(os.environ, {'EVALUATION_LATENCY_SLA_SECONDS': value}, clear=True):
        self.assertEqual(EvaluationSettings().latency_sla_seconds, expected)
    for value in ('0', '-1', 'nan', 'soon'):
      with self.subTest(value=value), patch.dict(os.environ, {'EVALUATION_LATENCY_SLA_SECONDS': value}, clear=True):
        with self.assertRaises(ValueError):
          EvaluationSettings()

  def test_only_the_hosted_claim_extractor_needs_a_key(self) -> None:
    hosted = 'https://api.orbitals.principled.app'
    for environment, enabled in (
      ({}, False),
      ({'ORBITALS_BASE_URL': f'{hosted}/', 'ORBITALS_API_KEY': ' '}, False),
      ({'ORBITALS_API_KEY': 'key'}, True),
      ({'ORBITALS_BASE_URL': 'http://localhost:8010'}, True),
    ):
      with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
        self.assertEqual(OrbitalsSettings().enabled, enabled)

  def test_explicit_values_take_precedence_over_the_environment(self) -> None:
    with patch.dict(os.environ, {'EVALUATION_MAX_CONCURRENT_SAMPLES': '3'}, clear=True):
      settings = Settings(evaluation=EvaluationSettings(max_concurrent_samples=9))

    self.assertEqual(settings.evaluation.max_concurrent_samples, 9)

  def test_nested_blocks_read_their_own_environment_prefixes(self) -> None:
    with patch.dict(
      os.environ,
      {
        'DB_HOST': 'db.internal',
        'DB_NAME': 'pg-custom',
        'PHOENIX_BASE_URL': 'http://phoenix:6006',
        'LLM_JUDGE_PROVIDER': 'GEMINI',
        'GOOGLE_API_KEY': 'gemini-key',
        'ORBITALS_API_KEY': 'orbitals-key',
      },
      clear=True,
    ):
      settings = Settings()

    self.assertEqual(settings.database.host, 'db.internal')
    self.assertEqual(settings.database.database, 'pg-custom')
    self.assertEqual(settings.phoenix.base_url, 'http://phoenix:6006')
    self.assertEqual(settings.llm_judge.provider, 'gemini')
    self.assertEqual(settings.llm_judge.gemini.api_key, 'gemini-key')
    self.assertEqual(settings.orbitals.api_key, 'orbitals-key')

  def test_blank_and_padded_values_fall_back_to_defaults(self) -> None:
    with patch.dict(os.environ, {'DB_HOST': '   ', 'DB_NAME': '  pg-padded  '}, clear=True):
      settings = DatabaseSettings()

    self.assertEqual(settings.host, 'localhost')
    self.assertEqual(settings.database, 'pg-padded')

  def test_rejects_unsupported_judge_provider(self) -> None:
    with patch.dict(os.environ, {'LLM_JUDGE_PROVIDER': 'anthropic'}, clear=True):
      with self.assertRaises(ValueError):
        LlmJudgeSettings()

  def test_blank_nested_environment_values_are_unset_before_json_decoding(self) -> None:
    with patch.dict(
      os.environ,
      {
        'DATABASE': '',
        'LLM_JUDGE_OPENAI': '',
        'DB_HOST': 'pod-db',
        'OPENAI_API_KEY': 'synthetic-key',
        'LLM_JUDGE_PROVIDER': '   ',
      },
      clear=True,
    ):
      settings = Settings()
    self.assertEqual(settings.database.host, 'pod-db')
    self.assertEqual(settings.llm_judge.openai.api_key, 'synthetic-key')
    self.assertIsNone(settings.llm_judge.provider)

  def test_blank_dotenv_nested_value_does_not_override_environment_or_defaults(self) -> None:
    with TemporaryDirectory() as directory:
      path = Path(directory) / '.env'
      path.write_text('DATABASE=\n', encoding='utf-8')
      with patch.dict(os.environ, {'DB_HOST': 'pod-db'}, clear=True):
        settings = Settings(_env_file=path)  # type: ignore[call-arg]  # BaseSettings runtime option
    self.assertEqual(settings.database.host, 'pod-db')

  def test_nonblank_nested_json_and_explicit_overrides_are_preserved(self) -> None:
    with patch.dict(os.environ, {'DATABASE': '{"host":"json-db"}', 'DB_PORT': '5433'}, clear=True):
      self.assertEqual(Settings().database.host, 'json-db')
      explicit = Settings(database=DatabaseSettings(host='explicit-db'))
    self.assertEqual(explicit.database.host, 'explicit-db')
    self.assertEqual(explicit.database.port, 5433)

  def test_invalid_nonblank_nested_json_is_still_rejected(self) -> None:
    from pydantic_settings import SettingsError

    with patch.dict(os.environ, {'DATABASE': 'not-json'}, clear=True):
      with self.assertRaises(SettingsError):
        Settings()

  def test_evaluation_settings_read_concurrency_and_timeout_options(self) -> None:
    with patch.dict(
      os.environ,
      {
        'EVALUATION_MAX_CONCURRENT_SAMPLES': '3',
        'EVALUATION_MAX_CONCURRENT_TASKS': '7',
        'EVALUATION_SAMPLE_TRACE_TIMEOUT_SECONDS': '12.5',
        'EVALUATION_SAMPLE_COMPUTE_TIMEOUT_SECONDS': '9',
      },
      clear=True,
    ):
      settings = EvaluationSettings()

    self.assertEqual(settings.max_concurrent_samples, 3)
    self.assertEqual(settings.max_concurrent_tasks, 7)
    self.assertEqual(settings.sample_trace_timeout, 12.5)
    self.assertEqual(settings.sample_compute_timeout, 9.0)

  def test_load_settings_env_accepts_explicit_dotenv_path(self) -> None:
    with TemporaryDirectory() as directory:
      dotenv_path = Path(directory) / '.env'
      dotenv_path.write_text('EVALUATION_MAX_CONCURRENT_TASKS=4\n')
      with patch.dict(os.environ, {}, clear=True):
        load_settings_env(dotenv_path=dotenv_path)
        settings = EvaluationSettings()

    self.assertEqual(settings.max_concurrent_tasks, 4)


if __name__ == '__main__':
  unittest.main()
