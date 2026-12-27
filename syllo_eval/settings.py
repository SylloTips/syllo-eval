from pathlib import Path
from typing import Any, Literal, get_args

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def load_settings_env(override: bool = False, dotenv_path: str | Path | None = None) -> None:
  """Load settings from an explicit dotenv file, defaulting to ``.env`` in the working directory."""
  load_dotenv(dotenv_path=dotenv_path or Path.cwd() / '.env', override=override)


class EnvSettings(BaseSettings):
  """Base class for the settings blocks.

  Blank values are treated as unset, so a deployment can declare a variable without a value
  (an empty ConfigMap entry, an unfilled ``.env`` line) without overriding the default or,
  worse, enabling a feature gated on "is this key set?". ``env_ignore_empty`` drops them before
  nested JSON decoding; the validator below also strips whitespace-only values of scalar fields.

  Fields are populated by field name as well as by environment variable name, so library consumers
  can build any block in Python without going through the environment.
  """

  model_config = SettingsConfigDict(
    extra='ignore', validate_by_name=True, validate_by_alias=True, env_ignore_empty=True
  )

  @model_validator(mode='before')
  @classmethod
  def _drop_blank_values(cls, data: Any) -> Any:
    if not isinstance(data, dict):
      return data

    cleaned: dict[str, Any] = {}
    for key, value in data.items():
      if not isinstance(value, str):
        cleaned[key] = value
        continue

      stripped = value.strip()
      if stripped:
        cleaned[key] = stripped

    return cleaned


class DatabaseSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='DB_')

  host: str = Field(default='localhost', min_length=1)
  port: int = Field(default=5432, gt=0)
  database: str = Field(default='pg-syllo-eval', min_length=1, validation_alias='DB_NAME')
  user: str = Field(default='postgres', min_length=1)
  password: str | None = None
  min_size: int = Field(default=2, ge=1)
  max_size: int = Field(default=10, ge=1)
  timeout: float = Field(default=1.0, gt=0)


class PhoenixSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='PHOENIX_')

  base_url: str = Field(default='http://localhost:6006', min_length=1)
  api_key: str | None = None
  project_id: str | None = None
  timeout: int = Field(default=1000, gt=0)
  max_retries: int = Field(default=5, ge=1)
  trace_fetch_initial_backoff_seconds: float = Field(default=5.0, gt=0)
  trace_fetch_max_backoff_seconds: float = Field(default=30.0, gt=0)
  request_id_lookup_max_attempts: int = Field(default=10, ge=1)
  request_id_lookup_initial_backoff_seconds: float = Field(default=2.0, gt=0)
  request_id_lookup_max_backoff_seconds: float = Field(default=30.0, gt=0)
  request_id_lookup_time_window_seconds: float = Field(default=600.0, gt=0)
  # Root-span attribute holding the request ID; dots address nested attributes, e.g. `metadata.request_id`.
  request_id_attribute: str = Field(default='request_id', pattern=r'^[^.]+(\.[^.]+)*$')
  request_id_excluded_root_span_names: tuple[str, ...] = ()

  @field_validator('request_id_excluded_root_span_names')
  @classmethod
  def normalize_span_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
    # Root span names are compared case-insensitively.
    return tuple(name.strip().lower() for name in names)


class LangfuseSettings(EnvSettings):
  """A Langfuse v4 project; the Langfuse SDK reads the same base URL and keys, so one environment serves both."""

  model_config = SettingsConfigDict(env_prefix='LANGFUSE_')

  base_url: str = Field(default='https://cloud.langfuse.com', min_length=1)
  public_key: str | None = None
  secret_key: SecretStr | None = None
  timeout_seconds: float = Field(default=60.0, gt=0)
  # Attempts per request that fails with a network error, a rate limit or a server error, and per trace fetch while
  # an observation names a parent that Langfuse has not stored yet.
  max_retries: int = Field(default=5, ge=1)
  trace_fetch_initial_backoff_seconds: float = Field(default=5.0, gt=0)
  trace_fetch_max_backoff_seconds: float = Field(default=30.0, gt=0)
  request_id_lookup_max_attempts: int = Field(default=10, ge=1)
  request_id_lookup_initial_backoff_seconds: float = Field(default=2.0, gt=0)
  request_id_lookup_max_backoff_seconds: float = Field(default=30.0, gt=0)
  request_id_lookup_time_window_seconds: float = Field(default=600.0, gt=0)
  # Root-observation metadata key holding the request ID; Langfuse files a plain span attribute under `attributes.`.
  request_id_metadata_key: str = Field(default='request_id', min_length=1)


class LangSmithSettings(EnvSettings):
  """A LangSmith project; the LangSmith SDK reads the same variables, with the same defaults, so one environment serves
  both."""

  model_config = SettingsConfigDict(env_prefix='LANGSMITH_')

  endpoint: str = Field(default='https://api.smith.langchain.com', min_length=1)
  api_key: SecretStr | None = None
  # The project whose traces are read, by name; LangSmith's v2 API reads it by ID, which the client looks up.
  project: str = Field(default='default', min_length=1)
  # Needed by an API key that reaches several workspaces.
  workspace_id: str | None = None
  timeout_seconds: float = Field(default=60.0, gt=0)
  # Attempts per request that fails with a network error, a rate limit or a server error, and per trace fetch while
  # a run is still pending or names a parent that LangSmith has not stored yet.
  max_retries: int = Field(default=5, ge=1)
  trace_fetch_initial_backoff_seconds: float = Field(default=5.0, gt=0)
  trace_fetch_max_backoff_seconds: float = Field(default=30.0, gt=0)
  request_id_lookup_max_attempts: int = Field(default=10, ge=1)
  request_id_lookup_initial_backoff_seconds: float = Field(default=2.0, gt=0)
  request_id_lookup_max_backoff_seconds: float = Field(default=30.0, gt=0)
  request_id_lookup_time_window_seconds: float = Field(default=600.0, gt=0)
  # Root-run metadata key holding the request ID.
  request_id_metadata_key: str = Field(default='request_id', min_length=1)


class TraceSourceSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='TRACE_SOURCE_')

  # Where fresh runs fetch traces from; its adapter also normalizes agents without one and imports without a name.
  provider: Literal['phoenix', 'langfuse', 'langsmith'] = 'phoenix'

  @field_validator('provider', mode='before')
  @classmethod
  def _normalize_provider(cls, value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


class OpenAIJudgeSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='OPENAI_')

  api_key: str | None = None
  base_url: str = Field(default='https://api.openai.com/v1', min_length=1)
  model: str = Field(default='gpt-5-mini', min_length=1)
  timeout_seconds: float = Field(default=30.0, gt=0)
  max_retries: int = Field(default=3, ge=1)
  output_attempts: int = Field(default=3, ge=1)
  use_responses_api: bool = True


class GeminiJudgeSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='GEMINI_')

  api_key: str | None = Field(default=None, validation_alias='GOOGLE_API_KEY')
  base_url: str | None = None
  model: str = Field(default='gemini-3.1-flash-lite', min_length=1)
  timeout_seconds: float = Field(default=30.0, gt=0)
  max_retries: int = Field(default=3, ge=1)
  output_attempts: int = Field(default=3, ge=1)


class LlmJudgeSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='LLM_JUDGE_')

  provider: Literal['openai', 'gemini'] | None = None
  max_concurrent_requests: int = Field(default=5, ge=1)
  openai: OpenAIJudgeSettings = Field(default_factory=OpenAIJudgeSettings)
  gemini: GeminiJudgeSettings = Field(default_factory=GeminiJudgeSettings)

  @field_validator('provider', mode='before')
  @classmethod
  def _normalize_provider(cls, value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


_ORBITALS_HOSTED_URL = 'https://api.orbitals.principled.app'


class OrbitalsSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='ORBITALS_')

  base_url: str = Field(default=_ORBITALS_HOSTED_URL, min_length=1)
  api_key: str | None = None
  claim_extractor_model: str = Field(default='claim-extractor-pro-2605', min_length=1)
  ai_service_description: str | None = None
  timeout_seconds: float = Field(default=30.0, gt=0)

  @property
  def enabled(self) -> bool:
    """The hosted service needs an API key; a self-hosted server, at any other address, does not."""
    return self.api_key is not None or self.base_url.rstrip('/') != _ORBITALS_HOSTED_URL


class EvaluationSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='EVALUATION_')

  max_concurrent_samples: int = Field(default=1, ge=1)
  max_concurrent_tasks: int = Field(default=10, ge=1)
  sample_trace_timeout: float | None = Field(
    default=None, gt=0, validation_alias='EVALUATION_SAMPLE_TRACE_TIMEOUT_SECONDS'
  )
  sample_compute_timeout: float | None = Field(
    default=None, gt=0, validation_alias='EVALUATION_SAMPLE_COMPUTE_TIMEOUT_SECONDS'
  )
  # Span types the built-in retrieval metrics score: the agent's final context by default, or for example the span
  # type an adapter gives each search call, to score one search at a time.
  retrieval_span_types: tuple[str, ...] = Field(default=('agent_root',), min_length=1)
  # The end-to-end latency, in seconds, that the business accepts for a run; setting it enables latency SLA compliance.
  latency_sla_seconds: float | None = Field(default=None, gt=0)

  @field_validator('retrieval_span_types')
  @classmethod
  def span_types_are_named(cls, span_types: tuple[str, ...]) -> tuple[str, ...]:
    if any(not span_type.strip() for span_type in span_types):
      raise ValueError('retrieval span types must be non-empty')
    return tuple(span_type.strip() for span_type in span_types)


# The kinds of personal data the masker finds, in the order it masks them (see `syllo_eval/pii_masking.py`).
PiiCategory = Literal['url', 'email', 'iban', 'it_tax_code', 'mac', 'ip', 'card', 'ssn', 'it_vat', 'phone', 'handle']


class PiiMaskingSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='PII_MASKING_')

  enabled: bool = False
  categories: tuple[PiiCategory, ...] = Field(default=get_args(PiiCategory), min_length=1)
  # With a key, each label carries a code of the value, e.g. `[PHONE_3fa2c19b]`; a database must keep one key.
  key: SecretStr | None = Field(default=None, min_length=16)


class Settings(EnvSettings):
  """Engine configuration consumed by ``EvaluationService``."""

  database: DatabaseSettings = Field(default_factory=DatabaseSettings)
  trace_source: TraceSourceSettings = Field(default_factory=TraceSourceSettings)
  phoenix: PhoenixSettings = Field(default_factory=PhoenixSettings)
  langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)
  langsmith: LangSmithSettings = Field(default_factory=LangSmithSettings)
  llm_judge: LlmJudgeSettings = Field(default_factory=LlmJudgeSettings)
  orbitals: OrbitalsSettings = Field(default_factory=OrbitalsSettings)
  evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
  pii_masking: PiiMaskingSettings = Field(default_factory=PiiMaskingSettings)
