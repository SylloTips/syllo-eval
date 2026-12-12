"""The generator model: Claude on Amazon Bedrock, asked for JSON that follows a Pydantic model's schema.

Every call streams, with adaptive thinking and a set effort, and marks the system prompt as a cache breakpoint: the
calls of one dataset share their system prompt. The schema constrains the JSON; the caller parses and checks it, so that
a check that fails can go back to the model as feedback.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from anthropic import AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle, transform_schema
from anthropic.types import MessageParam
from pydantic import AliasChoices, BaseModel, Field, SecretStr, field_validator
from pydantic_settings import SettingsConfigDict

from syllo_eval.settings import EnvSettings

# Model ids of Bedrock's inference profiles start with a geography; bare ids are served by the Mantle endpoint.
_PROFILE_PREFIXES = ('eu.', 'us.', 'global.', 'apac.', 'jp.', 'au.', 'arn:')


class GeneratorSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='SYNTHETIC_')

  model: str | None = Field(
    default=None, validation_alias=AliasChoices('SYNTHETIC_MODEL', 'BEDROCK_EU_CLAUDE_OPUS_5_5')
  )
  bearer_token: SecretStr | None = Field(
    default=None, validation_alias=AliasChoices('SYNTHETIC_BEARER_TOKEN', 'AWS_BEARER_TOKEN_BEDROCK')
  )
  # AWS_REGION_NAME is LiteLLM's name for it. None leaves the region to AWS_DEFAULT_REGION or the AWS profile; the SDK
  # refuses to start without one.
  region: str | None = Field(
    default=None, validation_alias=AliasChoices('SYNTHETIC_REGION', 'AWS_REGION', 'AWS_REGION_NAME')
  )
  effort: Literal['low', 'medium', 'high', 'xhigh', 'max'] = 'high'
  max_tokens: int = Field(default=32000, gt=0)
  max_concurrency: int = Field(default=4, gt=0)
  timeout_seconds: float = Field(default=900.0, gt=0)
  # Retries of the SDK on connection errors, rate limits and server errors.
  max_retries: int = Field(default=4, ge=0)
  # Calls per item: a reply that does not parse, fails a check or is refused is asked again, with feedback.
  attempts: int = Field(default=3, ge=1)

  @field_validator('model')
  @classmethod
  def bedrock_model_id(cls, model: str | None) -> str | None:
    """The id that Bedrock takes. LiteLLM names the same model with a route before it, such as
    bedrock/eu.anthropic.claude-opus-5-5 or bedrock/converse/eu.anthropic.claude-opus-5-5."""
    if model is not None and model.startswith('bedrock/'):
      return model.rsplit('/', 1)[-1]
    return model


@dataclass(frozen=True, slots=True)
class Usage:
  input_tokens: int = 0
  output_tokens: int = 0
  cache_read_input_tokens: int = 0
  cache_creation_input_tokens: int = 0

  def __add__(self, other: 'Usage') -> 'Usage':
    return Usage(
      self.input_tokens + other.input_tokens,
      self.output_tokens + other.output_tokens,
      self.cache_read_input_tokens + other.cache_read_input_tokens,
      self.cache_creation_input_tokens + other.cache_creation_input_tokens,
    )


@dataclass(frozen=True, slots=True)
class Reply:
  """One reply: its text, why it stopped, and what served and billed it."""

  text: str
  stop_reason: str | None
  model: str
  request_id: str | None
  usage: Usage
  stop_details: dict[str, Any] = field(default_factory=dict)


class Generator(Protocol):
  async def generate(self, system: str, messages: list[MessageParam], output_model: type[BaseModel]) -> Reply: ...

  async def close(self) -> None: ...


class ClaudeGenerator:
  """Calls Claude on Bedrock. The client is owned here: close it when the dataset is done."""

  def __init__(self, settings: GeneratorSettings) -> None:
    if settings.model is None:
      raise ValueError('Set BEDROCK_EU_CLAUDE_OPUS_5_5 (or SYNTHETIC_MODEL) to the Bedrock model id of the generator')
    if settings.bearer_token is None:
      raise ValueError('Set AWS_BEARER_TOKEN_BEDROCK (or SYNTHETIC_BEARER_TOKEN) to a Bedrock API key')
    self._settings = settings
    options: dict[str, Any] = {
      'api_key': settings.bearer_token.get_secret_value(),
      'aws_region': settings.region,
      'timeout': settings.timeout_seconds,
      'max_retries': settings.max_retries,
    }
    self._client: AsyncAnthropicBedrock | AsyncAnthropicBedrockMantle = (
      AsyncAnthropicBedrock(**options)
      if settings.model.startswith(_PROFILE_PREFIXES)
      else AsyncAnthropicBedrockMantle(**options)
    )

  @property
  def model(self) -> str:
    assert self._settings.model is not None
    return self._settings.model

  async def generate(self, system: str, messages: list[MessageParam], output_model: type[BaseModel]) -> Reply:
    async with self._client.messages.stream(
      model=self.model,
      max_tokens=self._settings.max_tokens,
      system=[{'type': 'text', 'text': system, 'cache_control': {'type': 'ephemeral'}}],
      messages=messages,
      thinking={'type': 'adaptive'},
      output_config={
        'effort': self._settings.effort,
        'format': {'type': 'json_schema', 'schema': transform_schema(output_model)},
      },
    ) as stream:
      message = await stream.get_final_message()
      request_id = stream.request_id
    usage = message.usage
    return Reply(
      text=''.join(block.text for block in message.content if block.type == 'text'),
      stop_reason=message.stop_reason,
      model=message.model,
      request_id=request_id,
      usage=Usage(
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_input_tokens or 0,
        usage.cache_creation_input_tokens or 0,
      ),
      stop_details=message.stop_details.model_dump(mode='json') if message.stop_details else {},
    )

  async def close(self) -> None:
    await self._client.close()


def schema_text(output_model: type[BaseModel]) -> str:
  """The schema that a call sends, as stable text: a change to it changes the fingerprint of the items."""
  return json.dumps(transform_schema(output_model), sort_keys=True)
