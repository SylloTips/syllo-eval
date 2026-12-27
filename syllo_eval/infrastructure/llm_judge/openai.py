import re
from typing import Any

import httpx
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from openai import BadRequestError, LengthFinishReasonError
from pydantic import BaseModel, SecretStr

from syllo_eval.evaluation.judge import LlmJudgeRequest
from syllo_eval.infrastructure.exceptions import ConfigurationError, ExternalServiceError
from syllo_eval.infrastructure.llm_judge.base import LangChainLlmJudgeClient
from syllo_eval.settings import OpenAIJudgeSettings

# How llama.cpp, Ollama and vLLM refuse a prompt longer than their context; LangChain knows only OpenAI's wording.
_CONTEXT_OVERFLOW = re.compile(
  'exceeds the available context size|longer than the context length|maximum context length', re.IGNORECASE
)


class OpenAILlmJudgeClient(LangChainLlmJudgeClient):
  """Judge client backed by LangChain's OpenAI chat integration, for OpenAI and OpenAI-compatible servers."""

  def __init__(
    self,
    config: OpenAIJudgeSettings,
    max_concurrent_requests: int,
    chat_model: Any | None = None,
  ):
    default_chat_model = chat_model or ChatOpenAI(
      model=config.model,
      api_key=SecretStr(config.api_key) if config.api_key is not None else None,
      base_url=config.base_url,
      # With a plain number, LangChain shares one HTTP client among all models with the same address and timeout, so
      # closing a judge would break the next one in the process.
      timeout=httpx.Timeout(config.timeout_seconds),
      max_retries=config.max_retries,
      use_responses_api=config.use_responses_api,
    )
    super().__init__(
      provider_name='openai',
      model=config.model,
      max_concurrent_requests=max_concurrent_requests,
      chat_model=default_chat_model,
      # json_mode works across OpenAI-compatible providers: DeepSeek rejects json_schema, and its reasoning models
      # reject the forced tool_choice of function calling. LangChain does not inject the schema, so the base class does.
      structured_output_method='json_mode',
      max_tokens_option='max_tokens',
      output_attempts=config.output_attempts,
      close=default_chat_model.root_async_client.close if chat_model is None else None,
    )

  def _model_options(self, request: LlmJudgeRequest) -> dict[str, Any]:
    options = super()._model_options(request)
    # gpt-5 reasoning models accept only their default temperature. LangChain drops any other value when it builds the
    # model, but not on a model copy.
    model = self.model.lower()
    if model.startswith('gpt-5') and 'chat' not in model:
      del options['temperature']
    return options

  async def _invoke(self, request: LlmJudgeRequest) -> dict[str, Any]:
    try:
      return await super()._invoke(request)
    except ExternalServiceError as error:
      cause = error.original_error
      if isinstance(cause, LengthFinishReasonError):
        # The SDK raises on a chat completion cut at its token limit: a rejected output, which still cost its tokens.
        completion = cause.completion
        raw = AIMessage(
          content=completion.choices[0].message.content or '',
          response_metadata={
            'model_name': completion.model,
            'finish_reason': 'length',
            'system_fingerprint': completion.system_fingerprint,
            'token_usage': completion.usage.model_dump() if completion.usage is not None else {},
          },
        )
        return {'raw': raw, 'parsed': None, 'parsing_error': cause}
      if isinstance(cause, BadRequestError) and _CONTEXT_OVERFLOW.search(cause.message):
        raise ExternalServiceError(self.provider, 'judge', ContextOverflowError(cause.message)) from error
      raise

  def _output[Payload: BaseModel](
    self, request: LlmJudgeRequest[Payload], result: dict[str, Any], raw: AIMessage
  ) -> Payload:
    if raw.response_metadata.get('system_fingerprint') == 'fp_ollama':
      # This API drops the start of a long prompt, and with it the judge's instructions, and its reply does not say so.
      error = ConfigurationError(
        self.provider, 'use_responses_api', 'must be true for Ollama: its chat API cuts long prompts without an error'
      )
      error.retry_usage = self._usage(raw)
      raise error
    return super()._output(request, result, raw)
