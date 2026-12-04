"""The assessment that both groundedness metrics score.

The assessment takes the answer's claims from the shared extraction, then asks the judge, one call per claim, which
items of the retrieved context support the claim. A claim is grounded when at least one item does, alone or with others.
The calls share their prompt up to the claim, so a judge client can cache the context once for all of them.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from pydantic import BaseModel

from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.judge.batch import judge_batch
from syllo_eval.evaluation.judge.prefix import SharedPromptPrefix, shared_prompt_prefix
from syllo_eval.evaluation.metric_support.agent_outputs import display_text, extract_final_answer
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_claims import AnswerClaim
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_assessment import (
  ClaimAssessment,
  ClaimAssessor,
  ReceivedClaims,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.groundedness.context import (
  render_context,
  retrieved_context,
  retrieved_context_skip_reason,
)
from syllo_eval.evaluation.metrics.prompts import render_prompt
from syllo_eval.model import Span
from syllo_eval.trace_semantics import RetrievalItem

EMPTY_CONTEXT_REASON = 'The retrieved context is empty.'


class ClaimGroundingJudgment(BaseModel):
  """The items of the retrieved context that support the whole claim, alone or together."""

  supporting_items: list[int]
  reasoning: str


@dataclass(frozen=True, slots=True)
class ClaimGroundingResult:
  claim: AnswerClaim
  # Numbers of the context items that support the claim.
  supporting_items: tuple[int, ...]
  reasoning: str

  @property
  def grounded(self) -> bool:
    return bool(self.supporting_items)


class GroundednessAssessor(ClaimAssessor):
  """Judges whether the retrieved context supports each claim of the answer, whether or not the claim cites it."""

  prompt_version = 'v1'

  def input_skip_reason(self, span: Span) -> str | None:
    return retrieved_context_skip_reason(span)

  def metadata(self, span: Span, counts: dict[str, int]) -> dict[str, Any]:
    return self._metadata(retrieved_context(span), counts)

  async def judge(self, span: Span, claims: ReceivedClaims) -> ClaimAssessment:
    context = retrieved_context(span)
    counts = dict(claims.counts)
    raw_output = dict(claims.raw_output)
    if not context:
      # The agent retrieved nothing: no claim is grounded, and the judge is not needed.
      ungrounded = tuple(ClaimGroundingResult(claim, (), EMPTY_CONTEXT_REASON) for claim in claims.claims)
      usage = claims.usage_with(())
      return self._assessment(context, ungrounded, counts, usage, raw_output, note=f' {EMPTY_CONTEXT_REASON}')

    async with shared_prompt_prefix(
      self.build_system_prompt(), self.build_user_prompt(span, context), len(claims.claims)
    ) as prefix:
      judged, failure = await judge_batch(
        (self._judge_claim(span, context, claim) for claim in claims.claims),
        prior_responses=claims.judge_responses,
        max_output_tokens=self.max_output_tokens,
      )
    if failure is not None:
      return self._with_cache_usage(self.ended(span, failure, claims, counts=counts, raw_output=raw_output), prefix)
    raw_output['judgments'] = [
      {'claim': number, **response.output.model_dump()} for number, response in enumerate(judged, start=1)
    ]
    results = self._results(context, claims, judged)
    if isinstance(results, MetricComputationResult):
      return self._with_cache_usage(self.ended(span, results, claims, counts=counts, raw_output=raw_output), prefix)
    assessment = self._assessment(context, results, counts, claims.usage_with(judged), raw_output)
    return self._with_cache_usage(assessment, prefix)

  def build_system_prompt(self) -> str:
    return render_prompt(f'groundedness/{self.prompt_version}/system.md', rubric_addition=self._rubric_addition)

  def build_user_prompt(self, span: Span, context: Sequence[RetrievalItem], claim: AnswerClaim | None = None) -> str:
    """The prompt that judges ``claim`` against ``context``; without a claim, the start that every claim's shares."""
    return render_prompt(
      f'groundedness/{self.prompt_version}/user.md',
      question=display_text(span.semantics.request),
      answer=extract_final_answer(span),
      context=render_context(context),
      claim=None if claim is None else claim.text,
    )

  async def _judge_claim(
    self, span: Span, context: Sequence[RetrievalItem], claim: AnswerClaim
  ) -> LlmJudgeResponse[ClaimGroundingJudgment]:
    return await self._judge_client.judge(
      LlmJudgeRequest(
        system_prompt=self.build_system_prompt(),
        user_prompt=self.build_user_prompt(span, context, claim),
        response_model=ClaimGroundingJudgment,
        temperature=0.0,
        max_output_tokens=self.max_output_tokens,
      )
    )

  def _results(
    self,
    context: Sequence[RetrievalItem],
    claims: ReceivedClaims,
    judged: Sequence[LlmJudgeResponse[ClaimGroundingJudgment]],
  ) -> tuple[ClaimGroundingResult, ...] | MetricComputationResult:
    """One result per claim, or a FAILED result when a judgment names an item that the context does not have."""
    results: list[ClaimGroundingResult] = []
    for claim, response in zip(claims.claims, judged):
      judgment = response.output
      if any(not 1 <= number <= len(context) for number in judgment.supporting_items):
        return self.mismatch(
          'Judge named an item number that is not in the retrieved context.',
          response,
          [*claims.judge_responses, *judged],
          claim=claim.text,
          judgment=judgment.model_dump(),
        )
      supporting = tuple(sorted(set(judgment.supporting_items)))
      results.append(ClaimGroundingResult(claim, supporting, judgment.reasoning))
    return tuple(results)

  def _assessment(
    self,
    context: Sequence[RetrievalItem],
    results: tuple[ClaimGroundingResult, ...],
    counts: dict[str, int],
    usage: dict[str, Any],
    raw_output: dict[str, Any],
    *,
    note: str = '',
  ) -> ClaimAssessment:
    counts = {**counts, 'grounded_claims': sum(result.grounded for result in results)}
    metadata = self._metadata(context, counts)
    metadata['claim_results'] = [_claim_result(context, result) for result in results]
    return ClaimAssessment(
      passed=tuple(result.grounded for result in results),
      metadata=metadata,
      usage=usage,
      raw_output=raw_output,
      note=note,
    )

  def _metadata(self, context: Sequence[RetrievalItem], counts: dict[str, int]) -> dict[str, Any]:
    return {'claim_source': self._claim_source.name, 'counts': {**counts, 'context_items': len(context)}}

  @staticmethod
  def _with_cache_usage(assessment: ClaimAssessment, prefix: SharedPromptPrefix) -> ClaimAssessment:
    """Add the cost of the prompt cache that the judge client made for the shared prefix, if it tried to."""
    if not prefix.cache_attempted:
      return assessment
    usage = dict(assessment.usage)
    if prefix.cache_creation_input_tokens is not None:
      usage['judge_usage'] = {
        **usage.get('judge_usage', {}),
        'cache_creation_input_tokens': prefix.cache_creation_input_tokens,
      }
    usage['judge_cache_seconds'] = round(prefix.cache_seconds, 3)
    return replace(assessment, usage=usage)


def _claim_result(context: Sequence[RetrievalItem], result: ClaimGroundingResult) -> dict[str, Any]:
  entry: dict[str, Any] = {'claim': result.claim.text}
  if result.claim.subtype is not None:
    entry['subtype'] = result.claim.subtype
  entry.update(
    {
      'grounded': result.grounded,
      'supporting_retrieved_ids': list(dict.fromkeys(context[number - 1].id for number in result.supporting_items)),
      'reasoning': result.reasoning,
    }
  )
  return entry
