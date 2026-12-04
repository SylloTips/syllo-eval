"""The factual claims of an agent's answer, which claim citation coverage and groundedness judge.

The claims come from the LLM judge or from the Orbitals ClaimExtractor. The assessments of a sample that take claims
from the same source share one extraction (see ``claim_assessment``): both families judge the same claims, and the
answer is decomposed once. Both families use the judge's extraction prompt, so a new version of that prompt is a new
prompt version of both.
"""

import re
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel

from syllo_eval.evaluation.claim_extractor import ClaimExtractorClient, ClaimExtractorMessage
from syllo_eval.evaluation.judge import LlmJudgeClient, LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.judge.batch import judge_batch
from syllo_eval.evaluation.metric_support.agent_outputs import display_text, extract_final_answer
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.evaluation.metrics.prompts import render_prompt
from syllo_eval.model import Span

NO_CLAIMS_REASON = 'The answer makes no factual claims.'


class AnswerClaims(BaseModel):
  claims: list[str]


@dataclass(frozen=True, slots=True)
class AnswerClaim:
  text: str
  # The claim extractor's class of the claim; the judge's claims have none.
  subtype: str | None = None


@dataclass(frozen=True, slots=True)
class ClaimExtraction:
  """The claims of an answer, or the FAILED result of a judge extraction that did not finish.

  ``judge_responses`` are the judge calls of a finished extraction, and ``usage`` is the rest of its accounting, such as
  the claim extractor's usage. A failure keeps the usage of its judge calls in its metadata. Only the assessment that
  first receives an extraction reports its accounting.
  """

  claims: tuple[AnswerClaim, ...] = ()
  failure: MetricComputationResult | None = None
  raw_output: dict[str, Any] | None = None
  # Counts the extraction adds to the results, such as the unverifiable claims it left out.
  counts: dict[str, int] = field(default_factory=dict)
  judge_responses: tuple[LlmJudgeResponse, ...] = ()
  usage: dict[str, Any] = field(default_factory=dict)


class ClaimSource(Protocol):
  """Where the claims of an answer come from. Instances are shared by concurrent computations."""

  # Recorded as ``claim_source`` in the results.
  name: ClassVar[str]

  def sharing_key(self, span: Span) -> Hashable:
    """Assessments share an extraction when their keys are equal: same source, settings, client and span."""
    ...

  async def extract(self, span: Span) -> ClaimExtraction: ...


class JudgeClaimSource:
  """Extracts the claims of the answer with the LLM judge."""

  name: ClassVar[str] = 'judge'
  prompt_version: ClassVar[str] = 'v1'
  max_output_tokens: ClassVar[int] = 8_000

  def __init__(self, *, judge_client: LlmJudgeClient):
    self._judge_client = judge_client

  def sharing_key(self, span: Span) -> Hashable:
    return (
      type(self),
      self.prompt_version,
      self.max_output_tokens,
      id(self._judge_client),
      span.trace_id,
      span.external_id,
    )

  async def extract(self, span: Span) -> ClaimExtraction:
    responses, failure = await judge_batch(
      [
        self._judge_client.judge(
          LlmJudgeRequest(
            system_prompt=self.build_system_prompt(),
            user_prompt=self.build_user_prompt(span),
            response_model=AnswerClaims,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
          )
        )
      ],
      max_output_tokens=self.max_output_tokens,
    )
    if failure is not None:
      return ClaimExtraction(failure=failure)
    output = responses[0].output
    return ClaimExtraction(
      claims=_distinct(AnswerClaim(text) for text in output.claims),
      raw_output=output.model_dump(),
      judge_responses=tuple(responses),
    )

  def build_system_prompt(self) -> str:
    return render_prompt(f'answer_claims/{self.prompt_version}/system.md')

  def build_user_prompt(self, span: Span) -> str:
    return render_prompt(
      f'answer_claims/{self.prompt_version}/user.md',
      question=display_text(span.semantics.request),
      answer=extract_final_answer(span),
    )


class ClaimExtractorClaimSource:
  """Extracts the claims of the answer with the Orbitals ClaimExtractor, leaving out those it finds unverifiable.

  An error of the claim extractor propagates, so the computations that need the claims fail.
  """

  name: ClassVar[str] = 'orbitals'

  def __init__(self, *, claim_extractor_client: ClaimExtractorClient):
    self._claim_extractor_client = claim_extractor_client

  def sharing_key(self, span: Span) -> Hashable:
    return (type(self), id(self._claim_extractor_client), span.trace_id, span.external_id)

  async def extract(self, span: Span) -> ClaimExtraction:
    answer = span.semantics.answer
    extraction = await self._claim_extractor_client.extract(
      [
        ClaimExtractorMessage(role='user', content=span.semantics.request or ''),
        ClaimExtractorMessage(role='assistant', content=answer.text if answer is not None else ''),
      ]
    )
    verifiable = [claim for claim in extraction.claims if claim.subtype.strip().lower() != 'unverifiable']
    return ClaimExtraction(
      claims=_distinct(AnswerClaim(claim.content, claim.subtype) for claim in verifiable),
      raw_output=extraction.model_dump(),
      counts={'excluded_unverifiable_claims': len(extraction.claims) - len(verifiable)},
      usage={
        'claim_extractor': {
          'provider': 'orbitals',
          'model': extraction.model,
          'usage': extraction.usage,
          'time_taken': extraction.time_taken,
        }
      },
    )


def _distinct(claims: Iterable[AnswerClaim]) -> tuple[AnswerClaim, ...]:
  """The claims with text, each once: case and spacing do not make two claims different."""
  seen: set[str] = set()
  distinct: list[AnswerClaim] = []
  for claim in claims:
    text = claim.text.strip()
    key = re.sub(r'\s+', ' ', text).casefold()
    if text and key not in seen:
      seen.add(key)
      distinct.append(AnswerClaim(text, claim.subtype))
  return tuple(distinct)
