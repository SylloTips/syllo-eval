"""The assessment that both claim citation coverage metrics score.

The assessment takes the answer's claims from the shared extraction, then asks the judge which sources the answer's
inline citations attach to each claim, then asks it, one call per claim, whether the sources the claim cites support it.
When the answer attaches no citation to any claim, every source it cites counts for every claim.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.judge.batch import judge_batch
from syllo_eval.evaluation.metric_support.agent_outputs import display_text, extract_final_answer
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_claims import AnswerClaim
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_assessment import (
  ClaimAssessment,
  ClaimAssessor,
  ReceivedClaims,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_citation_coverage.cited_sources import (
  CitedSource,
  cited_sources,
  cited_sources_skip_reason,
)
from syllo_eval.evaluation.metrics.prompts import render_prompt
from syllo_eval.model import Span


class ClaimAttachment(BaseModel):
  claim: int
  cited_sources: list[int]


class CitationAttachments(BaseModel):
  """For each claim, by number, the sources that the inline citations attached to its text name."""

  attachments: list[ClaimAttachment]


class ClaimSupportJudgment(BaseModel):
  """The sources, among those the claim cites, that support the whole claim, alone or together."""

  supporting_sources: list[int]
  reasoning: str


@dataclass(frozen=True, slots=True)
class ClaimCitationResult:
  claim: AnswerClaim
  # Numbers of the sources the claim cites; None when they were not looked for, because no cited source was found.
  cited_sources: tuple[int, ...] | None
  supporting_sources: tuple[int, ...]
  reasoning: str

  @property
  def supported(self) -> bool:
    return bool(self.supporting_sources)


class ClaimCitationAssessor(ClaimAssessor):
  """Judges whether each claim of the answer cites a source that supports it."""

  prompt_version = 'v1'

  def input_skip_reason(self, span: Span) -> str | None:
    return cited_sources_skip_reason(span)

  def metadata(self, span: Span, counts: dict[str, int]) -> dict[str, Any]:
    return self._metadata(tuple(cited_sources(span)), counts)

  async def judge(self, span: Span, claims: ReceivedClaims) -> ClaimAssessment:
    sources = tuple(cited_sources(span))
    counts = dict(claims.counts)
    raw_output = dict(claims.raw_output)
    if not any(source.found for source in sources):
      # No cited content to compare with: every claim is unsupported, and the judge is not needed.
      reasoning = 'The answer cites no source.' if not sources else 'No source the answer cites is a retrieved item.'
      unsupported = tuple(ClaimCitationResult(claim, None, (), reasoning) for claim in claims.claims)
      if not sources:
        counts['uncited_claims'] = len(claims.claims)
      return self._assessment(sources, unsupported, counts, claims.usage_with(()), raw_output)

    attachment = await self._attach(span, sources, claims)
    if isinstance(attachment, MetricComputationResult):
      return self.ended(span, attachment, claims, counts=counts, raw_output=raw_output)
    attachment_response, attached = attachment
    raw_output['citation_attachment'] = attachment_response.output.model_dump()
    # When no citation is attached to a claim, as when the answer names its sources only at the end, the answer cites
    # every source for each of its claims.
    citation_scope = 'claim' if any(attached) else 'answer'
    cited = attached if citation_scope == 'claim' else [tuple(source.number for source in sources)] * len(claims.claims)
    counts['uncited_claims'] = sum(not numbers for numbers in cited)

    to_judge = [index for index, numbers in enumerate(cited) if any(sources[number - 1].found for number in numbers)]
    responses = [*claims.judge_responses, attachment_response]
    judged, failure = await judge_batch(
      (self._judge_claim(span, sources, claims.claims[index], cited[index]) for index in to_judge),
      prior_responses=responses,
      max_output_tokens=self.max_output_tokens,
    )
    if failure is not None:
      return self.ended(span, failure, claims, counts=counts, raw_output=raw_output, citation_scope=citation_scope)
    raw_output['judgments'] = [
      {'claim': index + 1, **response.output.model_dump()} for index, response in zip(to_judge, judged)
    ]
    results = self._results(sources, claims.claims, cited, dict(zip(to_judge, judged)), [*responses, *judged])
    if isinstance(results, MetricComputationResult):
      return self.ended(span, results, claims, counts=counts, raw_output=raw_output, citation_scope=citation_scope)
    usage = claims.usage_with([attachment_response, *judged])
    return self._assessment(sources, results, counts, usage, raw_output, citation_scope=citation_scope)

  def build_attachment_system_prompt(self) -> str:
    return render_prompt(f'claim_citation_coverage/{self.prompt_version}/attachment_system.md')

  def build_attachment_user_prompt(
    self, span: Span, sources: Sequence[CitedSource], claims: Sequence[AnswerClaim]
  ) -> str:
    return render_prompt(
      f'claim_citation_coverage/{self.prompt_version}/attachment_user.md',
      question=display_text(span.semantics.request),
      answer=extract_final_answer(span),
      sources='\n'.join(source.render_summary() for source in sources),
      claims='\n'.join(f'{number}. {claim.text}' for number, claim in enumerate(claims, start=1)),
    )

  def build_system_prompt(self) -> str:
    return render_prompt(
      f'claim_citation_coverage/{self.prompt_version}/system.md', rubric_addition=self._rubric_addition
    )

  def build_user_prompt(self, span: Span, sources: Sequence[CitedSource], claim: AnswerClaim) -> str:
    """The prompt that judges ``claim`` against ``sources``, the found sources it cites."""
    return render_prompt(
      f'claim_citation_coverage/{self.prompt_version}/user.md',
      question=display_text(span.semantics.request),
      answer=extract_final_answer(span),
      sources='\n\n'.join(source.render_for_prompt() for source in sources),
      claim=claim.text,
    )

  async def _attach(
    self, span: Span, sources: Sequence[CitedSource], claims: ReceivedClaims
  ) -> tuple[LlmJudgeResponse[CitationAttachments], list[tuple[int, ...]]] | MetricComputationResult:
    """The source numbers that inline citations attach to each claim, in claim order, or a FAILED result."""
    responses, failure = await judge_batch(
      [
        self._judge_client.judge(
          LlmJudgeRequest(
            system_prompt=self.build_attachment_system_prompt(),
            user_prompt=self.build_attachment_user_prompt(span, sources, claims.claims),
            response_model=CitationAttachments,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
          )
        )
      ],
      prior_responses=claims.judge_responses,
      max_output_tokens=self.max_output_tokens,
    )
    if failure is not None:
      return failure
    response = responses[0]
    attachments = response.output.attachments
    if sorted(attachment.claim for attachment in attachments) != list(range(1, len(claims.claims) + 1)):
      error = 'Judge did not attach citations to each claim exactly once.'
    elif any(not 1 <= number <= len(sources) for attachment in attachments for number in attachment.cited_sources):
      error = 'Judge named a source number that the answer does not cite.'
    else:
      by_claim = {attachment.claim: tuple(sorted(set(attachment.cited_sources))) for attachment in attachments}
      return response, [by_claim[number] for number in range(1, len(claims.claims) + 1)]
    return self.mismatch(error, response, [*claims.judge_responses, response], attachment=response.output.model_dump())

  async def _judge_claim(
    self, span: Span, sources: Sequence[CitedSource], claim: AnswerClaim, cited: Sequence[int]
  ) -> LlmJudgeResponse[ClaimSupportJudgment]:
    found = [sources[number - 1] for number in cited if sources[number - 1].found]
    return await self._judge_client.judge(
      LlmJudgeRequest(
        system_prompt=self.build_system_prompt(),
        user_prompt=self.build_user_prompt(span, found, claim),
        response_model=ClaimSupportJudgment,
        temperature=0.0,
        max_output_tokens=self.max_output_tokens,
      )
    )

  def _results(
    self,
    sources: Sequence[CitedSource],
    claims: Sequence[AnswerClaim],
    cited: Sequence[tuple[int, ...]],
    judged: dict[int, LlmJudgeResponse[ClaimSupportJudgment]],
    all_responses: Sequence[LlmJudgeResponse],
  ) -> tuple[ClaimCitationResult, ...] | MetricComputationResult:
    """One result per claim, or a FAILED result when a judgment names a source that the claim does not cite."""
    results: list[ClaimCitationResult] = []
    for index, claim in enumerate(claims):
      response = judged.get(index)
      if response is None:
        reasoning = (
          'The claim cites no source.' if not cited[index] else 'No source the claim cites is a retrieved item.'
        )
        results.append(ClaimCitationResult(claim, cited[index], (), reasoning))
        continue
      judgment = response.output
      shown = {number for number in cited[index] if sources[number - 1].found}
      if not set(judgment.supporting_sources) <= shown:
        return self.mismatch(
          'Judge named a supporting source that the claim does not cite.',
          response,
          all_responses,
          claim=claim.text,
          judgment=judgment.model_dump(),
        )
      supporting = tuple(sorted(set(judgment.supporting_sources)))
      results.append(ClaimCitationResult(claim, cited[index], supporting, judgment.reasoning))
    return tuple(results)

  def _assessment(
    self,
    sources: tuple[CitedSource, ...],
    results: tuple[ClaimCitationResult, ...],
    counts: dict[str, int],
    usage: dict[str, Any],
    raw_output: dict[str, Any],
    *,
    citation_scope: str | None = None,
  ) -> ClaimAssessment:
    counts = {**counts, 'citation_supported_claims': sum(result.supported for result in results)}
    metadata = self._metadata(sources, counts)
    if citation_scope is not None:
      metadata['citation_scope'] = citation_scope
    metadata['claim_results'] = [_claim_result(sources, result) for result in results]
    return ClaimAssessment(
      passed=tuple(result.supported for result in results),
      metadata=metadata,
      usage=usage,
      raw_output=raw_output,
      note=_note(sources),
    )

  def _metadata(self, sources: Sequence[CitedSource], counts: dict[str, int]) -> dict[str, Any]:
    not_found = [source.citation for source in sources if not source.found]
    metadata: dict[str, Any] = {
      'claim_source': self._claim_source.name,
      'counts': {**counts, 'citations': len(sources), 'citations_not_found': len(not_found)},
    }
    if not_found:
      metadata['citations_not_found'] = not_found
    return metadata


def _note(sources: Sequence[CitedSource]) -> str:
  """What the reasoning adds about the citations that support nothing."""
  if not sources:
    return ' The answer cites no source.'
  not_found = sum(not source.found for source in sources)
  return f' {not_found} of {len(sources)} citations match no retrieved item.' if not_found else ''


def _claim_result(sources: Sequence[CitedSource], result: ClaimCitationResult) -> dict[str, Any]:
  entry: dict[str, Any] = {'claim': result.claim.text}
  if result.claim.subtype is not None:
    entry['subtype'] = result.claim.subtype
  entry.update(
    {
      'supported': result.supported,
      'cited_citations': (
        None if result.cited_sources is None else [sources[number - 1].citation for number in result.cited_sources]
      ),
      'supporting_citations': [sources[number - 1].citation for number in result.supporting_sources],
      'reasoning': result.reasoning,
    }
  )
  return entry
