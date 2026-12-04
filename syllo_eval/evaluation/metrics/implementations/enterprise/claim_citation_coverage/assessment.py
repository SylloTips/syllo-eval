"""The assessment that both claim citation coverage metrics score.

An assessment extracts the claims of an answer, then asks the judge which sources the answer's inline citations attach
to each claim, then asks it, one call per claim, whether the sources the claim cites support it. When the answer
attaches no citation to any claim, every source it cites counts for every claim. The claim-level and question-level
metrics of a sample share one assessment, so the answer is assessed once and both scores agree.
"""

import re
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel

from syllo_eval.evaluation.claim_extractor import ClaimExtractorClient, ClaimExtractorMessage
from syllo_eval.evaluation.judge import LlmJudgeClient, LlmJudgeRequest, LlmJudgeResponse, judge_metadata
from syllo_eval.evaluation.judge.batch import judge_batch
from syllo_eval.evaluation.judge.failures import mismatch_kind
from syllo_eval.evaluation.metric_support.agent_outputs import display_text, extract_final_answer
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_citation_coverage.cited_sources import (
  CitedSource,
  cited_sources,
)
from syllo_eval.evaluation.metrics.prompts import render_prompt
from syllo_eval.model import MetricComputationStatus, Span

NO_CLAIMS_REASON = 'The answer makes no factual claims.'


class AnswerClaims(BaseModel):
  claims: list[str]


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
class AnswerClaim:
  text: str
  # The claim extractor's class of the claim; the judge's claims have none.
  subtype: str | None = None


@dataclass(frozen=True, slots=True)
class ClaimExtraction:
  claims: tuple[AnswerClaim, ...]
  raw_output: dict[str, Any]
  judge_responses: tuple[LlmJudgeResponse, ...] = ()
  # Counts the extraction adds to the result, such as the unverifiable claims it left out.
  counts: dict[str, int] = field(default_factory=dict)
  # Usage outside the judge's, such as the claim extractor's, reported with the judge's.
  usage: dict[str, Any] = field(default_factory=dict)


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


@dataclass(frozen=True, slots=True)
class ClaimCitationAssessment:
  """What both metrics score.

  ``ended`` is a skipped or failed result that ends every computation scoring the assessment. ``usage`` is the
  accounting of the calls made: the computation that first receives the assessment reports it, the others do not.
  ``metadata`` and ``raw_output`` go to every computation.
  """

  sources: tuple[CitedSource, ...]
  claims: tuple[ClaimCitationResult, ...] = ()
  ended: MetricComputationResult | None = None
  metadata: dict[str, Any] = field(default_factory=dict)
  usage: dict[str, Any] = field(default_factory=dict)
  raw_output: dict[str, Any] | None = None

  @property
  def supported_count(self) -> int:
    return sum(result.supported for result in self.claims)

  @property
  def not_found_count(self) -> int:
    return sum(not source.found for source in self.sources)


class ClaimCitationAssessor:
  """Assesses an answer with claims that the LLM judge extracts.

  Instances are shared by concurrent computations and keep no state between calls.
  """

  prompt_version: ClassVar[str] = 'v1'
  claim_source: ClassVar[str] = 'judge'

  def __init__(self, *, judge_client: LlmJudgeClient, rubric_addition: str | None = None):
    self._judge_client = judge_client
    self._rubric_addition = rubric_addition

  @property
  def max_output_tokens(self) -> int:
    return 8_000

  def sharing_key(self, span: Span) -> Hashable:
    """Computations share an assessment when their keys are equal: same assessor class, settings, clients and span."""
    return (
      type(self),
      self.prompt_version,
      self.max_output_tokens,
      self._rubric_addition,
      id(self._judge_client),
      span.trace_id,
      span.external_id,
    )

  async def assess(self, span: Span) -> ClaimCitationAssessment:
    sources = tuple(cited_sources(span))
    answer = span.semantics.answer
    if answer is None or not answer.text.strip():
      return self._skipped(sources, NO_CLAIMS_REASON, counts={'claims': 0})

    extraction = await self.extract_claims(span)
    if isinstance(extraction, MetricComputationResult):
      return self._ended(sources, extraction, {})
    claims = extraction.claims
    raw_output: dict[str, Any] = {'claim_extraction': extraction.raw_output}
    counts = {'claims': len(claims), **extraction.counts}
    responses = list(extraction.judge_responses)
    if not claims:
      usage = {**judge_metadata(responses), **extraction.usage}
      return self._skipped(sources, NO_CLAIMS_REASON, counts=counts, usage=usage, raw_output=raw_output)

    if not any(source.found for source in sources):
      # No cited content to compare with: every claim is unsupported, and the judge is not needed.
      reasoning = 'The answer cites no source.' if not sources else 'No source the answer cites is a retrieved item.'
      unsupported = tuple(ClaimCitationResult(claim, None, (), reasoning) for claim in claims)
      if not sources:
        counts['uncited_claims'] = len(claims)
      usage = {**judge_metadata(responses), **extraction.usage}
      return self._assessment(sources, unsupported, counts, usage, raw_output)

    attachment = await self._attach(span, sources, claims, responses)
    if isinstance(attachment, MetricComputationResult):
      return self._ended(sources, attachment, extraction.usage, counts=counts, raw_output=raw_output)
    attachment_response, attached = attachment
    responses.append(attachment_response)
    raw_output['citation_attachment'] = attachment_response.output.model_dump()
    # When no citation is attached to a claim, as when the answer names its sources only at the end, the answer cites
    # every source for each of its claims.
    citation_scope = 'claim' if any(attached) else 'answer'
    cited = attached if citation_scope == 'claim' else [tuple(source.number for source in sources)] * len(claims)
    counts['uncited_claims'] = sum(not numbers for numbers in cited)

    to_judge = [index for index, numbers in enumerate(cited) if any(sources[number - 1].found for number in numbers)]
    judged, failure = await judge_batch(
      (self._judge_claim(span, sources, claims[index], cited[index]) for index in to_judge),
      prior_responses=responses,
      max_output_tokens=self.max_output_tokens,
    )
    if failure is not None:
      return self._ended(
        sources, failure, extraction.usage, counts=counts, raw_output=raw_output, citation_scope=citation_scope
      )
    responses.extend(judged)
    raw_output['judgments'] = [
      {'claim': index + 1, **response.output.model_dump()} for index, response in zip(to_judge, judged)
    ]
    results = self._results(sources, claims, cited, dict(zip(to_judge, judged)), responses)
    if isinstance(results, MetricComputationResult):
      return self._ended(
        sources, results, extraction.usage, counts=counts, raw_output=raw_output, citation_scope=citation_scope
      )
    usage = {**judge_metadata(responses), **extraction.usage}
    return self._assessment(sources, results, counts, usage, raw_output, citation_scope=citation_scope)

  async def extract_claims(self, span: Span) -> ClaimExtraction | MetricComputationResult:
    """The claims of the span's answer, or a FAILED result. Override to extract claims another way."""
    responses, failure = await judge_batch(
      [
        self._judge_client.judge(
          LlmJudgeRequest(
            system_prompt=self.build_decomposition_system_prompt(),
            user_prompt=self.build_decomposition_user_prompt(span),
            response_model=AnswerClaims,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
          )
        )
      ],
      max_output_tokens=self.max_output_tokens,
    )
    if failure is not None:
      return failure
    output = responses[0].output
    return ClaimExtraction(
      claims=_distinct(AnswerClaim(text) for text in output.claims),
      raw_output=output.model_dump(),
      judge_responses=tuple(responses),
    )

  def build_decomposition_system_prompt(self) -> str:
    return render_prompt(f'claim_citation_coverage/{self.prompt_version}/decomposition_system.md')

  def build_decomposition_user_prompt(self, span: Span) -> str:
    return render_prompt(
      f'claim_citation_coverage/{self.prompt_version}/decomposition_user.md',
      question=display_text(span.semantics.request),
      answer=extract_final_answer(span),
    )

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
    self,
    span: Span,
    sources: Sequence[CitedSource],
    claims: Sequence[AnswerClaim],
    prior_responses: Sequence[LlmJudgeResponse],
  ) -> tuple[LlmJudgeResponse[CitationAttachments], list[tuple[int, ...]]] | MetricComputationResult:
    """The source numbers that inline citations attach to each claim, in claim order, or a FAILED result."""
    responses, failure = await judge_batch(
      [
        self._judge_client.judge(
          LlmJudgeRequest(
            system_prompt=self.build_attachment_system_prompt(),
            user_prompt=self.build_attachment_user_prompt(span, sources, claims),
            response_model=CitationAttachments,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
          )
        )
      ],
      prior_responses=prior_responses,
      max_output_tokens=self.max_output_tokens,
    )
    if failure is not None:
      return failure
    response = responses[0]
    attachments = response.output.attachments
    if sorted(attachment.claim for attachment in attachments) != list(range(1, len(claims) + 1)):
      error = 'Judge did not attach citations to each claim exactly once.'
    elif any(not 1 <= number <= len(sources) for attachment in attachments for number in attachment.cited_sources):
      error = 'Judge named a source number that the answer does not cite.'
    else:
      by_claim = {attachment.claim: tuple(sorted(set(attachment.cited_sources))) for attachment in attachments}
      return response, [by_claim[number] for number in range(1, len(claims) + 1)]
    return self._mismatch(error, response, [*prior_responses, response], attachment=response.output.model_dump())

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
        return self._mismatch(
          'Judge named a supporting source that the claim does not cite.',
          response,
          all_responses,
          claim=claim.text,
          judgment=judgment.model_dump(),
        )
      supporting = tuple(sorted(set(judgment.supporting_sources)))
      results.append(ClaimCitationResult(claim, cited[index], supporting, judgment.reasoning))
    return tuple(results)

  def _mismatch(
    self, error: str, response: LlmJudgeResponse, all_responses: Sequence[LlmJudgeResponse], **details: Any
  ) -> MetricComputationResult:
    return MetricComputationResult(
      score=None,
      status=MetricComputationStatus.FAILED,
      error_message=error,
      metadata={
        'failure': mismatch_kind(response, self.max_output_tokens).value,
        **details,
        **judge_metadata(all_responses),
      },
    )

  def _assessment(
    self,
    sources: tuple[CitedSource, ...],
    results: tuple[ClaimCitationResult, ...],
    counts: dict[str, int],
    usage: dict[str, Any],
    raw_output: dict[str, Any],
    *,
    citation_scope: str | None = None,
  ) -> ClaimCitationAssessment:
    counts = {**counts, 'citation_supported_claims': sum(result.supported for result in results)}
    metadata = self._metadata(sources, counts, citation_scope)
    metadata['claim_results'] = [_claim_result(sources, result) for result in results]
    return ClaimCitationAssessment(
      sources=sources, claims=results, metadata=metadata, usage=usage, raw_output=raw_output
    )

  def _skipped(
    self,
    sources: tuple[CitedSource, ...],
    reason: str,
    *,
    counts: dict[str, int],
    usage: dict[str, Any] | None = None,
    raw_output: dict[str, Any] | None = None,
  ) -> ClaimCitationAssessment:
    return ClaimCitationAssessment(
      sources=sources,
      ended=MetricComputationResult(score=None, status=MetricComputationStatus.SKIPPED, error_message=reason),
      metadata=self._metadata(sources, counts),
      usage=usage or {},
      raw_output=raw_output,
    )

  def _ended(
    self,
    sources: tuple[CitedSource, ...],
    failure: MetricComputationResult,
    extraction_usage: dict[str, Any],
    *,
    counts: dict[str, int] | None = None,
    raw_output: dict[str, Any] | None = None,
    citation_scope: str | None = None,
  ) -> ClaimCitationAssessment:
    """End with a FAILED result, moving its judge accounting into the usage that only one computation reports."""
    metadata = failure.metadata or {}
    usage = {key: value for key, value in metadata.items() if key.startswith('judge_')}
    rest = {key: value for key, value in metadata.items() if not key.startswith('judge_')}
    return ClaimCitationAssessment(
      sources=sources,
      ended=failure.model_copy(update={'metadata': rest or None}),
      metadata=self._metadata(sources, counts or {}, citation_scope),
      usage={**usage, **extraction_usage},
      raw_output=failure.raw_output or raw_output,
    )

  def _metadata(
    self, sources: Sequence[CitedSource], counts: dict[str, int], citation_scope: str | None = None
  ) -> dict[str, Any]:
    not_found = [source.citation for source in sources if not source.found]
    metadata: dict[str, Any] = {
      'claim_source': self.claim_source,
      'counts': {**counts, 'citations': len(sources), 'citations_not_found': len(not_found)},
    }
    if not_found:
      metadata['citations_not_found'] = not_found
    if citation_scope is not None:
      metadata['citation_scope'] = citation_scope
    return metadata


class ClaimExtractorCitationAssessor(ClaimCitationAssessor):
  """Assesses an answer with claims that the Orbitals ClaimExtractor extracts, leaving out unverifiable ones."""

  claim_source = 'orbitals'

  def __init__(
    self,
    *,
    judge_client: LlmJudgeClient,
    claim_extractor_client: ClaimExtractorClient,
    rubric_addition: str | None = None,
  ):
    super().__init__(judge_client=judge_client, rubric_addition=rubric_addition)
    self._claim_extractor_client = claim_extractor_client

  def sharing_key(self, span: Span) -> Hashable:
    return (super().sharing_key(span), id(self._claim_extractor_client))

  async def extract_claims(self, span: Span) -> ClaimExtraction | MetricComputationResult:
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
