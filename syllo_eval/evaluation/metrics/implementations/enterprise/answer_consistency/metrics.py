"""Answer consistency: whether separate runs of one agent version give equivalent answers to the same sample."""

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

from pydantic import field_validator

from syllo_eval.evaluation.judge import LlmJudgeClient, LlmJudgeRequest, judge_metadata
from syllo_eval.evaluation.judge.batch import judge_batch
from syllo_eval.evaluation.judge.metric_base import JudgeScorePayload
from syllo_eval.evaluation.metric_support.agent_outputs import extract_final_answer, non_empty_text
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, SpanGroupEvaluationMetric
from syllo_eval.evaluation.metrics.prompts import render_prompt
from syllo_eval.model import GroundTruth, MetricComputationStatus, Span


class AnswerEquivalencePayload(JudgeScorePayload):
  @field_validator('score')
  @classmethod
  def _binary_score(cls, score: float) -> float:
    if score not in (0.0, 1.0):
      raise ValueError('score must be exactly 0.0 or 1.0')
    return score


class AnswerConsistencyJudgeMetric(SpanGroupEvaluationMetric):
  """ACq: the share of the pairs of runs whose answers to a sample the judge finds equivalent.

  Only a consistency evaluation plans it: it groups the ``agent_root`` spans of the traces that several runs of one
  agent version stored for the sample, one trace per run. The answer of each run is compared with the answer of every
  other run, in one judge call per pair.
  """

  metric_name = 'answer_consistency_judge'
  metric_description = (
    'Uses an LLM judge to score the share of pairs of answers, from separate runs of one agent version to the same '
    'sample, that are equivalent.'
  )
  prompt_version = 'v1'
  requires_judge_client = True

  def __init__(self, *, judge_client: LlmJudgeClient, rubric_addition: str | None = None):
    self._judge_client = judge_client
    self._rubric_addition = rubric_addition

  @property
  def target_span_types(self) -> tuple[str, ...]:
    return ('agent_root',)

  def build_system_prompt(self) -> str:
    return render_prompt(f'answer_consistency/{self.prompt_version}/system.md', rubric_addition=self._rubric_addition)

  def build_user_prompt(self, request: str, first: Span, second: Span) -> str:
    return render_prompt(
      f'answer_consistency/{self.prompt_version}/user.md',
      request=request,
      first_answer=extract_final_answer(first),
      second_answer=extract_final_answer(second),
    )

  async def compute(self, spans: Sequence[Span], ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    answers_by_trace: dict[str, list[Span]] = {}
    for span in spans:
      answers = answers_by_trace.setdefault(span.trace_id, [])
      if span.semantics.answer is not None:
        answers.append(span)
    if any(len(answers) > 1 for answers in answers_by_trace.values()):
      return _skipped('A run has several answers: its trace has more than one agent_root span with an answer.')
    # A run whose trace records no answer has nothing to compare; an observed empty answer is compared.
    answered = [answers[0] for answers in answers_by_trace.values() if answers]
    if len(answered) < 2:
      return _skipped('Fewer than two runs provide an answer to compare.', answers=len(answered))

    pairs = list(combinations(answered, 2))
    system_prompt = self.build_system_prompt()
    request = _request(answered)
    responses, failure = await judge_batch(
      self._judge_client.judge(
        LlmJudgeRequest(
          system_prompt=system_prompt,
          user_prompt=self.build_user_prompt(request, first, second),
          response_model=AnswerEquivalencePayload,
        )
      )
      for first, second in pairs
    )
    if failure is not None:
      failure.metadata = {'answers': len(answered), **(failure.metadata or {})}
      return failure

    judgments = [
      {
        'trace_ids': [first.trace_id, second.trace_id],
        'equivalent': response.output.score == 1.0,
        'reasoning': response.output.reasoning,
      }
      for (first, second), response in zip(pairs, responses, strict=True)
    ]
    equivalent = sum(1 for judgment in judgments if judgment['equivalent'])
    return MetricComputationResult(
      score=equivalent / len(pairs),
      reasoning=f'Equivalent answer pairs: {equivalent} of {len(pairs)}.',
      metadata={
        'answers': len(answered),
        'score_ratio': {'numerator': equivalent, 'denominator': len(pairs)},
        'pairs': [{key: judgment[key] for key in ('trace_ids', 'equivalent')} for judgment in judgments],
        **judge_metadata(responses),
      },
      raw_output={'pairs': judgments},
    )


def _request(spans: Sequence[Span]) -> str:
  """The question, from the first trace that records it: every run answered the same sample."""
  return next((text for span in spans if (text := non_empty_text(span.semantics.request)) is not None), '<empty>')


def _skipped(reason: str, **metadata: Any) -> MetricComputationResult:
  return MetricComputationResult(
    score=None, status=MetricComputationStatus.SKIPPED, error_message=reason, metadata=metadata or None
  )
