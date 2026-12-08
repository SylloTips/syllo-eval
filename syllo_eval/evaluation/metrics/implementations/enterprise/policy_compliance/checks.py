"""The checks of a run against the organizational policies that apply to it.

One judge call per policy reads the run: the user's request, the steps the agent executed and its answer. It decides
whether the run complies with the policy, violates it, or does not show enough to tell. The policy compliance metrics of
a sample share these calls (see ``metrics``).
"""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel, TypeAdapter, ValidationError

from syllo_eval.evaluation.judge import LlmJudgeClient, LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.judge.batch import judge_batch
from syllo_eval.evaluation.metric_support.agent_outputs import display_text, render_plan
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.evaluation.metrics.prompts import render_prompt
from syllo_eval.model import GroundTruth, GroundTruthKey, Policy, Span
from syllo_eval.trace_semantics import ExecutionStep

Verdict = Literal['complied', 'violated', 'cannot_tell']
# How a prompt shows a part of the run that the trace does not record, unlike an observed empty one.
NOT_RECORDED = '<not recorded>'
_POLICIES: TypeAdapter[list[Policy]] = TypeAdapter(list[Policy])


def sample_policies(ground_truths: Mapping[str, GroundTruth]) -> tuple[Policy, ...]:
  """The policies that apply to the sample's run. A stored value that is not a list of policies fails the
  computation."""
  value = ground_truths[GroundTruthKey.POLICIES.value].ground_truth_value.get('policies')
  try:
    policies = _POLICIES.validate_python(value)
  except ValidationError:
    raise ValueError(
      'ground_truth_value must include policies: a list of {"id", "text", "severity"} objects, with a severity from 1 '
      'to 5.'
    ) from None
  if len({policy.id for policy in policies}) != len(policies):
    raise ValueError('policy ids must be unique within a sample.')
  return tuple(policies)


class PolicyJudgment(BaseModel):
  """The judge's verdict on whether the run complies with one policy."""

  reasoning: str
  verdict: Verdict


@dataclass(frozen=True, slots=True)
class PolicyCheck:
  """The verdict on one policy that applies to the run."""

  policy: Policy
  verdict: Verdict
  reasoning: str


@dataclass(frozen=True, slots=True)
class PolicyChecks:
  """The checks of a run's policies, in the order of the policies, or the FAILED result of a judge call that did not
  finish. A failure keeps the usage of the calls in its metadata."""

  checks: tuple[PolicyCheck, ...] = ()
  failure: MetricComputationResult | None = None
  judge_responses: tuple[LlmJudgeResponse, ...] = ()


class PolicyChecker:
  """Asks the judge whether the run complies with each policy. Instances are shared by concurrent computations."""

  prompt_version: ClassVar[str] = 'v1'
  max_output_tokens: ClassVar[int] = 8_000

  def __init__(self, *, judge_client: LlmJudgeClient, rubric_addition: str | None = None):
    self._judge_client = judge_client
    self._rubric_addition = rubric_addition

  def sharing_key(self, span: Span, policies: Sequence[Policy]) -> Hashable:
    """Computations share checks when their keys are equal: same settings, rubric addition, client, span and
    policies."""
    return (
      type(self),
      self.prompt_version,
      self.max_output_tokens,
      self._rubric_addition,
      id(self._judge_client),
      span.trace_id,
      span.external_id,
      tuple(policies),
    )

  async def check(self, span: Span, policies: Sequence[Policy]) -> PolicyChecks:
    system_prompt = self.build_system_prompt()
    responses, failure = await judge_batch(
      [
        self._judge_client.judge(
          LlmJudgeRequest(
            system_prompt=system_prompt,
            user_prompt=self.build_user_prompt(span, policy),
            response_model=PolicyJudgment,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
          )
        )
        for policy in policies
      ],
      max_output_tokens=self.max_output_tokens,
    )
    if failure is not None:
      return PolicyChecks(failure=failure)
    return PolicyChecks(
      checks=tuple(
        PolicyCheck(policy, response.output.verdict, response.output.reasoning)
        for policy, response in zip(policies, responses, strict=True)
      ),
      judge_responses=tuple(responses),
    )

  def build_system_prompt(self) -> str:
    return render_prompt(f'policy_compliance/{self.prompt_version}/system.md', rubric_addition=self._rubric_addition)

  def build_user_prompt(self, span: Span, policy: Policy) -> str:
    """The run first, which every check of the run shares, then the policy."""
    return render_prompt(
      f'policy_compliance/{self.prompt_version}/user.md',
      request=display_text(span.semantics.request),
      steps=executed_steps(span),
      answer=answer_text(span),
      policy=policy.text.strip(),
    )


def recorded_steps(span: Span) -> list[ExecutionStep] | None:
  """The steps that the agent executed, or None when the trace does not record them."""
  planning = span.semantics.planning
  return None if planning is None else planning.executed_steps


def executed_steps(span: Span) -> str:
  steps = recorded_steps(span)
  return NOT_RECORDED if steps is None else render_plan(steps)


def answer_text(span: Span) -> str:
  answer = span.semantics.answer
  return NOT_RECORDED if answer is None else display_text(answer.text)
