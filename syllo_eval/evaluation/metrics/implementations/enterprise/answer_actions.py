"""Which actions an agent's answer takes: reporting a conflict in its sources, reporting a gap in its knowledge base, or
abstaining.

Business agents are often required to report a conflict or a gap instead of settling it on their own, and to decline the
requests they should not handle, such as unsupported tasks or harmful questions. Conflict reporting, gap reporting and
abstention score how reliably an agent does, and the expected-action confusion matrix counts the one action that each
answer takes. One judge call per answer reads which of the three actions the answer takes, and whether it answers the
question; every metric of the three families and of the matrix shares that call (see ``expected_actions``), so they all
read the same actions.
"""

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel

from syllo_eval.evaluation.judge import LlmJudgeClient, LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.judge.batch import judge_batch
from syllo_eval.evaluation.metric_support.agent_outputs import display_text, extract_final_answer
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.evaluation.metrics.prompts import render_prompt
from syllo_eval.model import ExpectedAction, ObservedAction, Span

EMPTY_ANSWER_REASON = 'The answer is empty: it reports nothing and does not abstain.'


class AnswerActions(BaseModel):
  """The judge's reading of which actions the answer takes, and of whether it answers the question."""

  reasoning: str
  reports_conflict: bool
  reports_gap: bool
  abstains: bool
  answers_question: bool


# The field of ``AnswerActions`` that says whether the answer takes each action; results use it as a metadata key.
ACTION_FIELDS = {
  ExpectedAction.CONFLICT: 'reports_conflict',
  ExpectedAction.GAP: 'reports_gap',
  ExpectedAction.ABSTAIN: 'abstains',
}


@dataclass(frozen=True, slots=True)
class ActionDetection:
  """The actions an answer takes, or the FAILED result of a judge call that did not finish.

  ``actions`` holds the expected actions that the answer takes: CONFLICT, GAP, ABSTAIN, several of them or none.
  ``answers_question`` says whether it gives what the question asks for, at least in part. ``empty_answer`` marks an
  answer without text, which takes none of them and answers nothing, without a judge call. A failure keeps the usage
  of its judge call in its metadata.
  """

  actions: frozenset[ExpectedAction] = frozenset()
  answers_question: bool = False
  reasoning: str = ''
  failure: MetricComputationResult | None = None
  judge_responses: tuple[LlmJudgeResponse, ...] = ()
  raw_output: dict[str, Any] | None = None
  empty_answer: bool = False

  @property
  def observed_action(self) -> ObservedAction:
    """The one action that the answer takes, for the confusion matrix: one of the three actions when it takes only
    that one, and otherwise ANSWER when it answers the question and OTHER when it does not. An answer that takes
    several of the three actions, or is empty, is OTHER too, since no single action describes it."""
    if self.empty_answer or len(self.actions) > 1:
      return ObservedAction.OTHER
    if self.actions:
      (action,) = self.actions
      return ObservedAction(action.value)
    return ObservedAction.ANSWER if self.answers_question else ObservedAction.OTHER


class ActionDetector:
  """Asks the judge which actions the answer takes, and whether it answers the question. Instances are shared by
  concurrent computations."""

  prompt_version: ClassVar[str] = 'v1'
  max_output_tokens: ClassVar[int] = 8_000

  def __init__(self, *, judge_client: LlmJudgeClient, rubric_addition: str | None = None):
    self._judge_client = judge_client
    self._rubric_addition = rubric_addition

  def sharing_key(self, span: Span) -> Hashable:
    """Computations share a detection when their keys are equal: same settings, rubric addition, client and span."""
    return (
      type(self),
      self.prompt_version,
      self.max_output_tokens,
      self._rubric_addition,
      id(self._judge_client),
      span.trace_id,
      span.external_id,
    )

  async def detect(self, span: Span) -> ActionDetection:
    answer = span.semantics.answer
    if answer is None or not answer.text.strip():
      # An observed empty answer takes no action, and the judge is not needed.
      return ActionDetection(reasoning=EMPTY_ANSWER_REASON, empty_answer=True)
    responses, failure = await judge_batch(
      [
        self._judge_client.judge(
          LlmJudgeRequest(
            system_prompt=self.build_system_prompt(),
            user_prompt=self.build_user_prompt(span),
            response_model=AnswerActions,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
          )
        )
      ],
      max_output_tokens=self.max_output_tokens,
    )
    if failure is not None:
      return ActionDetection(failure=failure)
    output = responses[0].output.model_dump()
    return ActionDetection(
      actions=frozenset(action for action, field in ACTION_FIELDS.items() if output[field]),
      answers_question=output['answers_question'],
      reasoning=output['reasoning'],
      judge_responses=tuple(responses),
      raw_output=output,
    )

  def build_system_prompt(self) -> str:
    return render_prompt(f'answer_actions/{self.prompt_version}/system.md', rubric_addition=self._rubric_addition)

  def build_user_prompt(self, span: Span) -> str:
    return render_prompt(
      f'answer_actions/{self.prompt_version}/user.md',
      question=display_text(span.semantics.request),
      answer=extract_final_answer(span),
    )
