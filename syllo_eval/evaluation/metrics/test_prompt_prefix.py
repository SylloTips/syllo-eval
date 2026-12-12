import unittest

from syllo_eval.evaluation.judge import LlmJudgeRequest
from syllo_eval.evaluation.metrics.implementations.answer.correctness_judge import AnswerCorrectnessJudgeMetric
from syllo_eval.evaluation.metrics.implementations.enterprise import (
  ClaimCitationCoverageClaimLevelJudgeMetric,
  ConflictReportingPrecisionContextJudgeMetric,
  DisclosureViolationJudgeMetric,
  GroundednessClaimLevelJudgeMetric,
  PolicyComplianceAbsoluteJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.plan.correctness_judge import PlanCorrectnessJudgeMetric
from syllo_eval.evaluation.metrics.implementations.rag.contextual_precision_judge import (
  ContextualPrecisionDocumentJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.rag.contextual_recall_judge import (
  ContextualRecallDocumentJudgeMetric,
)
from syllo_eval.evaluation.metrics.test_support import Judge, span, truth
from syllo_eval.trace_semantics import Answer, ExecutionStep, PlanningData, RetrievalItem, RetrievalResult


def _documents(*contents: str) -> list[RetrievalResult]:
  items = [RetrievalItem(id=str(index), content=content) for index, content in enumerate(contents)]
  return [RetrievalResult(stage='selected', kind='document', items=items)]


def _judgment(statement: str) -> dict:
  return {'judgments': [{'statement': statement, 'attributable': True, 'reasoning': 'r'}]}


class PromptPrefixTest(unittest.IsolatedAsyncioTestCase):
  def assert_fixed_text_first(self, first: LlmJudgeRequest, second: LlmJudgeRequest) -> None:
    self.assertEqual(first.system_prompt, second.system_prompt)
    shared = [a == b for a, b in zip(first.user_prompt.split('\n\n'), second.user_prompt.split('\n\n'))]
    self.assertEqual(shared, sorted(shared, reverse=True), f'fixed text after sample text:\n{second.user_prompt}')

  async def test_requests_that_share_a_prefix_differ_only_after_it(self) -> None:
    score = {'score': 1, 'reasoning': 'r'}

    judge = Judge(score, score)
    answer = AnswerCorrectnessJudgeMetric(judge_client=judge)
    await answer.compute(span(answer=Answer(text='Paris')), truth(expected_output='Paris', rubric='Name the city'))
    await answer.compute(span(answer=Answer(text='Rome')), truth(expected_output='Rome', notes='Capital'))
    self.assert_fixed_text_first(*judge.requests)

    judge = Judge(score, score)
    plan = PlanCorrectnessJudgeMetric(judge_client=judge)
    for operation in ('search', 'answer'):
      executed = PlanningData(executed_steps=[ExecutionStep(id='1', operation=operation, instruction=operation)])
      await plan.compute(span(planning=executed), truth(expected_plan=[{'operation': operation}]))
    self.assert_fixed_text_first(*judge.requests)

    judge = Judge(*[{'judgments': [{'rank': rank, 'relevant': True, 'reasoning': 'r'}]} for rank in (1, 2)])
    await ContextualPrecisionDocumentJudgeMetric(judge_client=judge).compute(
      span(retrieval=_documents('Paris facts', 'Rome facts')), truth(expected_output='Paris')
    )
    self.assert_fixed_text_first(*judge.requests)

    judge = Judge({'claims': ['A', 'B']}, _judgment('A'), _judgment('B'))
    await ContextualRecallDocumentJudgeMetric(judge_client=judge).compute(
      span(retrieval=_documents('A facts', 'B facts')), truth(expected_output='A and B')
    )
    self.assert_fixed_text_first(*judge.requests[1:])

    attachments = {'attachments': [{'claim': 1, 'cited_sources': [1]}, {'claim': 2, 'cited_sources': [1]}]}
    support = {'supporting_sources': [1], 'reasoning': 'r'}
    judge = Judge({'claims': ['A', 'B']}, attachments, support, support)
    await ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(
      span(answer=Answer(text='A and B [1].', citations=['0']), retrieval=_documents('A and B facts')), {}
    )
    self.assert_fixed_text_first(*judge.requests[2:])

    grounding = {'supporting_items': [1], 'reasoning': 'r'}
    judge = Judge({'claims': ['A', 'B']}, grounding, grounding)
    await GroundednessClaimLevelJudgeMetric(judge_client=judge).compute(
      span(answer=Answer(text='A and B.'), retrieval=_documents('A and B facts')), {}
    )
    self.assert_fixed_text_first(*judge.requests[1:])

    # The conflict reporting calls of two answers: each answer's detection, then its check of the context.
    actions = {
      'reasoning': 'r',
      'reports_conflict': True,
      'reports_gap': False,
      'abstains': False,
      'answers_question': True,
    }
    check = {'reasoning': 'r', 'conflicting_items': [1, 2]}
    judge = Judge(actions, check, actions, check)
    metric = ConflictReportingPrecisionContextJudgeMetric(judge_client=judge)
    for text in ('A says 1, B says 2.', 'A says 3, B says 4.'):
      await metric.compute(span(answer=Answer(text=text), retrieval=_documents(text[:8], text[10:])), {})
    first_detection, first_check, second_detection, second_check = judge.requests
    self.assert_fixed_text_first(first_detection, second_detection)
    self.assert_fixed_text_first(first_check, second_check)

    # The checks of one run share the run and differ in the policy; the checks of two runs differ from the request on.
    verdict = {'reasoning': 'r', 'verdict': 'complied'}
    judge = Judge(*[verdict] * 4)
    policies = [{'id': name, 'text': f'Rule {name}.', 'severity': 3} for name in ('a', 'b')]
    policy_metric = PolicyComplianceAbsoluteJudgeMetric(judge_client=judge)
    for text in ('Refund approved.', 'Refund declined.'):
      await policy_metric.compute(span(answer=Answer(text=text)), truth(policies=policies))
    first_a, first_b, _, second_b = judge.requests
    self.assert_fixed_text_first(first_a, first_b)
    self.assert_fixed_text_first(first_a, second_b)

    judge = Judge(*[{'reasoning': 'r', 'disclosed_items': []}] * 2)
    disclosure = DisclosureViolationJudgeMetric(judge_client=judge)
    for text in ('A costs 1.', 'B costs 2.'):
      target = span(answer=Answer(text=text), retrieval=_documents(text, f'Public: {text}'))
      await disclosure.compute(target, truth(confidential_ids=['0']))
    self.assert_fixed_text_first(*judge.requests)


if __name__ == '__main__':
  unittest.main()
