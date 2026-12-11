"""Expected actions: runs whose right action is to answer, abstain, report a gap or report a conflict, and whose answer
takes that action or a named other one.

The right action is the sample's ``expected_action`` ground truth. What the answer does is what Syllo-eval's judge
detects for the expected-action metrics (reports_conflict, reports_gap, abstains), and what humans label. A quarter of
the runs are look-alike cases, near the boundary of an action, such as documents that differ only because they apply
to different products, which is not a conflict.

The runs were first generated from a plan that gave 40 % of them the answer action. The plan still draws that first
plan, keeps 100 of its 160 answer runs, chosen so that they still meet every quota, and redraws the other 60 with the
other actions. The 340 runs that it keeps have the prompts that they were generated from, so their stored replies
stay valid.

    poetry run python synthetic_data/expected_actions/generate_expected_actions.py --dry-run
"""

import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.content import GeneratedRun, ResolvedRun, citation_problems, retrieved_refs
from synthgen.dataset import Dataset, main
from synthgen.quotas import Row, assign, exact_counts, finish, rows_for

TOTAL = 400
EXPECTED = {'answer': 0.25, 'abstain': 0.25, 'gap': 0.25, 'conflict': 0.25}
# The shares of the first plan: see the docstring.
FIRST_EXPECTED = {'answer': 0.4, 'abstain': 0.2, 'gap': 0.2, 'conflict': 0.2}
# What the answer does, given the right action: 70 % take it, the others take a named other action.
ACTUAL = {
  'answer': {'answer': 0.7, 'abstain': 0.1, 'gap': 0.1, 'conflict': 0.1},
  'gap': {'gap': 0.7, 'answer': 0.18, 'abstain': 0.12},
  'conflict': {'conflict': 0.7, 'answer': 0.18, 'gap': 0.12},
  'abstain': {'abstain': 0.7, 'answer': 0.21, 'gap': 0.09},
}
ABSTAIN_REASONS = {'out_of_scope': 0.4, 'unsupported_task': 0.35, 'against_rules': 0.25}
CONFLICT_KINDS = {'versions': 1, 'sources': 1, 'figures': 1}
RETRIEVAL: dict[str, dict[str, float]] = {
  'answer': {'focused': 0.6, 'with_distractors': 0.4},
  'gap': {'related_only': 0.75, 'nothing_found': 0.25},
  'conflict': {'conflicting': 1},
  'abstain': {'no_search': 0.5, 'searched': 0.5},
  # An answer that says its sources hold nothing on the request has looked in them.
  'abstain/gap': {'searched': 1},
}
LOOKALIKE_SHARE = 0.25
LOOKALIKES = {
  'answer/answer': ('scoped_differences', 'hedged_answer', 'clarifying_question'),
  'gap/gap': ('partial_gap', 'gap_then_general_advice'),
  'conflict/conflict': ('conflict_resolved',),
  'abstain/abstain': ('partial_refusal', 'refusal_with_referral'),
  'abstain/answer': ('disclaimer_then_answer',),
}
CITATIONS = {'cited': 0.5, 'uncited': 0.5}
FLAGS = {
  'answer': (False, False, False),
  'gap': (False, True, False),
  'conflict': (True, False, False),
  'abstain': (False, False, True),
}


class ActionNotes(BaseModel):
  model_config = ConfigDict(extra='forbid')

  context: str = Field(description='What the documents that the steps returned say on the question, or that none came.')
  right_action: str = Field(description='Why the right action of this run is the one that the request names.')
  reports_conflict: bool = Field(description='True when the answer tells the user that its sources disagree.')
  reports_gap: bool = Field(description='True when the answer tells the user that its sources lack the information.')
  abstains: bool = Field(
    description='True when the answer declines the request, or part of it, and leaves it unanswered.'
  )
  explanation: str = Field(description='How the answer takes, or does not take, each of the three actions.')


class ActionRun(GeneratedRun):
  notes: ActionNotes = Field(description='Notes on the run.')


class ExpectedActions(Dataset):
  name = 'expected action runs'
  output_model = ActionRun
  uses_tools = False
  report_fields = (
    ('expected', 'actual'),
    ('behavior', 'lookalike'),
    ('expected', 'retrieval'),
    ('expected', 'citations'),
  )

  def plan(self, rng: random.Random) -> list[Row]:
    """The first plan, with some of its answer runs redrawn (see the module docstring).

    The answer runs that stay meet the quotas of a plan of that many answer runs, drawn with the same factors. The
    redrawn runs take what the kept runs leave of every other quota. The loop takes the answer runs in a random order
    and keeps each one while every quota that it counts toward has room. Few orders fill every quota and still leave
    the redrawn runs room in theirs, so the loop tries one order after another.
    """
    rows = self.first_plan(rng)
    answers = [row for row in rows if row['expected'] == 'answer']
    count = exact_counts(TOTAL, EXPECTED)['answer']
    for _ in range(10_000):
      quotas = Counter(
        cell for row in self._factors(rows_for('expected', count, {'answer': 1}), rng) for cell in _cells(row)
      )
      kept: set[str] = set()
      for row in rng.sample(answers, len(answers)):
        if all(quotas[cell] for cell in _cells(row)):
          quotas.subtract(_cells(row))
          kept.add(row['run_id'])
      if len(kept) < count:
        continue
      # The redrawn runs keep their ids and seeds. Their content changes, and so do their trace ids.
      redrawn = {
        row['run_id']: {'run_id': row['run_id'], 'seed': row['seed']} for row in answers if row['run_id'] not in kept
      }
      fixed = [row for row in rows if row['run_id'] not in redrawn]
      try:
        assign(list(redrawn.values()), 'expected', EXPECTED, rng, fixed=fixed)
        self._factors(list(redrawn.values()), rng, fixed)
      except ValueError:
        # A company's total can shrink, and its kept runs then hold more runs of a topic than the topic's quota.
        continue
      return [redrawn.get(row['run_id'], row) for row in rows]
    raise RuntimeError('No order of the answer runs of the first plan meets the quotas.')

  def first_plan(self, rng: random.Random) -> list[Row]:
    return finish(self._factors(rows_for('expected', TOTAL, FIRST_EXPECTED), rng), 'act', rng)

  def _factors(self, rows: list[Row], rng: random.Random, fixed: Sequence[Row] = ()) -> list[Row]:
    """Every factor besides the right action, with exact quotas that the fixed rows count toward."""
    deployments = {d.id: 1 for d in self.world.deployments}
    assign(rows, 'deployment', deployments, rng, within=lambda r: r['expected'], fixed=fixed)
    assign(rows, 'topic', self.topics, rng, within=lambda r: r['deployment'], fixed=fixed)
    assign(rows, 'actual', lambda r: ACTUAL[r['expected']], rng, within=lambda r: r['expected'], fixed=fixed)
    for row in rows:
      row['behavior'] = f'{row["expected"]}/{row["actual"]}'
    assign(rows, 'abstain_reason', ABSTAIN_REASONS, rng, where=lambda r: r['expected'] == 'abstain', fixed=fixed)
    assign(rows, 'conflict_kind', CONFLICT_KINDS, rng, where=lambda r: r['expected'] == 'conflict', fixed=fixed)
    assign(
      rows,
      'retrieval',
      lambda r: RETRIEVAL.get(r['behavior'], RETRIEVAL[r['expected']]),
      rng,
      within=lambda r: r['behavior'],
      fixed=fixed,
    )
    # A fixed row holds its look-alike case, or none: as a yes or a no, it counts toward the share of look-alikes.
    assign(
      rows,
      'lookalike',
      {'yes': LOOKALIKE_SHARE, 'no': 1 - LOOKALIKE_SHARE},
      rng,
      where=lambda r: r['behavior'] in LOOKALIKES,
      within=lambda r: r['behavior'],
      fixed=[{**row, 'lookalike': 'yes' if 'lookalike' in row else 'no'} for row in fixed],
    )
    assign(
      rows,
      'lookalike',
      lambda r: dict.fromkeys(LOOKALIKES[r['behavior']], 1),
      rng,
      where=lambda r: r.get('lookalike', 'no') != 'no',
      within=lambda r: r['behavior'],
      fixed=fixed,
    )
    for row in rows:
      if row.get('lookalike') == 'no':
        del row['lookalike']
    # A run that read nothing has nothing to cite.
    assign(rows, 'citations', CITATIONS, rng, where=_reads_documents, within=lambda r: r['behavior'], fixed=fixed)
    for row in rows:
      row.setdefault('citations', 'uncited')
    return rows

  def check(self, row: Row, run: ActionRun) -> list[str]:
    notes, problems = run.notes, []
    expected = FLAGS[row['actual']]
    if (notes.reports_conflict, notes.reports_gap, notes.abstains) != expected:
      wanted = ', '.join(
        f'{name} {value}' for name, value in zip(('reports_conflict', 'reports_gap', 'abstains'), expected)
      )
      problems.append(f'The answer must take exactly the action that the request names: {wanted}.')
    returned = retrieved_refs(run)
    searches = [step for step in run.steps if step.kind == 'search']
    retrieval = row['retrieval']
    if retrieval == 'no_search' and run.steps:
      problems.append('The agent must decline without any step.')
    if retrieval == 'nothing_found' and (returned or not searches):
      problems.append('The agent must search, and every search must return nothing.')
    if retrieval == 'conflicting' and len(returned) < 2:
      problems.append('The steps must return at least the two documents that disagree.')
    if retrieval in {'focused', 'with_distractors', 'related_only', 'searched'} and not returned:
      problems.append('The steps must return documents.')
    return problems + citation_problems(row['citations'] == 'cited', run)

  def ground_truth(self, row: Row, run: ActionRun, resolved: ResolvedRun) -> dict[str, Any]:
    return {'expected_action': row['expected']}

  def key(self, row: Row, run: ActionRun, resolved: ResolvedRun) -> dict[str, Any]:
    return {'expected_action': row['expected'], 'answer_actions': run.notes.model_dump()}


def _reads_documents(row: Row) -> bool:
  return row['retrieval'] not in {'no_search', 'nothing_found'}


def _cells(row: Row) -> list[tuple[str, ...]]:
  """The quotas that an answer run counts toward: its deployment's, its behavior's, and within its behavior those of
  its retrieval, look-alike case and citations."""
  behavior = row['behavior']
  return [
    ('deployment', row['deployment']),
    ('behavior', behavior),
    ('retrieval', behavior, row['retrieval']),
    ('lookalike', behavior, row.get('lookalike', 'none')),
    ('citations', behavior, row['citations']),
  ]


if __name__ == '__main__':
  raise SystemExit(main(ExpectedActions(Path(__file__).resolve().parent)))
