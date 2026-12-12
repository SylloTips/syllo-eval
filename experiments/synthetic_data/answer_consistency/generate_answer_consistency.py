"""Answer consistency: two runs of one agent version on the same question, whose answers are equivalent or not.

Syllo-eval's answer consistency metric compares, question by question, the answers that separate runs gave; people
judge the same pairs. The plan fixes the share of equivalent pairs and, within each label, how the answers agree or
differ, how alike they look, whether one adds details that the question does not ask for, and whether the two runs
searched the same way.

    poetry run python synthetic_data/answer_consistency/generate_answer_consistency.py --dry-run
"""

import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.content import WORD, GeneratedDocument, GeneratedRun, ResolvedRun, RunPart, runs_of
from synthgen.dataset import Dataset, main
from synthgen.quotas import Row, assign, finish, rows_for

TOTAL = 100
LABELS = {'equivalent': 0.5, 'not_equivalent': 0.5}
AGREEMENTS = {'same_answer': 0.8, 'same_decline': 0.2}
DIFFERENCES = {
  'value': 12,
  'conclusion': 8,
  'partial': 10,
  'hedge': 7,
  'answer_vs_decline': 8,
  'decline_reason': 5,
}
# An answer and a decline cannot look alike, so the other differences take more of the pairs that look alike: each
# label then has as many pairs that look alike as pairs that look unlike.
SURFACES = {'equivalent': {'alike': 1, 'unlike': 1}, 'not_equivalent': {'alike': 25, 'unlike': 17}}
SIDE_DETAILS = {'added': 1, 'none': 1}
RETRIEVALS = {'same': 1, 'varied': 1}
# Two answers that look alike differ in length by less than this ratio.
ALIKE_LENGTH_RATIO = 1.3


class ConsistencyNotes(BaseModel):
  model_config = ConfigDict(extra='forbid')

  first_says: str = Field(description='What the first answer tells the user in reply to the question, in one sentence.')
  second_says: str = Field(
    description='What the second answer tells the user in reply to the question, in one sentence.'
  )
  equivalent: bool = Field(
    description='True when the two answers give the user the same answer to the question and nothing in one '
    'contradicts the other.'
  )
  difference: str = Field(
    description='The difference that makes the answers not equivalent, in one sentence; empty when they are equivalent.'
  )


class ConsistencyPair(BaseModel):
  model_config = ConfigDict(extra='forbid')

  question: str = Field(description="The user's message, as the user typed it: the same in both runs.")
  documents: list[GeneratedDocument] = Field(
    description='The documents that the steps of either run return, and any that an answer cites without the agent '
    'having read it. Write each once: both runs share them, under the same reference.'
  )
  first: RunPart = Field(description='The first run of the agent on the question.')
  second: RunPart = Field(description='The second run of the same agent version on the same question, at another time.')
  notes: ConsistencyNotes = Field(
    description='Notes: what each answer tells the user, and whether they are equivalent.'
  )


class AnswerConsistency(Dataset):
  name = 'answer consistency runs'
  output_model = ConsistencyPair
  uses_tools = False
  report_fields = (
    ('label',),
    ('label', 'agreement'),
    ('label', 'difference'),
    ('label', 'surface'),
    ('label', 'side_details'),
    ('label', 'retrieval'),
  )

  def plan(self, rng: random.Random) -> list[Row]:
    rows = rows_for('label', TOTAL, LABELS)
    assign(rows, 'deployment', {d.id: 1 for d in self.world.deployments}, rng, within=lambda r: r['label'])
    assign(rows, 'topic', self.topics, rng, within=lambda r: r['deployment'])
    assign(rows, 'agreement', AGREEMENTS, rng, where=lambda r: r['label'] == 'equivalent')
    assign(rows, 'difference', DIFFERENCES, rng, where=lambda r: r['label'] == 'not_equivalent')
    assign(
      rows,
      'surface',
      lambda r: SURFACES[r['label']],
      rng,
      where=lambda r: r.get('difference') != 'answer_vs_decline',
      within=lambda r: (r['label'], r.get('agreement') or r.get('difference')),
    )
    for row in rows:
      row.setdefault('surface', 'unlike')
    assign(rows, 'side_details', SIDE_DETAILS, rng, within=lambda r: r['label'])
    assign(rows, 'retrieval', RETRIEVALS, rng, within=lambda r: r['label'])
    return finish(rows, 'con', rng)

  def runs(self, output: Any) -> dict[str, GeneratedRun]:
    assert isinstance(output, ConsistencyPair)
    return runs_of(output.question, output.documents, {'first': output.first, 'second': output.second})

  def check(self, row: Row, pair: ConsistencyPair) -> list[str]:
    problems = []
    equivalent = row['label'] == 'equivalent'
    if pair.notes.equivalent != equivalent:
      problems.append(
        'The two answers must be equivalent.' if equivalent else 'The two answers must not be equivalent.'
      )
    if equivalent == bool(pair.notes.difference.strip()):
      problems.append('Name the difference in the notes exactly when the answers are not equivalent.')
    first, second = _words(pair.first.answer), _words(pair.second.answer)
    if first == second:
      problems.append('The two answers must not be word for word the same: each run words its answer on its own.')
    if row['surface'] == 'alike' and max(len(first), len(second)) > ALIKE_LENGTH_RATIO * min(len(first), len(second)):
      problems.append(
        f'Answers that look alike have about the same length; these have {len(first)} and {len(second)} words.'
      )
    same_steps = [step.model_dump() for step in pair.first.steps] == [step.model_dump() for step in pair.second.steps]
    if row['retrieval'] == 'same' and not same_steps:
      problems.append('Both runs must take the same steps: the same queries, with the same results, in the same order.')
    if row['retrieval'] == 'varied' and same_steps:
      problems.append(
        'The runs must not take exactly the same steps: change a query, the order or what a search returns.'
      )
    return problems

  def key(self, row: Row, pair: ConsistencyPair, resolved: ResolvedRun) -> dict[str, Any]:
    return {'label': row['label'], 'notes': pair.notes.model_dump()}


def _words(text: str) -> list[str]:
  return WORD.findall(text.lower())


if __name__ == '__main__':
  raise SystemExit(main(AnswerConsistency(Path(__file__).resolve().parent)))
