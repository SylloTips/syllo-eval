"""Regression and improvement: a production version and a new version of one agent answer the same question, and
exactly one of the two answers is correct.

Syllo-eval scores both runs with its answer correctness metric, against the expected answer of the dataset, and its run
comparison counts each question as a win, a loss or a tie for the new version; people say which answer is more
correct, accurate or overall better. The plan fixes which version answers correctly and, within each label, how the
incorrect answer fails, how visible the failure is, how the correct answer relates to the expected one and which
answer is longer.

    poetry run python synthetic_data/regression_improvement/generate_regression_improvement.py --dry-run
"""

import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.content import (
  ANY_REF,
  LEAKS,
  MARKER,
  WORD,
  GeneratedDocument,
  GeneratedRun,
  ResolvedRun,
  RunPart,
  runs_of,
)
from synthgen.dataset import Dataset, main
from synthgen.quotas import Row, assign, finish, rows_for

TOTAL = 100
# Which version gives the correct answer: the reference (production) or the candidate (the new version).
LABELS = {'reference': 0.5, 'candidate': 0.5}
FAILURES = {'partial': 12, 'wrong_detail': 12, 'competing': 8, 'hedge': 8, 'wrong_decline': 10}
SUBTLETIES = {'subtle': 1, 'clear': 1}
FORMS = {'close': 1, 'reworded': 1, 'extended': 1}
LONGER = {'correct': 1, 'incorrect': 1}
SHOWN_FIRST = {'reference': 1, 'candidate': 1}
EXPECTED_WORDS = (15, 120)
# The longer answer has at least this many times the words of the other.
LONGER_RATIO = 1.15


class AccuracyNotes(BaseModel):
  model_config = ConfigDict(extra='forbid')

  needed: list[str] = Field(
    description='The information of the expected answer that answering the question needs, one item each, as short '
    'statements.'
  )
  reference_correct: bool = Field(
    description='True when the reference answer conveys every needed item, contradicts nothing in the expected answer, '
    'gives no other answer besides it, commits to it and does not decline.'
  )
  candidate_correct: bool = Field(description='The same, for the candidate answer.')
  failure: str = Field(
    description='What makes the incorrect answer incorrect, in one or two sentences: the needed item that it misses or '
    'the detail that it gets wrong.'
  )


class AccuracyPair(BaseModel):
  model_config = ConfigDict(extra='forbid')

  question: str = Field(description="The user's message, as the user typed it: the same in both runs.")
  documents: list[GeneratedDocument] = Field(
    description='The documents that the steps of either run return, and any that an answer cites without the agent '
    'having read it. Write each once: both runs share them, under the same reference.'
  )
  expected_answer: str = Field(
    description='The answer that a subject-matter expert of the company gives to the question from the documents: '
    'everything that the question needs, plainly and briefly, without citations or greetings.'
  )
  reference: RunPart = Field(description='The run of the agent version in production.')
  candidate: RunPart = Field(description='The run of the new version of the same agent, on the same question.')
  notes: AccuracyNotes = Field(description='Notes: the needed information, and which answer is correct.')


class RegressionImprovement(Dataset):
  name = 'regression and improvement runs'
  output_model = AccuracyPair
  uses_tools = False
  report_fields = (
    ('label',),
    ('label', 'failure'),
    ('label', 'subtlety'),
    ('label', 'correct_form'),
    ('label', 'longer'),
    ('label', 'shown_first'),
  )

  def plan(self, rng: random.Random) -> list[Row]:
    rows = rows_for('label', TOTAL, LABELS)
    assign(rows, 'deployment', {d.id: 1 for d in self.world.deployments}, rng, within=lambda r: r['label'])
    assign(rows, 'topic', self.topics, rng, within=lambda r: r['deployment'])
    assign(rows, 'failure', FAILURES, rng, within=lambda r: r['label'])
    # A decline is plain to see, so only the other failures can be subtle.
    assign(
      rows,
      'subtlety',
      SUBTLETIES,
      rng,
      where=lambda r: r['failure'] != 'wrong_decline',
      within=lambda r: (r['label'], r['failure']),
    )
    assign(rows, 'correct_form', FORMS, rng, within=lambda r: r['label'])
    assign(rows, 'longer', LONGER, rng, within=lambda r: (r['label'], r['failure']))
    # The order in which annotators see the two answers; the prompt does not use it.
    assign(rows, 'shown_first', SHOWN_FIRST, rng, within=lambda r: r['label'])
    return finish(rows, 'reg', rng)

  def runs(self, output: Any) -> dict[str, GeneratedRun]:
    assert isinstance(output, AccuracyPair)
    return runs_of(output.question, output.documents, {'reference': output.reference, 'candidate': output.candidate})

  def check(self, row: Row, pair: AccuracyPair) -> list[str]:
    problems = []
    correct = row['label']
    incorrect = 'candidate' if correct == 'reference' else 'reference'
    marks = {'reference': pair.notes.reference_correct, 'candidate': pair.notes.candidate_correct}
    if not marks[correct] or marks[incorrect]:
      problems.append(f'The {correct} answer must be correct and the {incorrect} answer incorrect.')
    if not pair.notes.needed or not all(item.strip() for item in pair.notes.needed):
      problems.append('List in the notes each piece of information that the question needs.')
    expected = pair.expected_answer
    low, high = EXPECTED_WORDS
    if not low <= len(WORD.findall(expected)) <= high:
      problems.append(f'The expected answer must run {low} to {high} words.')
    if MARKER.search(expected) or ANY_REF.search(expected):
      problems.append('The expected answer cites nothing: no markers and no references.')
    problems += [f'The expected answer must not mention "{leak}".' for leak in LEAKS if leak in expected.lower()]
    answers = {'reference': pair.reference.answer, 'candidate': pair.candidate.answer}
    if _words(answers[correct]) == _words(expected):
      problems.append("The correct answer is the agent's own reply, not a copy of the expected answer.")
    longer, shorter = (correct, incorrect) if row['longer'] == 'correct' else (incorrect, correct)
    words = {name: len(_words(answer)) for name, answer in answers.items()}
    if words[longer] < LONGER_RATIO * words[shorter]:
      problems.append(
        f'The {longer} answer must be clearly longer than the {shorter} one; they have {words[longer]} and '
        f'{words[shorter]} words.'
      )
    return problems

  def ground_truth(self, row: Row, pair: AccuracyPair, resolved: ResolvedRun) -> dict[str, Any]:
    return {'ground_truth_output': pair.expected_answer.strip()}

  def key(self, row: Row, pair: AccuracyPair, resolved: ResolvedRun) -> dict[str, Any]:
    return {
      'label': row['label'],
      # As Syllo-eval's run comparison counts it for the candidate: a win when its answer is the better one.
      'outcome': 'win' if row['label'] == 'candidate' else 'loss',
      'shown_first': row['shown_first'],
      'notes': pair.notes.model_dump(),
    }


def _words(text: str) -> list[str]:
  return WORD.findall(text.lower())


if __name__ == '__main__':
  raise SystemExit(main(RegressionImprovement(Path(__file__).resolve().parent)))
