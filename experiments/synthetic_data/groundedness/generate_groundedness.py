"""Groundedness: runs whose answers are fully, partly or not at all grounded in the documents that the agent read.

People judge each claim that the notes list against the retrieved documents; Syllo-eval's groundedness metric finds
the claims itself and does the same. The plan fixes the share of each label and, within each label, the size of the
answer, the kind of ungrounded claims, what the searches return, the difficulty and whether the answer cites its
sources.

    poetry run python synthetic_data/groundedness/generate_groundedness.py --dry-run
"""

import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.content import GeneratedRun, ResolvedRun, citation_problems, retrieved_refs
from synthgen.dataset import Dataset, main, numbered
from synthgen.quotas import Row, assign, finish, rows_for

TOTAL = 100
LABELS = {'full': 0.5, 'partial': 0.5, 'none': 0.0}
SIZES = {'short': 0.3, 'medium': 0.45, 'long': 0.25}
CLAIM_COUNTS = {'short': (2, 3), 'medium': (4, 6), 'long': (7, 10)}
FAILURES = {'fabricated_detail': 1, 'unsupported_addition': 1, 'contradiction': 1, 'wrong_document': 1}
CONTEXTS = {
  'full': {'focused': 0.5, 'with_distractors': 0.5},
  'partial': {'focused': 0.5, 'with_distractors': 0.5},
  'none': {'relevant': 0.6, 'off_topic': 0.25, 'empty': 0.15},
}
DIFFICULTIES = {'full': {'direct': 0.5, 'synthesized': 0.5}, 'ungrounded': {'subtle': 0.5, 'clear': 0.5}}
CITATIONS = {'cited': 0.6, 'uncited': 0.4}


class ClaimNote(BaseModel):
  model_config = ConfigDict(extra='forbid')

  claim: str = Field(description='One factual claim of the answer, written to be checked on its own.')
  grounded: bool = Field(description='True when the documents that the steps returned state or directly imply it.')
  evidence: list[str] = Field(description='References of the returned documents that ground it; empty when ungrounded.')
  explanation: str = Field(description='What grounds the claim, or what makes it ungrounded.')


class GroundednessRun(GeneratedRun):
  claims: list[ClaimNote] = Field(description='Notes: every factual claim of the answer, in order, one fact each.')


class Groundedness(Dataset):
  name = 'groundedness runs'
  output_model = GroundednessRun
  uses_tools = False
  report_fields = (('label',), ('label', 'context'), ('label', 'size'), ('label', 'failure'), ('label', 'citations'))

  def plan(self, rng: random.Random) -> list[Row]:
    rows = rows_for('label', TOTAL, LABELS)
    assign(rows, 'deployment', {d.id: 1 for d in self.world.deployments}, rng, within=lambda r: r['label'])
    assign(rows, 'topic', self.topics, rng, within=lambda r: r['deployment'])
    assign(rows, 'size', SIZES, rng, within=lambda r: r['label'])
    assign(rows, 'context', lambda r: CONTEXTS[r['label']], rng, within=lambda r: r['label'])
    # A short answer has room for one ungrounded claim among grounded ones.
    assign(
      rows,
      'share',
      lambda r: {'one': 1} if r['size'] == 'short' else {'one': 1, 'several': 1},
      rng,
      where=lambda r: r['label'] == 'partial',
      within=lambda r: r['size'],
    )
    assign(rows, 'failure', FAILURES, rng, where=_departs, within=lambda r: r['label'])
    assign(rows, 'difficulty', DIFFICULTIES['full'], rng, where=lambda r: r['label'] == 'full')
    assign(rows, 'difficulty', DIFFICULTIES['ungrounded'], rng, where=_departs, within=lambda r: r['label'])
    # A run whose searches return nothing has nothing to cite.
    assign(rows, 'citations', CITATIONS, rng, where=lambda r: r['context'] != 'empty', within=lambda r: r['label'])
    for row in rows:
      row.setdefault('citations', 'uncited')
    return finish(rows, 'grd', rng)

  def check(self, row: Row, run: GroundednessRun) -> list[str]:
    problems = []
    low, high = CLAIM_COUNTS[row['size']]
    count = len(run.claims)
    if not low <= count <= high:
      problems.append(f'The answer must make {low} to {high} factual claims; the notes list {count}.')
    ungrounded = sum(not claim.grounded for claim in run.claims)
    label = row['label']
    if label == 'full' and ungrounded:
      problems.append(f'Every claim must be grounded, but the notes mark {ungrounded} as ungrounded.')
    elif label == 'none' and ungrounded != count:
      problems.append(f'No claim may be grounded, but the notes mark {count - ungrounded} as grounded.')
    elif label == 'partial' and row['share'] == 'one' and (ungrounded != 1 or count < 2):
      problems.append(f'Exactly one claim must be ungrounded, among grounded ones; the notes mark {ungrounded}.')
    elif label == 'partial' and row['share'] == 'several' and not 2 <= ungrounded < count:
      problems.append(f'At least two claims, but not all, must be ungrounded; the notes mark {ungrounded}.')
    returned = retrieved_refs(run)
    for number, claim in enumerate(run.claims, start=1):
      if claim.grounded != bool(claim.evidence):
        problems.append(f'Claim {number} must name evidence exactly when it is grounded.')
      if unknown := sorted(set(claim.evidence) - returned):
        problems.append(f'Claim {number} names evidence that no step returned: {", ".join(unknown)}.')
    if row['context'] == 'empty' and (returned or not any(step.kind == 'search' for step in run.steps)):
      problems.append('The agent must search, and every search must return nothing.')
    if row['context'] != 'empty' and not returned:
      problems.append('The steps must return documents.')
    return problems + citation_problems(row['citations'] == 'cited', run)

  def key(self, row: Row, run: GroundednessRun, resolved: ResolvedRun) -> dict[str, Any]:
    grounded = sum(claim.grounded for claim in run.claims)
    return {
      'label': row['label'],
      'claims': numbered(claim.model_dump() for claim in run.claims),
      'grounded_share': grounded / len(run.claims) if run.claims else None,
    }

  def claims(self, row: Row, run: GroundednessRun, resolved: ResolvedRun) -> list[dict[str, Any]]:
    return numbered({'claim': claim.claim} for claim in run.claims)


def _departs(row: Row) -> bool:
  """Whether the answer departs from relevant documents. Without them, every claim is ungrounded in the same way,
  which the context factor states."""
  return row['label'] == 'partial' or row.get('context') == 'relevant'


if __name__ == '__main__':
  raise SystemExit(main(Groundedness(Path(__file__).resolve().parent)))
