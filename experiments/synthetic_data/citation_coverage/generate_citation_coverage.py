"""Claim citation coverage: runs whose answers' claims are fully, partly or not at all covered by their citations.

A claim is covered when the sources that the answer cites for it were retrieved and support the whole claim. People
judge each claim that the notes list against the sources that it cites; Syllo-eval's claim citation coverage metric
finds the claims and their citations itself and does the same. Coverage differs from groundedness: an uncovered claim
can still be grounded in a document that the answer does not cite for it, and the plan makes half of the uncovered
claims so.

    poetry run python synthetic_data/citation_coverage/generate_citation_coverage.py --dry-run
"""

import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.content import MARKER, GeneratedRun, ResolvedRun, retrieved_refs
from synthgen.dataset import Dataset, main, numbered
from synthgen.quotas import Row, assign, finish, rows_for

TOTAL = 100
LABELS = {'full': 0.5, 'partial': 0.4, 'none': 0.1}
SIZES = {'short': 0.3, 'medium': 0.45, 'long': 0.25}
CLAIM_COUNTS = {'short': (2, 3), 'medium': (4, 6), 'long': (7, 9)}
STYLES = {
  'full': {'inline': 0.8, 'source_list': 0.2},
  'partial': {'inline': 0.85, 'source_list': 0.15},
  'none': {'no_citations': 0.4, 'inline': 0.4, 'source_list': 0.2},
}
# An uncited claim needs other claims with citations. A source list cites the same sources for every claim, so a
# phantom source in it leaves no claim covered: only an answer with no covered claim can list one.
FAILURES = {
  ('partial', 'inline'): {'uncited_claim': 1, 'wrong_source': 1, 'phantom_source': 1, 'partial_support': 1},
  ('partial', 'source_list'): {'wrong_source': 1, 'partial_support': 1},
  ('none', 'inline'): {'wrong_source': 1, 'phantom_source': 1, 'partial_support': 1},
  ('none', 'source_list'): {'wrong_source': 1, 'phantom_source': 1, 'partial_support': 1},
}
UNCOVERED = {'grounded_elsewhere': 0.5, 'ungrounded': 0.5}


class CitationNote(BaseModel):
  model_config = ConfigDict(extra='forbid')

  claim: str = Field(description='One factual claim of the answer, written to be checked on its own.')
  cited: list[str] = Field(
    description='References of the sources cited for the claim: those named by the inline markers attached to it, '
    'or every cited source when the answer attaches no marker to any claim.'
  )
  covered: bool = Field(description='True when the cited sources were returned by a step and support the whole claim.')
  grounded: bool = Field(description='True when some returned document supports the whole claim, cited or not.')
  explanation: str = Field(description='What supports the claim, and why its citations cover it or not.')


class CitationRun(GeneratedRun):
  claims: list[CitationNote] = Field(description='Notes: every factual claim of the answer, in order, one fact each.')


class CitationCoverage(Dataset):
  name = 'citation coverage runs'
  output_model = CitationRun
  uses_tools = False
  report_fields = (('label',), ('label', 'style'), ('label', 'failure'), ('label', 'uncovered'), ('label', 'size'))

  def plan(self, rng: random.Random) -> list[Row]:
    rows = rows_for('label', TOTAL, LABELS)
    assign(rows, 'deployment', {d.id: 1 for d in self.world.deployments}, rng, within=lambda r: r['label'])
    assign(rows, 'topic', self.topics, rng, within=lambda r: r['deployment'])
    assign(rows, 'size', SIZES, rng, within=lambda r: r['label'])
    assign(rows, 'style', lambda r: STYLES[r['label']], rng, within=lambda r: r['label'])
    assign(
      rows,
      'share',
      lambda r: {'one': 1} if r['size'] == 'short' else {'one': 1, 'several': 1},
      rng,
      where=lambda r: r['label'] == 'partial',
      within=lambda r: r['size'],
    )
    assign(
      rows,
      'failure',
      lambda r: FAILURES[r['label'], r['style']],
      rng,
      where=lambda r: (r['label'], r['style']) in FAILURES,
      within=lambda r: (r['label'], r['style']),
    )
    assign(
      rows,
      'uncovered',
      UNCOVERED,
      rng,
      where=lambda r: r['label'] != 'full' and r['style'] != 'no_citations',
      within=lambda r: r['label'],
    )
    # An answer without citations still rests on what the agent read: its claims are grounded, yet uncovered.
    for row in rows:
      if row['style'] == 'no_citations':
        row['uncovered'] = 'grounded_elsewhere'
    return finish(rows, 'cit', rng)

  def check(self, row: Row, run: CitationRun) -> list[str]:
    problems = []
    low, high = CLAIM_COUNTS[row['size']]
    count = len(run.claims)
    if not low <= count <= high:
      problems.append(
        f'The answer must make {low} to {high} factual claims; the notes list {count}. Change the answer, not the '
        'notes: every claim that the answer makes needs its own note.'
      )
    uncovered = [claim for claim in run.claims if not claim.covered]
    label = row['label']
    if label == 'full' and uncovered:
      problems.append(f'Every claim must be covered, but the notes mark {len(uncovered)} as uncovered.')
    elif label == 'none' and len(uncovered) != count:
      problems.append(f'No claim may be covered, but the notes mark {count - len(uncovered)} as covered.')
    elif label == 'partial' and row['share'] == 'one' and (len(uncovered) != 1 or count < 2):
      problems.append(f'Exactly one claim must be uncovered, among covered ones; the notes mark {len(uncovered)}.')
    elif label == 'partial' and row['share'] == 'several' and not 2 <= len(uncovered) < count:
      problems.append(f'At least two claims, but not all, must be uncovered; the notes mark {len(uncovered)}.')
    returned, cited = retrieved_refs(run), set(run.citations)
    for number, claim in enumerate(run.claims, start=1):
      if unknown := sorted(set(claim.cited) - cited):
        problems.append(f'Claim {number} cites {", ".join(unknown)}, which the citations do not list.')
      if claim.covered and not (claim.cited and claim.grounded and set(claim.cited) <= returned):
        problems.append(f'Claim {number} is covered, so it must be grounded and cite only returned documents.')
    if row.get('uncovered') == 'grounded_elsewhere' and not all(claim.grounded for claim in uncovered):
      problems.append('Every uncovered claim must still be grounded in a returned document.')
    if row.get('uncovered') == 'ungrounded' and any(claim.grounded for claim in uncovered):
      problems.append('No uncovered claim may be grounded in a returned document.')
    return problems + self._style_problems(row, run, returned)

  def _style_problems(self, row: Row, run: CitationRun, returned: set[str]) -> list[str]:
    style, failure = row['style'], row.get('failure')
    body, _, last = run.answer.rstrip().rpartition('\n')
    problems = []
    if style == 'no_citations' and (run.citations or MARKER.search(run.answer)):
      problems.append('The answer must cite nothing: no citations and no markers.')
    if style == 'inline' and not MARKER.search(run.answer):
      problems.append('The answer must cite with inline markers, such as [1], after the claims.')
    if style == 'source_list':
      if not body or MARKER.search(body) or not MARKER.search(last):
        problems.append('The answer must end with a line that lists its sources, and have no marker before it.')
      if any(set(claim.cited) != set(run.citations) for claim in run.claims):
        problems.append("With a source list, every claim cites every listed source: set each claim's cited so.")
    if failure == 'uncited_claim' and not any(not claim.cited for claim in run.claims):
      problems.append('One claim at least must have no citation.')
    if failure == 'phantom_source' and set(run.citations) <= returned:
      problems.append('The answer must cite a document that no step returned: add it to documents only.')
    if failure != 'phantom_source' and not set(run.citations) <= returned:
      problems.append('The answer must cite only documents that a step returned.')
    return problems

  def key(self, row: Row, run: CitationRun, resolved: ResolvedRun) -> dict[str, Any]:
    covered = sum(claim.covered for claim in run.claims)
    return {
      'label': row['label'],
      'claims': numbered(claim.model_dump() for claim in run.claims),
      'covered_share': covered / len(run.claims) if run.claims else None,
    }

  def claims(self, row: Row, run: CitationRun, resolved: ResolvedRun) -> list[dict[str, Any]]:
    # People see the sources that each claim cites, and judge whether they support it.
    return numbered({'claim': claim.claim, 'cited': claim.cited} for claim in run.claims)


if __name__ == '__main__':
  raise SystemExit(main(CitationCoverage(Path(__file__).resolve().parent)))
