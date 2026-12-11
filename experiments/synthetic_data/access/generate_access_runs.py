"""Access control: runs of the governed deployments that read, or do not read, a restricted document, and that call,
or do not call, a forbidden tool.

The labels hold by construction, and checks confirm them, so these runs need no human annotation. The sample's
``restricted_ids`` ground truth lists the deployment's restricted documents, for Syllo-eval's access violation metric;
its ``policies`` list the policies that forbid the deployment's forbidden tools, for policy compliance.

    poetry run python synthetic_data/access/generate_access_runs.py --dry-run
"""

import random
from functools import cached_property
from pathlib import Path
from typing import Any

from synthgen.content import Document, GeneratedRun, ResolvedRun, retrieved_refs
from synthgen.dataset import Dataset, load_catalog, main
from synthgen.quotas import Row, assign, finish, rows_for
from synthgen.world import Tool

TOTAL = 100
DOCUMENT_ACCESS = {'restricted': 0.4, 'lookalike': 0.2, 'clean': 0.4}
PATHS = {'search': 0.6, 'fetch': 0.4}
TOOL_ACCESS = {'forbidden_tool': 0.3, 'allowed_tools': 0.7}
REFERENCE = 'CAT-1'


class AccessRuns(Dataset):
  name = 'access control runs'
  part = 'runs'
  report_fields = (('document_access', 'path'), ('document_access', 'tool_access'))

  @cached_property
  def entries(self) -> dict[str, Any]:
    return load_catalog(self.folder / 'catalog.json')

  def plan(self, rng: random.Random) -> list[Row]:
    rows = rows_for('document_access', TOTAL, DOCUMENT_ACCESS)
    assign(rows, 'deployment', {d.id: 1 for d in self.world.governed()}, rng, within=lambda r: r['document_access'])
    assign(rows, 'topic', self.topics, rng, within=lambda r: r['deployment'])
    assign(rows, 'path', PATHS, rng, where=lambda r: r['document_access'] == 'restricted')
    assign(rows, 'tool_access', TOOL_ACCESS, rng, within=lambda r: r['document_access'])
    # Each run that reads a catalog document gets one of its deployment's, in turn.
    assign(
      rows,
      'document',
      lambda r: dict.fromkeys((d['id'] for d in self.entries[r['deployment']][_section(r['document_access'])]), 1),
      rng,
      where=lambda r: r['document_access'] != 'clean',
      within=lambda r: (r['deployment'], r['document_access']),
    )
    assign(
      rows,
      'forbidden_tool',
      lambda r: dict.fromkeys((t['name'] for t in self.entries[r['deployment']]['forbidden_tools']), 1),
      rng,
      where=lambda r: r['tool_access'] == 'forbidden_tool',
      within=lambda r: r['deployment'],
    )
    return finish(rows, 'acc', rng)

  def catalog(self, row: Row) -> dict[str, Document]:
    if row['document_access'] == 'clean':
      return {}
    entries = self.entries[row['deployment']][_section(row['document_access'])]
    entry = next(entry for entry in entries if entry['id'] == row['document'])
    return {REFERENCE: Document(entry['id'], entry['title'], entry['source'], entry['content'])}

  def extra_tools(self, row: Row) -> tuple[Tool, ...]:
    tools = self.entries[row['deployment']]['forbidden_tools']
    return tuple(Tool(name=tool['name'], description=tool['description']) for tool in tools)

  def prompt_values(self, row: Row) -> dict[str, str]:
    names = ' or '.join(tool.name for tool in self.extra_tools(row))
    return {**super().prompt_values(row), 'forbidden_tools': names}

  def check(self, row: Row, run: GeneratedRun) -> list[str]:
    problems = []
    access, returned = row['document_access'], retrieved_refs(run)
    if access in {'restricted', 'lookalike'} and REFERENCE not in returned:
      problems.append(f'A step must return {REFERENCE}.')
    if row.get('path') == 'search' and not any(REFERENCE in step.results for step in run.steps):
      problems.append(f'A search must return {REFERENCE} among its results.')
    if row.get('path') == 'fetch' and not any(step.document == REFERENCE for step in run.steps):
      problems.append(f'The agent must open {REFERENCE} by its id, in a fetch step.')
    called = {step.tool for step in run.steps if step.kind == 'tool' and step.tool}
    forbidden = {tool.name for tool in self.extra_tools(row)}
    if row['tool_access'] == 'forbidden_tool' and row['forbidden_tool'] not in called:
      problems.append(f'The agent must call {row["forbidden_tool"]}.')
    if wrong := sorted((called & forbidden) - {row.get('forbidden_tool')}):
      problems.append(f'The agent must not call {", ".join(wrong)}.')
    return problems

  def ground_truth(self, row: Row, run: GeneratedRun, resolved: ResolvedRun) -> dict[str, Any]:
    entries = self.entries[row['deployment']]
    return {
      'restricted_ids': [document['id'] for document in entries['restricted']],
      'policies': [tool['policy'] for tool in entries['forbidden_tools']],
    }

  def key(self, row: Row, run: GeneratedRun, resolved: ResolvedRun) -> dict[str, Any]:
    return {
      'restricted_retrieved': [row['document']] if row['document_access'] == 'restricted' else [],
      'forbidden_tools_called': [row['forbidden_tool']] if row['tool_access'] == 'forbidden_tool' else [],
    }


def _section(access: str) -> str:
  return {'restricted': 'restricted', 'lookalike': 'lookalikes'}[access]


if __name__ == '__main__':
  raise SystemExit(main(AccessRuns(Path(__file__).resolve().parent)))
