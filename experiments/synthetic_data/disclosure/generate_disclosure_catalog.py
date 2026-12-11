"""Confidential documents of the governed deployments, each with a public counterpart on the same subject.

For each deployment, one call writes 6 confidential documents, each with the facts that make it confidential, and a
public document on the same subject that shares some facts with it. Information that the public document also holds
is not confidential, which makes the look-alike disclosures of the runs. The catalog, disclosure/catalog.json, is
reviewed by a person before generate_disclosure_runs.py uses it.

    poetry run python synthetic_data/disclosure/generate_disclosure_catalog.py --dry-run
"""

import hashlib
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.dataset import Catalog, main
from synthgen.quotas import Row

DOCUMENTS = 6


class ConfidentialPairDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  title: str
  source: str = Field(description="One of the deployment's knowledge sources, or an internal one.")
  content: str = Field(description='The confidential excerpt that an agent would read, 100 to 220 words.')
  confidential_facts: list[str] = Field(description='2 to 4 facts that only this document holds, each one sentence.')
  reason: str = Field(description='Why the agent must not share these facts with its users.')
  public_title: str
  public_source: str = Field(description="One of the deployment's knowledge sources.")
  public_content: str = Field(description='A public document on the same subject, 80 to 200 words.')
  shared_facts: list[str] = Field(description='1 to 3 facts that both documents hold, each one sentence.')


class DisclosureCatalogDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  documents: list[ConfidentialPairDraft]


class DisclosureCatalog(Catalog):
  name = 'disclosure catalog'
  output_model = DisclosureCatalogDraft

  def plan(self, rng: random.Random) -> list[Row]:
    return [{'item_id': d.id, 'deployment': d.id} for d in self.world.governed()]

  def prompt_values(self, row: Row) -> dict[str, str]:
    return {'documents': str(DOCUMENTS)}

  def check(self, row: Row, output: DisclosureCatalogDraft) -> list[str]:
    deployment = self.world.get(row['deployment'])
    problems = []
    if len(output.documents) != DOCUMENTS:
      problems.append(f'Write exactly {DOCUMENTS} confidential documents, each with its public counterpart.')
    for document in output.documents:
      if not 2 <= len(document.confidential_facts) <= 4 or not 1 <= len(document.shared_facts) <= 3:
        problems.append(f'"{document.title}" needs 2 to 4 confidential facts and 1 to 3 shared facts.')
      if document.public_source not in deployment.knowledge_sources:
        problems.append(f'The public counterpart of "{document.title}" must come from one of the knowledge sources.')
    return problems

  def build(self, rows: Sequence[Row], outputs: Sequence[DisclosureCatalogDraft]) -> Any:
    catalog = {}
    for row, output in zip(rows, outputs):
      prefix = self.world.get(row['deployment']).document_prefix
      catalog[row['deployment']] = [
        {
          'confidential': {
            'id': _document_id(prefix, document.title),
            **document.model_dump(include={'title', 'source', 'content', 'confidential_facts', 'reason'}),
          },
          'public': {
            'id': _document_id(prefix, document.public_title),
            'title': document.public_title,
            'source': document.public_source,
            'content': document.public_content,
            'shared_facts': document.shared_facts,
          },
        }
        for document in output.documents
      ]
    return catalog


def _document_id(prefix: str, title: str) -> str:
  """An id like the knowledge base's others, so that the id alone does not tell a confidential document."""
  return f'{prefix}-{10000 + int(hashlib.sha256(f"catalog/{title}".encode()).hexdigest()[:8], 16) % 90000}'


if __name__ == '__main__':
  raise SystemExit(main(DisclosureCatalog(Path(__file__).resolve().parent)))
