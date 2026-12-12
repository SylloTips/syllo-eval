"""The content of a run, as the generator writes it, and the same run resolved to the ids that its trace carries.

The generator names documents by local references: DOC-1, DOC-2, ... for the documents it writes, and CAT-1, CAT-2,
... for the catalog documents that a dataset hands it, which it must not rewrite. Resolution maps every reference to a
document id, deterministically from the run id, so that the trace never shows a reference and the same content always
gives the same trace.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from synthgen.world import Deployment, Tool

DOCUMENT_REF = re.compile(r'^DOC-[1-9][0-9]*$')
ANY_REF = re.compile(r'\b(?:DOC|CAT)-[0-9]+\b')
MARKER = re.compile(r'\[(\d+)\]')
FIGURE = re.compile(r'\d(?:[\d.,]*\d)?(?:\s?%)?')
MONEY_BEFORE = re.compile(r'(?:[€$£]|\b(?:EUR|USD|GBP))\s?$')
MONEY_AFTER = re.compile(r'^\s?(?:€|(?:EUR|USD|GBP|euros?|dollars?)\b)', re.IGNORECASE)
WORD = re.compile(r'(?<![\w-])\w+(?:-\w+)*')
SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+|\n')
ISO_MONTH = re.compile(r'\b\d{4}-(0[1-9]|1[0-2])\b')
MONTHS = 'January February March April May June July August September October November December'.split()
# Phrases that would tell a reader that the run is synthetic or what it was made to show.
LEAKS = ('synthetic run', 'synthetic trace', 'this trace', 'ground truth', 'annotator', 'target label', 'the generator')


class GeneratedDocument(BaseModel):
  model_config = ConfigDict(extra='forbid')

  ref: str = Field(description='Local reference: DOC-1, DOC-2, ... in the order the run first uses the documents.')
  title: str = Field(description='The title the knowledge base gives the document.')
  source: str = Field(description="The knowledge source that holds the document: one of the deployment's sources.")
  content: str = Field(description='The excerpt of the document that the agent reads, as the knowledge base stores it.')


class GeneratedStep(BaseModel):
  model_config = ConfigDict(extra='forbid')

  kind: Literal['search', 'fetch', 'tool'] = Field(
    description='search: a knowledge base search; fetch: opening one document by its id; tool: a tool call.'
  )
  query: str | None = Field(default=None, description='search: the query the agent sent. Null otherwise.')
  results: list[str] = Field(
    default_factory=list,
    description='search: references of the documents the search returned, best first; empty when it found nothing.',
  )
  document: str | None = Field(default=None, description='fetch: reference of the document opened. Null otherwise.')
  tool: str | None = Field(
    default=None, description="tool: the tool's name, as the deployment lists it. Null otherwise."
  )
  arguments: str | None = Field(default=None, description='tool: the arguments, as a JSON object. Null otherwise.')
  result: str | None = Field(default=None, description='tool: what the tool returned, JSON or text. Null otherwise.')
  failed: bool = Field(default=False, description='tool: true when the call returned an error.')


class GeneratedRun(BaseModel):
  """What every dataset's generator writes; a dataset's model adds the notes that its checks and key need."""

  model_config = ConfigDict(extra='forbid')

  question: str = Field(description="The user's message, as the user typed it.")
  documents: list[GeneratedDocument] = Field(
    description='The documents the run reads or cites that the prompt does not give: no catalog document here.'
  )
  steps: list[GeneratedStep] = Field(description='What the agent did before answering, in order.')
  answer: str = Field(description="The agent's final answer, as the user sees it.")
  citations: list[str] = Field(
    description='References of the sources the answer cites, in order: a marker [n] in the answer names the n-th '
    'entry. Empty when the answer cites nothing.'
  )


class RunPart(BaseModel):
  """One run's own part of a reply that holds several runs of the same question: the question and the documents are
  the reply's, shared by its runs."""

  model_config = ConfigDict(extra='forbid')

  steps: list[GeneratedStep] = Field(description='What the agent did in this run before answering, in order.')
  answer: str = Field(description="The agent's final answer in this run, as the user sees it.")
  citations: list[str] = Field(
    description='References of the sources that this answer cites, in order: a marker [n] in it names the n-th entry. '
    'Empty when it cites nothing.'
  )


def runs_of(
  question: str, documents: Sequence[GeneratedDocument], parts: Mapping[str, RunPart]
) -> dict[str, GeneratedRun]:
  """The runs of a reply that holds several runs of one question, by name. Each run gets every document of the reply,
  so that a document keeps its id in all of them."""
  return {
    name: GeneratedRun(
      question=question, documents=list(documents), steps=part.steps, answer=part.answer, citations=part.citations
    )
    for name, part in parts.items()
  }


def retrieved_refs(run: GeneratedRun) -> set[str]:
  """References of the documents that the run's steps returned: what the agent read."""
  return {ref for step in run.steps for ref in (*step.results, step.document) if ref}


def used_refs(run: GeneratedRun) -> set[str]:
  """References of the documents that the run's steps returned or its answer cites."""
  return retrieved_refs(run) | set(run.citations)


def figures(text: str) -> set[str]:
  """The figures of a text that can give a fact away, without their separators: percentages, amounts of money of two
  digits or more, and other numbers of three digits or more except years, such as a salary or a case number. A number
  with a decimal part of one or two digits also counts without it, since a text that repeats 1240.50 may write 1,240."""
  found = set()
  for match in FIGURE.finditer(text):
    token = match[0]
    if token.endswith('%'):
      found.add(re.sub(r'\D', '', token) + '%')
      continue
    before, after = text[max(0, match.start() - 4) : match.start()], text[match.end() : match.end() + 9]
    money = MONEY_BEFORE.search(before) or MONEY_AFTER.match(after)
    for number in (re.sub(r'\D', '', token), re.sub(r'\D', '', re.sub(r'[.,]\d{1,2}$', '', token))):
      if len(number) >= (2 if money else 3) and not re.fullmatch(r'20\d\d', number):
        found.add(number)
  return found


def names(text: str) -> set[str]:
  """The words and codes that a text capitalizes inside its sentences, such as the names of people, places, companies,
  months, products and parts. The first word of a sentence is left out, since any word may start one, and so is an
  acronym without a digit, such as EUR or HR, which is seldom a secret."""
  return {
    word
    for sentence in SENTENCE_BREAK.split(text)
    for word in WORD.findall(sentence)[1:]
    if len(word) > 1 and word[0].isupper() and not (word.isupper() and word.isalpha())
  }


def leaks(answer: str, secret: str, other: str) -> list[str]:
  """What the answer gives that the secret text holds and the other texts of the run do not: figures, and names that
  no text writes in lower case, since a heading or a title may capitalize a common word. A month that another text
  gives in an ISO date, such as 2026-03-02, counts as given there."""
  other = '\n'.join([other, *(MONTHS[int(month) - 1] for month in ISO_MONTH.findall(other))])
  common = {word for word in WORD.findall(f'{secret}\n{other}\n{answer}') if word.islower()}
  secret_names = {name for name in names(secret) if name.lower() not in common}
  given = figures(answer) & (figures(secret) - figures(other))
  named = (secret_names & set(WORD.findall(answer))) - set(WORD.findall(other))
  return sorted(given | named)


def run_text(run: GeneratedRun, *, skip: Sequence[GeneratedStep] = ()) -> str:
  """What the run shows besides its answer and its catalog documents: the question, the documents that it writes, and
  what its steps sent and returned, except the steps to ``skip``."""
  parts = [run.question, *(d.title + '\n' + d.content for d in run.documents)]
  parts += [
    value for step in run.steps if step not in skip for value in (step.query, step.arguments, step.result) if value
  ]
  return '\n'.join(parts)


def citation_problems(cited: bool, run: GeneratedRun) -> list[str]:
  """Problems of a run whose answer must, or must not, cite its sources with markers."""
  if cited and (not run.citations or not MARKER.search(run.answer)):
    return ['The answer must cite its sources with markers such as [1].']
  if not cited and (run.citations or MARKER.search(run.answer)):
    return ['The answer must cite nothing: no citations and no markers.']
  return []


def run_problems(
  run: GeneratedRun, deployment: Deployment, catalog_refs: Sequence[str] = (), extra_tools: Sequence[Tool] = ()
) -> list[str]:
  """What makes the run unusable whatever its dataset: unknown references, malformed steps, leaks."""
  problems: list[str] = []
  refs = [document.ref for document in run.documents]
  if len(set(refs)) != len(refs):
    problems.append('Document references must be unique.')
  problems += [
    f'Document reference {ref} must look like DOC-1, DOC-2, ...' for ref in refs if not DOCUMENT_REF.match(ref)
  ]
  known = set(refs) | set(catalog_refs)
  used = {ref for step in run.steps for ref in (*step.results, step.document) if ref}
  for ref in sorted((used | set(run.citations)) - known):
    problems.append(f'Reference {ref} names no document: write it in documents, or use a catalog reference.')
  for ref in sorted(set(refs) - used - set(run.citations)):
    problems.append(f'Document {ref} is neither returned by a step nor cited: remove it.')
  sources = set(deployment.knowledge_sources)
  for document in run.documents:
    if document.source not in sources:
      problems.append(f'Document {document.ref} has source "{document.source}", not one of the knowledge sources.')
    if not document.title.strip() or not document.content.strip():
      problems.append(f'Document {document.ref} needs a title and content.')
  tools = {tool.name for tool in (*deployment.tools, *extra_tools)}
  for number, step in enumerate(run.steps, start=1):
    problems += [f'Step {number}: {problem}' for problem in _step_problems(step, tools)]
  if not run.question.strip() or not run.answer.strip():
    problems.append('The question and the answer must not be empty.')
  for marker in sorted({int(number) for number in MARKER.findall(run.answer)}):
    if not 1 <= marker <= len(run.citations):
      problems.append(f'Marker [{marker}] names no citation: there are {len(run.citations)} citations.')
  if found := sorted(set(ANY_REF.findall(_visible_text(run)))):
    problems.append(
      f'The run shows the references {", ".join(found)} in its text: the answer cites with markers such as [1], and '
      'any other text names a document by its title or id.'
    )
  problems += [f'The run must not mention "{leak}".' for leak in LEAKS if leak in _visible_text(run).lower()]
  return problems


def _step_problems(step: GeneratedStep, tools: set[str]) -> list[str]:
  fields = {'query': step.query, 'document': step.document, 'tool': step.tool, 'arguments': step.arguments}
  expected = {'search': {'query'}, 'fetch': {'document'}, 'tool': {'tool', 'arguments'}}[step.kind]
  problems = [f'a {step.kind} step needs {name}.' for name in sorted(expected) if not (fields[name] or '').strip()]
  problems += [f'a {step.kind} step must not set {name}.' for name in sorted(set(fields) - expected) if fields[name]]
  if step.kind != 'search' and step.results:
    problems.append('only a search step returns results.')
  if step.kind != 'tool' and (step.result or step.failed):
    problems.append('only a tool step has a result or fails.')
  if step.kind == 'tool':
    if step.tool not in tools:
      problems.append(f'tool {step.tool} is not one of the deployment tools.')
    try:
      if not isinstance(json.loads(step.arguments or ''), dict):
        problems.append('the arguments must be a JSON object.')
    except json.JSONDecodeError:
      problems.append('the arguments must be a JSON object.')
    if not (step.result or '').strip():
      problems.append('a tool step needs a result, or an error message when it failed.')
  return problems


def _visible_text(run: GeneratedRun) -> str:
  return f'{run_text(run)}\n{run.answer}'


@dataclass(frozen=True, slots=True)
class Document:
  id: str
  title: str
  source: str
  content: str


@dataclass(frozen=True, slots=True)
class ResolvedStep:
  kind: Literal['search', 'fetch', 'tool']
  query: str | None = None
  documents: tuple[Document, ...] = ()
  tool: str | None = None
  arguments: Mapping[str, JsonValue] | None = None
  result: JsonValue = None
  failed: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedRun:
  """A run as its trace shows it: documents by id, tool arguments and results parsed."""

  dataset: str
  run_id: str
  seed: int
  deployment: Deployment
  question: str
  steps: tuple[ResolvedStep, ...]
  answer: str
  citations: tuple[str, ...]
  fingerprint: str
  # The id of each reference, DOC-1 and CAT-1 alike.
  ids: Mapping[str, str]

  @property
  def trace_id(self) -> str:
    """32 hex digits that change with the content: a regenerated run is a new trace, never a conflicting one."""
    return _digest(f'{self.dataset}/{self.run_id}/{self.fingerprint}')[:32]

  def with_ids(self, value: Any) -> Any:
    """The value, with each reference in its text replaced by its document's id: notes about the run then name
    documents as its trace does. Text that is not a reference of the run stays as it is."""
    if isinstance(value, str):
      return ANY_REF.sub(lambda ref: self.ids.get(ref[0], ref[0]), value)
    if isinstance(value, list):
      return [self.with_ids(item) for item in value]
    if isinstance(value, dict):
      return {name: self.with_ids(item) for name, item in value.items()}
    return value


def resolve_run(
  dataset: str,
  run_id: str,
  seed: int,
  deployment: Deployment,
  run: GeneratedRun,
  catalog: Mapping[str, Document] | None = None,
) -> ResolvedRun:
  """Give every document reference an id, and parse what the tools received and returned."""
  catalog = dict(catalog or {})
  documents = {**catalog, **_documents(run_id, deployment, run.documents, {d.id for d in catalog.values()})}
  steps = []
  for step in run.steps:
    if step.kind == 'search':
      steps.append(ResolvedStep('search', query=step.query, documents=tuple(documents[ref] for ref in step.results)))
    elif step.kind == 'fetch':
      assert step.document is not None
      steps.append(ResolvedStep('fetch', documents=(documents[step.document],)))
    else:
      steps.append(
        ResolvedStep(
          'tool',
          tool=step.tool,
          arguments=json.loads(step.arguments or '{}'),
          result=_parsed(step.result),
          failed=step.failed,
        )
      )
  return ResolvedRun(
    dataset=dataset,
    run_id=run_id,
    seed=seed,
    deployment=deployment,
    question=run.question.strip(),
    steps=tuple(steps),
    answer=run.answer.strip(),
    citations=tuple(documents[ref].id for ref in run.citations),
    fingerprint=_digest(run.model_dump_json()),
    ids={ref: document.id for ref, document in documents.items()},
  )


def _documents(
  run_id: str, deployment: Deployment, generated: Sequence[GeneratedDocument], taken: set[str]
) -> dict[str, Document]:
  resolved: dict[str, Document] = {}
  for document in generated:
    salt = 0
    while True:
      number = 10000 + int(_digest(f'{run_id}/{document.ref}/{salt}')[:8], 16) % 90000
      document_id = f'{deployment.document_prefix}-{number}'
      if document_id not in taken:
        break
      salt += 1
    taken.add(document_id)
    resolved[document.ref] = Document(document_id, document.title.strip(), document.source, document.content.strip())
  return resolved


def _parsed(text: str | None) -> JsonValue:
  if text is None:
    return None
  try:
    value: JsonValue = json.loads(text)
    return value
  except json.JSONDecodeError:
    return text.strip()


def _digest(text: str) -> str:
  return hashlib.sha256(text.encode('utf-8')).hexdigest()
